"""Unit and mutation-leakage tests for Phase 2 feature engineering and targets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import build_features, get_feature_columns
from src.features.stationarity import (
    compute_garman_klass_volatility,
    compute_log_returns,
    compute_parkinson_volatility,
    run_adf_test,
)
from src.features.targets import build_supervised_dataset


def _make_synthetic_ohlcv(n_bars: int = 220, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(loc=0.0005, scale=0.02, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    spread = np.abs(rng.normal(0.01, 0.005, size=n_bars))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    volume = rng.uniform(1000.0, 5000.0, size=n_bars)

    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC"),
            "symbol": pd.Series(["BTC/USDT"] * n_bars, dtype="string"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def test_adf_distinguishes_random_walk_from_log_returns() -> None:
    df = _make_synthetic_ohlcv(n_bars=300, seed=7)
    price_res = run_adf_test(df["close"])
    ret_res = run_adf_test(compute_log_returns(df["close"]))

    assert not price_res.is_stationary
    assert ret_res.is_stationary
    assert ret_res.p_value < 0.05


def test_range_volatilities_are_non_negative() -> None:
    df = _make_synthetic_ohlcv(n_bars=100)
    pk = compute_parkinson_volatility(df["high"], df["low"], window=21).dropna()
    gk = compute_garman_klass_volatility(df["open"], df["high"], df["low"], df["close"], window=21).dropna()

    assert (pk >= 0.0).all()
    assert (gk >= 0.0).all()


def test_mutation_no_future_leakage_in_features() -> None:
    df_orig = _make_synthetic_ohlcv(n_bars=220, seed=42)
    df_mutated = df_orig.copy()

    cutoff = 130
    for col in ["open", "high", "low", "close"]:
        df_mutated.loc[cutoff:, col] = df_mutated.loc[cutoff:, col] * 5.0
    df_mutated.loc[cutoff:, "volume"] = df_mutated.loc[cutoff:, "volume"] * 10.0

    feat_orig = build_features(df_orig)
    feat_mutated = build_features(df_mutated)
    feature_cols = get_feature_columns(feat_orig)

    pd.testing.assert_frame_equal(
        feat_orig.loc[: cutoff - 1, feature_cols],
        feat_mutated.loc[: cutoff - 1, feature_cols],
        check_exact=True,
    )


def test_supervised_dataset_drops_horizon_and_aligns_targets(tmp_path: Path) -> None:
    df = _make_synthetic_ohlcv(n_bars=200, seed=11)
    save_file = tmp_path / "supervised.parquet"
    clean_df, feature_cols = build_supervised_dataset(df, horizon=1, save_path=save_file)

    assert save_file.exists()
    assert len(feature_cols) >= 18
    assert not clean_df[feature_cols + ["target_return", "target_volatility"]].isna().any().any()
    assert (clean_df["target_volatility"] >= 1e-6).all()
    assert clean_df["timestamp"].max() < df["timestamp"].max()

    # For horizon=1, target_return at t must equal log_return at t+1
    assert clean_df.loc[0, "target_return"] == pytest.approx(clean_df.loc[1, "log_return"])
