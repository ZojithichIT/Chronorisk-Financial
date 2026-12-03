"""Smoke and pipeline tests for Phase 4 volatility models and walk-forward CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.run_walk_forward import run_walk_forward
from src.ingestion.storage import save_to_parquet
from src.models.baselines import EWMAVolatilityBaseline, RollingVolatilityBaseline
from src.models.garch_model import GARCHVolatilityModel
from src.models.lgbm_model import LightGBMVolatilityModel
from src.models.lstm_model import LSTMVolatilityModel


def _make_vol_clustered_ohlcv(n_bars: int = 320, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = np.zeros(n_bars, dtype=np.float64)
    sigma = 0.015
    for t in range(1, n_bars):
        sigma = np.sqrt(0.00001 + 0.12 * (returns[t - 1] ** 2) + 0.80 * (sigma**2))
        returns[t] = rng.normal(0.0003, sigma)

    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    spread = np.abs(rng.normal(0.008, 0.003, size=n_bars))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    volume = rng.uniform(500.0, 2500.0, size=n_bars)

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


def test_individual_models_produce_valid_positive_volatility() -> None:
    rng = np.random.default_rng(99)
    rets = rng.normal(0.0, 0.02, size=240)
    idx = np.arange(180, 240)

    rolling = RollingVolatilityBaseline(window=21).fit(rets[:150])
    p_roll = rolling.predict(rets, idx)
    assert p_roll.sigma.shape == (60,)
    assert np.all(p_roll.sigma > 0.0)

    ewma = EWMAVolatilityBaseline(lam=0.94).fit(rets[:150])
    p_ewma = ewma.predict(rets, idx)
    assert p_ewma.sigma.shape == (60,)
    assert np.all(p_ewma.sigma > 0.0)

    garch = GARCHVolatilityModel().fit(rets[:150])
    p_garch = garch.predict(rets, idx)
    assert p_garch.sigma.shape == (60,)
    assert np.all(p_garch.sigma > 0.0)
    assert not np.isnan(p_garch.sigma).any()

    X_tr = rng.normal(size=(120, 8))
    X_va = rng.normal(size=(30, 8))
    X_te = rng.normal(size=(40, 8))
    y_ret_tr = rng.normal(0.0, 0.02, size=120)
    y_vol_tr = np.abs(y_ret_tr) + 0.005
    y_ret_va = rng.normal(0.0, 0.02, size=30)
    y_vol_va = np.abs(y_ret_va) + 0.005

    lgbm = LightGBMVolatilityModel(seed=42, n_estimators=50).fit(
        X_tr, y_ret_tr, y_vol_tr, X_va, y_ret_va, y_vol_va
    )
    p_lgbm = lgbm.predict(X_te)
    assert p_lgbm.sigma.shape == (40,)
    assert np.all(p_lgbm.sigma > 0.0)

    lstm = LSTMVolatilityModel(seq_len=10, hidden_dim=16, epochs=3, seed=42).fit(
        X_tr, y_ret_tr, y_vol_tr, X_va, y_ret_va, y_vol_va
    )
    p_lstm = lstm.predict(X_te)
    assert p_lstm.sigma.shape == (40,)
    assert np.all(p_lstm.sigma > 0.0)
    assert not np.isnan(p_lstm.sigma).any()


def test_run_walk_forward_end_to_end_creates_report_and_artifacts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    report_path = tmp_path / "benchmark.md"

    df = _make_vol_clustered_ohlcv(n_bars=320, seed=42)
    save_to_parquet(df, symbol="BTC/USDT", timeframe="1d", raw_dir=raw_dir)

    rows = run_walk_forward(
        symbol="BTC/USDT",
        timeframe="1d",
        model_choice="all",
        horizon=1,
        n_splits=3,
        max_train_size=150,
        raw_dir=raw_dir,
        artifacts_dir=artifacts_dir,
        report_path=report_path,
    )

    assert len(rows) == 5
    assert report_path.exists()
    assert (artifacts_dir / "BTC_USDT_1d_lightgbm.joblib").exists()
    assert (artifacts_dir / "BTC_USDT_1d_lstm.joblib").exists()
