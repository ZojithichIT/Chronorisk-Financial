"""Unit and API tests for Milestone 2: Student-t VaR, Christoffersen test, and Portfolio Risk Engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.services.risk_service import RiskService
from src.evaluation.portfolio_risk import PORTFOLIO_PRESETS, compute_portfolio_risk, optimize_portfolio_weights
from src.evaluation.risk_metrics import (
    christoffersen_independence_test,
    compute_parametric_var,
    compute_student_t_var,
    estimate_student_t_df,
)
from src.ingestion.storage import save_to_parquet


def _make_daily_ohlcv(symbol: str, n_bars: int = 120, seed: int = 42, vol: float = 0.02) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0003, vol, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=n_bars, freq="1D", tz="UTC"),
            "symbol": pd.Series([symbol] * n_bars, dtype="string"),
            "open": open_,
            "high": np.maximum(open_, close) * 1.01,
            "low": np.minimum(open_, close) * 0.99,
            "close": close,
            "volume": rng.uniform(1000.0, 5000.0, size=n_bars),
        }
    )


def test_student_t_var_and_christoffersen_independence() -> None:
    rng = np.random.default_rng(123)
    fat_returns = rng.standard_t(df=4.0, size=500) * 0.015
    df_est = estimate_student_t_df(fat_returns)
    assert 3.5 <= df_est <= 15.0

    mu = np.zeros(10)
    sigma = np.full(10, 0.02)
    var_g = compute_parametric_var(mu, sigma, alpha=0.95)
    var_t = compute_student_t_var(mu, sigma, df=df_est, alpha=0.95)
    assert np.all(var_t > 0.0)
    assert np.all(var_t != var_g)

    # Clustered breaches should fail or yield much lower p-value than spread-out breaches
    var_flat = np.full(100, 0.02)
    clustered_ret = np.zeros(100)
    clustered_ret[20:30] = -0.05
    res_clustered = christoffersen_independence_test(clustered_ret, var_flat)
    assert not res_clustered.passed
    assert res_clustered.n11 == 9


def test_portfolio_risk_engine_and_endpoints(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    for idx, sym in enumerate(["BTC/USDT", "ETH/USDT", "SOL/USDT", "SPY", "QQQ", "FPT"]):
        df = _make_daily_ohlcv(sym, n_bars=90, seed=10 + idx, vol=0.03 if "/" in sym else 0.012)
        save_to_parquet(df, symbol=sym, timeframe="1d", raw_dir=raw_dir)

    summary = compute_portfolio_risk(
        weights=PORTFOLIO_PRESETS["all_weather"],
        capital_usd=10_000.0,
        raw_dir=raw_dir,
    )
    assert summary.n_obs >= 80
    assert summary.student_t_var_95_usd > 0.0
    assert summary.standalone_var_sum_usd >= summary.student_t_var_95_usd
    assert summary.diversification_benefit_usd >= 0.0
    assert abs(sum(c.risk_contribution_pct for c in summary.contributions) - 100.0) < 0.2
    assert len(summary.stress_tests) == 3
    assert all(s.loss_usd < 0.0 for s in summary.stress_tests)

    with TestClient(app) as client:
        svc = RiskService(artifacts_dir=artifacts_dir, raw_dir=raw_dir)
        app.state.risk_service = svc

        get_res = client.get("/api/v1/portfolio/risk?preset=balanced&capital_usd=25000")
        assert get_res.status_code == 200
        body = get_res.json()
        assert body["capital_usd"] == 25000.0
        assert len(body["symbols"]) == 4

        post_res = client.post(
            "/api/v1/portfolio/risk",
            json={"weights": {"BTC/USDT": 0.6, "SPY": 0.4}, "capital_usd": 10000},
        )
        assert post_res.status_code == 200
        assert len(post_res.json()["symbols"]) == 2


def test_portfolio_optimizer_risk_parity_and_min_var(tmp_path: Path) -> None:
    """Risk Parity equalizes risk contribution and Min Variance lowers portfolio volatility."""
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "SPY", "QQQ", "FPT"]
    for idx, sym in enumerate(symbols):
        vol = 0.04 if "/" in sym else 0.01
        df = _make_daily_ohlcv(sym, n_bars=90, seed=50 + idx, vol=vol)
        save_to_parquet(df, symbol=sym, timeframe="1d", raw_dir=raw_dir)

    eq_weights = {s: 1.0 / len(symbols) for s in symbols}
    eq_summary = compute_portfolio_risk(weights=eq_weights, raw_dir=raw_dir)
    rp_weights = optimize_portfolio_weights(symbols, method="risk_parity", raw_dir=raw_dir)
    rp_summary = compute_portfolio_risk(weights=rp_weights, raw_dir=raw_dir)
    mv_weights = optimize_portfolio_weights(symbols, method="min_var", raw_dir=raw_dir)
    mv_summary = compute_portfolio_risk(weights=mv_weights, raw_dir=raw_dir)

    assert abs(sum(rp_weights.values()) - 1.0) < 1e-3
    assert abs(sum(mv_weights.values()) - 1.0) < 1e-3

    eq_rc_std = float(np.std([c.risk_contribution_pct for c in eq_summary.contributions]))
    rp_rc_std = float(np.std([c.risk_contribution_pct for c in rp_summary.contributions]))
    assert rp_rc_std < eq_rc_std
    assert mv_summary.portfolio_daily_vol_pct <= eq_summary.portfolio_daily_vol_pct

    with TestClient(app) as client:
        svc = RiskService(artifacts_dir=artifacts_dir, raw_dir=raw_dir)
        app.state.risk_service = svc

        rp_res = client.get("/api/v1/portfolio/optimize?method=risk_parity&capital_usd=10000")
        assert rp_res.status_code == 200
        assert abs(sum(rp_res.json()["weights"].values()) - 1.0) < 1e-3

        mv_res = client.get("/api/v1/portfolio/optimize?method=min_var&capital_usd=10000")
        assert mv_res.status_code == 200
        assert abs(sum(mv_res.json()["weights"].values()) - 1.0) < 1e-3
