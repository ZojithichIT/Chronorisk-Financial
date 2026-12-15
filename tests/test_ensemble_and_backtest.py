"""Unit, causality, and API integration tests for causal ensemble and risk-managed backtest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.services.risk_service import RiskService
from src.evaluation.backtest import BacktestConfig, run_volatility_target_backtest
from src.evaluation.run_walk_forward import run_walk_forward
from src.ingestion.storage import save_to_parquet
from src.models.ensemble import EnsembleConfig, combine_causal_volatility_ensemble


def test_ensemble_strict_causality() -> None:
    """Mutating future returns r[k+1:] must produce zero change in mu[:k+1] and sigma[:k+1]."""
    rng = np.random.default_rng(123)
    n_obs = 120
    returns = rng.normal(0.0, 0.02, size=n_obs)
    model_mu = {
        "garch": np.zeros(n_obs),
        "lightgbm": rng.normal(0.0, 0.001, size=n_obs),
        "lstm": rng.normal(0.0, 0.001, size=n_obs),
    }
    model_sigma = {
        "garch": np.full(n_obs, 0.018),
        "lightgbm": np.full(n_obs, 0.022),
        "lstm": np.full(n_obs, 0.025),
    }

    out_base = combine_causal_volatility_ensemble(returns, model_mu, model_sigma)

    cutoff = 60
    returns_perturbed = returns.copy()
    returns_perturbed[cutoff + 1 :] = -0.15
    model_sigma_perturbed = {k: v.copy() for k, v in model_sigma.items()}
    model_sigma_perturbed["lightgbm"][cutoff + 1 :] = 0.08

    out_pert = combine_causal_volatility_ensemble(returns_perturbed, model_mu, model_sigma_perturbed)

    np.testing.assert_allclose(out_base.mu[: cutoff + 1], out_pert.mu[: cutoff + 1], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(out_base.sigma[: cutoff + 1], out_pert.sigma[: cutoff + 1], rtol=0.0, atol=1e-12)


def test_ensemble_adaptive_breach_multiplier() -> None:
    """Adaptive multiplier increases after a VaR95 breach and decays smoothly on calm bars."""
    n_obs = 30
    returns = np.full(n_obs, 0.001)
    returns[12] = -0.09  # guaranteed VaR95 breach
    model_mu = {"garch": np.zeros(n_obs), "lightgbm": np.zeros(n_obs)}
    model_sigma = {"garch": np.full(n_obs, 0.015), "lightgbm": np.full(n_obs, 0.015)}

    cfg = EnsembleConfig(aci_eta=0.15)
    out = combine_causal_volatility_ensemble(returns, model_mu, model_sigma, config=cfg)

    assert out.adaptive_multipliers[11] <= 1.0
    assert out.adaptive_multipliers[12] > out.adaptive_multipliers[11]
    assert out.adaptive_multipliers[13] < out.adaptive_multipliers[12]
    assert out.adaptive_multipliers[14] < out.adaptive_multipliers[13]

    # Upside shock (> 2.5 sigma) also triggers shock_boost without a downside breach
    returns_upshock = np.full(n_obs, 0.001)
    returns_upshock[15] = 0.08
    out_up = combine_causal_volatility_ensemble(returns_upshock, model_mu, model_sigma, config=cfg)
    assert out_up.adaptive_multipliers[15] > out_up.adaptive_multipliers[14]


def _setup_temp_ensemble_service(tmp_path: Path) -> RiskService:
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    report_path = tmp_path / "benchmark.md"

    rng = np.random.default_rng(42)
    n_bars = 220
    rets = rng.normal(0.0002, 0.02, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    spread = np.abs(rng.normal(0.005, 0.002, size=n_bars))
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n_bars, freq="1D", tz="UTC"),
            "symbol": pd.Series(["BTC/USDT"] * n_bars, dtype="string"),
            "open": open_,
            "high": np.maximum(open_, close) * (1.0 + spread),
            "low": np.minimum(open_, close) * (1.0 - spread),
            "close": close,
            "volume": rng.uniform(1000.0, 3000.0, size=n_bars),
        }
    )
    save_to_parquet(df, symbol="BTC/USDT", timeframe="1d", raw_dir=raw_dir)

    for model_choice in ("garch", "lightgbm"):
        run_walk_forward(
            symbol="BTC/USDT",
            timeframe="1d",
            model_choice=model_choice,
            horizon=1,
            n_splits=2,
            max_train_size=120,
            raw_dir=raw_dir,
            artifacts_dir=artifacts_dir,
            report_path=report_path,
        )

    service = RiskService(artifacts_dir=artifacts_dir, raw_dir=raw_dir)
    service.load_artifacts()
    return service


def test_api_ensemble_and_backtest_endpoints(tmp_path: Path) -> None:
    """All core endpoints and /api/v1/backtest work cleanly with model=ensemble."""
    service = _setup_temp_ensemble_service(tmp_path)
    with TestClient(app) as client:
        app.state.risk_service = service

        fc = client.get("/api/v1/forecast/BTC-USDT?timeframe=1d&model=ensemble")
        assert fc.status_code == 200
        assert fc.json()["model"] == "ensemble"
        assert fc.json()["sigma_pred"] > 0.0

        rk = client.get("/api/v1/risk/BTC-USDT?timeframe=1d&model=ensemble")
        assert rk.status_code == 200
        assert rk.json()["var_99"] > rk.json()["var_95"] > 0.0

        ser = client.get("/api/v1/series/BTC-USDT?timeframe=1d&model=ensemble&limit=40")
        assert ser.status_code == 200
        assert len(ser.json()["points"]) == 40

        val = client.get("/api/v1/validation/BTC-USDT?timeframe=1d&limit=180")
        assert val.status_code == 200
        assert any(m["model"] == "ensemble" for m in val.json()["models"])

        dr = client.get("/api/v1/monitoring/drift/BTC-USDT?timeframe=1d&model=ensemble&limit=180")
        assert dr.status_code == 200
        assert dr.json()["model"] == "ensemble"

        bt = client.get("/api/v1/backtest/BTC-USDT?timeframe=1d&model=ensemble&limit=180")
        assert bt.status_code == 200
        body = bt.json()
        assert body["n_obs"] > 30
        assert body["ensemble_weights"] is not None
        assert abs(sum(body["ensemble_weights"].values()) - 1.0) < 1e-2
        assert len(body["points"]) == body["n_obs"]


def test_backtest_rebalance_deadband_reduces_turnover(tmp_path: Path) -> None:
    """A positive rebalance_threshold strictly reduces annualized turnover vs zero deadband."""
    rng = np.random.default_rng(99)
    n_obs = 120
    returns = rng.normal(0.0, 0.015, size=n_obs)
    sigma = rng.uniform(0.010, 0.030, size=n_obs)

    bt_no_db = run_volatility_target_backtest(
        realized_log_returns=returns,
        predicted_sigma=sigma,
        config=BacktestConfig(rebalance_threshold=0.0),
    )
    bt_with_db = run_volatility_target_backtest(
        realized_log_returns=returns,
        predicted_sigma=sigma,
        config=BacktestConfig(rebalance_threshold=0.10),
    )
    assert bt_with_db.annualized_turnover < bt_no_db.annualized_turnover

    service = _setup_temp_ensemble_service(tmp_path)
    with TestClient(app) as client:
        app.state.risk_service = service
        res = client.get("/api/v1/backtest/BTC-USDT?timeframe=1d&model=ensemble&rebalance_threshold=0.10")
        assert res.status_code == 200
        body = res.json()
        assert body["rebalance_threshold_pct"] == 10.0
        assert body["aci_multiplier"] is not None and body["aci_multiplier"] > 0.0
