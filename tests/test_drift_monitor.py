"""Unit and API tests for Milestone 3: Model Drift Monitor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.schemas.risk import ModelValidationItem
from src.api.services.risk_service import RiskService
from src.evaluation.drift_monitor import assess_model_drift
from src.evaluation.run_walk_forward import run_walk_forward
from src.ingestion.storage import save_to_parquet


def _make_item(kupiec_p: float = 0.5, christoffersen_p: float = 0.5) -> ModelValidationItem:
    return ModelValidationItem(
        model="garch",
        n_obs=240,
        rmse_vol=0.003,
        mae_vol=0.002,
        qlike_vol=1.9,
        band_95_hit_rate_pct=95.0,
        var_95_breach_pct=5.0,
        var_95_breaches=12,
        kupiec_lr=0.4,
        kupiec_p_value=kupiec_p,
        kupiec_passed=kupiec_p >= 0.05,
        christoffersen_p_value=christoffersen_p,
        student_t_var_95_pct=0.55,
        reliability_grade="PASS" if kupiec_p >= 0.05 else "WARN",
        strategy_mdd_pct=15.0,
        benchmark_mdd_pct=30.0,
    )


def test_drift_monitor_detects_healthy_watch_and_retrain() -> None:
    rng = np.random.default_rng(11)
    calm_rets = rng.normal(0.0, 0.01, size=240)

    healthy = assess_model_drift("BTC/USDT", "15m", _make_item(0.6, 0.7), calm_rets)
    assert healthy.status == "HEALTHY"
    assert healthy.alerts == []

    watch = assess_model_drift("BTC/USDT", "15m", _make_item(0.01, 0.7), calm_rets)
    assert watch.status == "WATCH"
    assert len(watch.alerts) == 1

    retrain = assess_model_drift("BTC/USDT", "15m", _make_item(0.01, 0.02), calm_rets)
    assert retrain.status == "RETRAIN_RECOMMENDED"
    assert len(retrain.alerts) == 2


def test_drift_monitoring_endpoint(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    report_path = tmp_path / "benchmark.md"

    rng = np.random.default_rng(42)
    rets = rng.normal(0.0002, 0.015, size=220)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=220, freq="15min", tz="UTC"),
            "symbol": pd.Series(["BTC/USDT"] * 220, dtype="string"),
            "open": open_,
            "high": np.maximum(open_, close) * 1.005,
            "low": np.minimum(open_, close) * 0.995,
            "close": close,
            "volume": rng.uniform(1000.0, 3000.0, size=220),
        }
    )
    save_to_parquet(df, symbol="BTC/USDT", timeframe="15m", raw_dir=raw_dir)
    run_walk_forward(
        symbol="BTC/USDT",
        timeframe="15m",
        model_choice="garch",
        horizon=1,
        n_splits=2,
        max_train_size=120,
        raw_dir=raw_dir,
        artifacts_dir=artifacts_dir,
        report_path=report_path,
    )

    with TestClient(app) as client:
        svc = RiskService(artifacts_dir=artifacts_dir, raw_dir=raw_dir)
        svc.load_artifacts()
        app.state.risk_service = svc

        res = client.get("/api/v1/monitoring/drift/BTC-USDT?timeframe=15m&model=garch&limit=200")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] in {"HEALTHY", "WATCH", "RETRAIN_RECOMMENDED"}
        assert body["vol_shift_ratio"] > 0.0
