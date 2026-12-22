"""Unit and API integration tests for Milestone 9: Basel III ES Backtest & Crash Replay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.services.risk_service import RiskService
from src.evaluation.backtest import detect_top_crash_windows
from src.evaluation.risk_metrics import acerbi_szekely_es_test
from src.evaluation.run_walk_forward import run_walk_forward
from src.ingestion.storage import save_to_parquet


@pytest.mark.unit
def test_acerbi_szekely_es_test_pass_warn_and_zero_breach() -> None:
    """Calibrated ES passes Z2 test, severely underestimated ES triggers WARN, 0-breach passes."""
    rng = np.random.default_rng(7)
    n = 300
    rets = rng.normal(0.0, 0.015, size=n)
    var95 = np.full(n, 1.64485 * 0.015)
    es95_good = np.full(n, 2.0627 * 0.015)

    res_good = acerbi_szekely_es_test(rets, var95, es95_good, alpha=0.95)
    assert res_good.passed is True
    assert res_good.status == "PASS"

    # Underestimate ES by 5x on severe tail crashes
    rets_bad = np.full(n, 0.001)
    rets_bad[:20] = -0.10
    es95_bad = np.full(n, 0.01)
    res_bad = acerbi_szekely_es_test(rets_bad, np.full(n, 0.02), es95_bad, alpha=0.95)
    assert res_bad.passed is False
    assert res_bad.status == "WARN"
    assert res_bad.z2_statistic < -0.70

    # Zero-breach edge case
    res_zero = acerbi_szekely_es_test(np.full(50, 0.005), np.full(50, 0.02), np.full(50, 0.03))
    assert res_zero.passed is True
    assert res_zero.n_breaches == 0


@pytest.mark.unit
def test_detect_top_crash_windows_finds_non_overlapping_episodes() -> None:
    """Detects distinct crash episodes ordered by severity and computes MDD savings."""
    n = 120
    bench = np.ones(n, dtype=np.float64)
    strat = np.ones(n, dtype=np.float64)
    # Episode 1: bars 20..35 (-20% bench, -8% strat)
    bench[20:30] = np.linspace(1.0, 0.80, 10)
    bench[30:40] = np.linspace(0.80, 1.02, 10)
    bench[40:] = 1.02
    strat[20:30] = np.linspace(1.0, 0.92, 10)
    strat[30:40] = np.linspace(0.92, 1.03, 10)
    strat[40:] = 1.03

    # Episode 2: bars 70..85 (-12% bench, -4% strat)
    bench[70:80] = np.linspace(1.02, 0.89, 10)
    bench[80:95] = np.linspace(0.89, 1.03, 15)
    bench[95:] = 1.03
    strat[70:80] = np.linspace(1.03, 0.99, 10)
    strat[80:95] = np.linspace(0.99, 1.05, 15)
    strat[95:] = 1.05

    ts = pd.date_range("2025-01-01", periods=n, freq="1D", tz="UTC").to_pydatetime().tolist()
    windows = detect_top_crash_windows(bench, strat, ts, top_k=3)

    assert len(windows) >= 2
    assert windows[0].benchmark_mdd_pct > windows[1].benchmark_mdd_pct
    assert windows[0].mdd_saved_pct > 0.0
    # Non-overlapping check
    assert windows[0].end_idx < windows[1].start_idx or windows[1].end_idx < windows[0].start_idx


@pytest.mark.integration
def test_validation_es_and_backtest_crash_windows_api(tmp_path: Path) -> None:
    """Validation endpoint returns ES Z2 stats and Backtest endpoint returns crash_windows."""
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    report_path = tmp_path / "benchmark.md"

    rng = np.random.default_rng(99)
    n = 260
    rets = rng.normal(0.0002, 0.02, size=n)
    rets[140:148] = -0.045  # Inject visible drawdown episode
    close = 50000.0 * np.exp(np.cumsum(rets))
    open_p = np.roll(close, 1)
    open_p[0] = 50000.0
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=n, freq="1D", tz="UTC"),
            "open": open_p,
            "high": np.maximum(open_p, close) * 1.005,
            "low": np.minimum(open_p, close) * 0.995,
            "close": close,
            "volume": rng.uniform(100.0, 1000.0, size=n),
        }
    )
    save_to_parquet(df, "BTC/USDT", "1d", raw_dir=raw_dir)

    for m_choice in ("ewma", "lightgbm"):
        run_walk_forward(
            symbol="BTC/USDT",
            timeframe="1d",
            model_choice=m_choice,
            n_splits=2,
            max_train_size=120,
            raw_dir=raw_dir,
            artifacts_dir=artifacts_dir,
            report_path=report_path,
        )

    service = RiskService(artifacts_dir=artifacts_dir, raw_dir=raw_dir)
    service.load_artifacts()

    prev_service = getattr(app.state, "risk_service", None)
    app.state.risk_service = service
    try:
        client = TestClient(app)

        val_res = client.get("/api/v1/validation/BTC-USDT?timeframe=1d&limit=180")
        assert val_res.status_code == 200
        models = val_res.json()["models"]
        assert len(models) >= 2
        assert "es_z2_stat" in models[0]
        assert "es_passed" in models[0]

        bt_res = client.get("/api/v1/backtest/BTC-USDT?timeframe=1d&model=ensemble&limit=180")
        assert bt_res.status_code == 200
        cws = bt_res.json()["crash_windows"]
        assert len(cws) >= 1
        assert cws[0]["benchmark_mdd_pct"] > 5.0
    finally:
        app.state.risk_service = prev_service
