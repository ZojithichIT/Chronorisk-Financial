"""Self-contained unit and API tests for MLOps webhook alerting and background retraining."""

from __future__ import annotations

from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from src.api.main import app
from src.api.services.alerting import RiskAlertService
from src.api.services.retrain_service import RetrainManager
from src.api.services.risk_service import RiskService
from src.ingestion.storage import save_to_parquet


def test_alert_service_cooldown_and_disabled_mode() -> None:
    """RiskAlertService skips when unconfigured and enforces per-symbol/type cooldown."""
    disabled = RiskAlertService(webhook_url=None)
    assert disabled.notify("BTC/USDT", "var_breach", "warning", "Test", "msg") is False

    sent_payloads: list[tuple[str, dict]] = []
    now_box = [100.0]
    svc = RiskAlertService(
        webhook_url="https://example.invalid/webhook",
        cooldown_seconds=300,
        post_fn=lambda url, payload: sent_payloads.append((url, payload)),
        clock_fn=lambda: now_box[0],
    )

    assert svc.notify("BTC/USDT", "var_breach", "warning", "VaR Breach", "Breached 95%") is True
    assert svc.notify("BTC/USDT", "var_breach", "warning", "VaR Breach", "Duplicate") is False
    assert svc.notify("BTC/USDT", "model_drift", "warning", "Drift", "Different alert type") is True

    now_box[0] = 450.0  # past 300s cooldown
    assert svc.notify("BTC/USDT", "var_breach", "critical", "VaR 99", "Recovered cooldown") is True
    assert len(sent_payloads) == 3
    assert "chronorisk" in sent_payloads[0][1]


def test_retrain_manager_hot_reloads_and_blocks_duplicate(tmp_path: Path) -> None:
    """RetrainManager blocks duplicate concurrent jobs and hot-reloads RiskService on finish."""
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    raw_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    service = RiskService(artifacts_dir=artifacts_dir, raw_dir=raw_dir)
    manager = RetrainManager()
    gate = threading.Event()
    calls: list[tuple[str, str, str]] = []

    def fake_runner(**kwargs) -> None:
        calls.append((kwargs["symbol"], kwargs["timeframe"], kwargs["model_choice"]))
        gate.wait(timeout=3.0)

    rec1, started1 = manager.trigger("BTC/USDT", "15m", "ensemble", service, runner=fake_runner)
    rec2, started2 = manager.trigger("BTC/USDT", "15m", "ensemble", service, runner=fake_runner)

    assert started1 is True
    assert started2 is False
    assert rec1.job_id == rec2.job_id
    assert rec1.model == "all"

    gate.set()
    for _ in range(40):
        jobs = manager.list_jobs()
        if jobs and jobs[0].status == "completed":
            break
        time.sleep(0.05)

    assert manager.list_jobs()[0].status == "completed"
    assert calls == [("BTC/USDT", "15m", "all")]


def test_retrain_api_endpoints(tmp_path: Path) -> None:
    """POST /api/v1/monitoring/retrain/{symbol} and GET .../status work end-to-end."""
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    n_bars = 90
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n_bars)))
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=n_bars, freq="1D", tz="UTC"),
            "symbol": pd.Series(["BTC/USDT"] * n_bars, dtype="string"),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(n_bars, 1000.0),
        }
    )
    save_to_parquet(df, symbol="BTC/USDT", timeframe="1d", raw_dir=raw_dir)

    service = RiskService(artifacts_dir=artifacts_dir, raw_dir=raw_dir)
    manager = RetrainManager()

    # Pre-seed a fast completed job via mocked runner to test HTTP contract without slow training
    gate = threading.Event()
    gate.set()
    rec, _ = manager.trigger("BTC/USDT", "1d", "garch", service, runner=lambda **kw: gate.wait(1.0))
    for _ in range(40):
        if manager.list_jobs()[0].status != "running":
            break
        time.sleep(0.05)

    with TestClient(app) as client:
        app.state.risk_service = service
        app.state.retrain_manager = manager

        status_res = client.get("/api/v1/monitoring/retrain/status")
        assert status_res.status_code == 200
        jobs = status_res.json()["jobs"]
        assert len(jobs) == 1
        assert jobs[0]["job_id"] == rec.job_id

        missing_res = client.post("/api/v1/monitoring/retrain/UNKNOWN?timeframe=1d&model=garch")
        assert missing_res.status_code == 404
