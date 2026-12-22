"""Comprehensive Integration Tests: Normal E2E, Invalid Input, Edge Cases & Failure Cases."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration

from src.api.main import app
from src.api.services.alerting import RiskAlertService
from src.api.services.retrain_service import RetrainManager
from src.api.services.risk_service import RiskService
from src.evaluation.portfolio_risk import compute_portfolio_risk, simulate_beta_shock
from src.evaluation.pretrade import evaluate_pretrade_risk
from src.evaluation.regime_detector import detect_causal_regimes
from src.evaluation.run_walk_forward import run_walk_forward
from src.ingestion.storage import save_to_parquet
from src.models.term_structure import compute_volatility_term_structure
from src.rag.news_store import NewsRAGStore


def _make_ohlcv(n_bars: int = 260, seed: int = 101, base_price: float = 50000.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0002, 0.015, size=n_bars)
    close = base_price * np.exp(np.cumsum(rets))
    open_p = np.roll(close, 1)
    open_p[0] = base_price
    high = np.maximum(open_p, close) * 1.005
    low = np.minimum(open_p, close) * 0.995
    ts = pd.date_range("2025-01-01", periods=n_bars, freq="1D", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(100.0, 1000.0, size=n_bars),
        }
    )


def _build_isolated_service(tmp_path: Path, n_bars: int = 260) -> RiskService:
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    report_path = tmp_path / "benchmark.md"

    save_to_parquet(_make_ohlcv(n_bars=n_bars, seed=101, base_price=60000.0), "BTC/USDT", "1d", raw_dir=raw_dir)
    save_to_parquet(_make_ohlcv(n_bars=n_bars, seed=102, base_price=3000.0), "ETH/USDT", "1d", raw_dir=raw_dir)

    if n_bars >= 150:
        for model_choice in ("ewma", "lightgbm"):
            run_walk_forward(
                symbol="BTC/USDT",
                timeframe="1d",
                model_choice=model_choice,
                n_splits=2,
                max_train_size=120,
                raw_dir=raw_dir,
                artifacts_dir=artifacts_dir,
                report_path=report_path,
            )

    service = RiskService(artifacts_dir=artifacts_dir, raw_dir=raw_dir)
    service.load_artifacts()
    return service


# ---------------------------------------------------------------------------
# 1. NORMAL / HAPPY-PATH END-TO-END PIPELINE
# ---------------------------------------------------------------------------
def test_e2e_ingestion_to_risk_desk_and_export(tmp_path: Path) -> None:
    """Full pipeline integration from Parquet ingestion & training through all API layers."""
    service = _build_isolated_service(tmp_path, n_bars=260)
    prev_service = getattr(app.state, "risk_service", None)
    app.state.risk_service = service
    try:
        client = TestClient(app)

        health = client.get("/health")
        assert health.status_code == 200
        assert len(health.json()["loaded_models"]) >= 2

        fc = client.get("/api/v1/forecast/BTC-USDT?timeframe=1d&model=ensemble")
        assert fc.status_code == 200
        assert fc.json()["sigma_pred"] > 0.0

        rk = client.get("/api/v1/risk/BTC-USDT?timeframe=1d&model=ensemble")
        assert rk.status_code == 200
        rk_body = rk.json()
        assert rk_body["var_99"] >= rk_body["var_95"] > 0.0

        bt = client.get("/api/v1/backtest/BTC-USDT?timeframe=1d&model=ensemble&rebalance_threshold=0.10")
        assert bt.status_code == 200
        assert len(bt.json()["points"]) > 10

        ts = client.get("/api/v1/term-structure/BTC-USDT?timeframe=1d&model=ensemble")
        assert ts.status_code == 200
        assert len(ts.json()["points"]) == 3

        reg = client.get("/api/v1/regime/BTC-USDT?timeframe=1d")
        assert reg.status_code == 200
        reg_body = reg.json()

        pt = client.post(
            "/api/v1/risk/pretrade",
            json={
                "symbol": "BTC-USDT",
                "timeframe": "1d",
                "model": "ensemble",
                "side": "LONG",
                "notional_usd": 2000.0,
                "leverage": 3.0,
                "stop_loss_pct": 2.5,
            },
        )
        assert pt.status_code == 200
        assert pt.json()["regime_haircut"] == reg_body["regime_haircut"]

        port = client.post(
            "/api/v1/portfolio/risk",
            json={"weights": {"BTC/USDT": 0.6, "ETH/USDT": 0.4}, "capital_usd": 10000.0},
        )
        assert port.status_code == 200
        assert port.json()["contagion_status"] in {"NORMAL", "CONTAGION_SPIKE", "DECORRELATED"}

        shock = client.post(
            "/api/v1/portfolio/shock",
            json={
                "weights": {"BTC/USDT": 0.6, "ETH/USDT": 0.4},
                "driver_symbol": "BTC/USDT",
                "shock_pct": -15.0,
                "capital_usd": 10000.0,
            },
        )
        assert shock.status_code == 200
        assert len(shock.json()["assets"]) == 2

        exp = client.get("/api/v1/report/export/BTC-USDT?timeframe=1d&model=ensemble")
        assert exp.status_code == 200
        assert "BTC/USDT" in exp.text
        assert "Volatility Term Structure" in exp.text
        assert "RAG Risk Copilot Synthesis" in exp.text
    finally:
        app.state.risk_service = prev_service


# ---------------------------------------------------------------------------
# 2. INVALID INPUT CASES
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("method", "url", "payload", "expected_codes"),
    [
        ("GET", "/api/v1/portfolio/risk?preset=does_not_exist", None, {400}),
        ("GET", "/api/v1/portfolio/optimize?method=invalid_algo", None, {400, 422}),
        ("POST", "/api/v1/portfolio/risk", {"weights": {}, "capital_usd": 10000.0}, {422}),
        ("POST", "/api/v1/portfolio/risk", {"weights": {"BTC/USDT": -1.0}, "capital_usd": 10000.0}, {422}),
        ("POST", "/api/v1/portfolio/risk", {"weights": {"BTC/USDT": 1.0}, "capital_usd": 0.0}, {422}),
        ("POST", "/api/v1/portfolio/shock", {"weights": {"BTC/USDT": 1.0}, "driver_symbol": "BTC/USDT", "shock_pct": -99.0}, {422}),
        ("POST", "/api/v1/portfolio/shock", {"weights": {"BTC/USDT": 1.0}, "driver_symbol": "BTC/USDT", "shock_pct": 500.0}, {422}),
        ("POST", "/api/v1/risk/pretrade", {"symbol": "BTC-USDT", "leverage": 0.0, "stop_loss_pct": 2.0}, {422}),
        ("POST", "/api/v1/risk/pretrade", {"symbol": "BTC-USDT", "leverage": 500.0, "stop_loss_pct": 2.0}, {422}),
        ("POST", "/api/v1/risk/pretrade", {"symbol": "BTC-USDT", "leverage": 5.0, "stop_loss_pct": 0.0}, {422}),
        ("POST", "/api/v1/risk/pretrade", {"symbol": "BTC-USDT", "notional_usd": -100.0, "leverage": 5.0}, {422}),
    ],
)
def test_api_invalid_inputs_return_400_or_422(
    tmp_path: Path,
    method: str,
    url: str,
    payload: dict | None,
    expected_codes: set[int],
) -> None:
    """Invalid API inputs must return explicit 400/422 validation errors, never 500."""
    service = RiskService(artifacts_dir=tmp_path / "empty_art", raw_dir=tmp_path / "empty_raw")
    prev_service = getattr(app.state, "risk_service", None)
    app.state.risk_service = service
    try:
        client = TestClient(app)
        res = client.get(url) if method == "GET" else client.post(url, json=payload)
        assert res.status_code in expected_codes
    finally:
        app.state.risk_service = prev_service


def test_core_engine_invalid_inputs_raise_value_error() -> None:
    """Core analytics functions validate arguments and raise ValueError on invalid inputs."""
    with pytest.raises(ValueError):
        evaluate_pretrade_risk(
            symbol="BTC/USDT",
            timeframe="15m",
            side="INVALID_SIDE",
            notional_usd=1000.0,
            leverage=2.0,
            stop_loss_pct=2.0,
            current_price=50000.0,
            sigma_1step=0.01,
            var_95_1bar_pct=1.6,
            var_99_1bar_pct=2.5,
            var_99_4bar_pct=5.0,
        )

    with pytest.raises(ValueError):
        detect_causal_regimes("BTC/USDT", "1d", pd.DataFrame({"timestamp": [], "close": []}))

    with pytest.raises(ValueError):
        compute_volatility_term_structure(
            symbol="BTC/USDT",
            timeframe="15m",
            model="ensemble",
            current_price=50000.0,
            sigma_1step=0.01,
            realized_log_returns=np.array([0.01, -0.01, 0.005]),
        )


# ---------------------------------------------------------------------------
# 3. EDGE CASES (BOUNDARY CONDITIONS & DEGENERATE DATA)
# ---------------------------------------------------------------------------
def test_edge_cases_flat_prices_nan_single_asset_and_external_driver(tmp_path: Path) -> None:
    """Zero-variance series, NaN/Inf filtering, 1-asset portfolio, external shock driver, extreme leverage."""
    ts_flat = compute_volatility_term_structure(
        symbol="BTC/USDT",
        timeframe="15m",
        model="ensemble",
        current_price=50000.0,
        sigma_1step=0.0,
        realized_log_returns=np.zeros(80),
    )
    assert all(np.isfinite(p.var_95_pct) and p.var_95_pct >= 0.0 for p in ts_flat.points)
    assert ts_flat.points[-1].var_95_pct > 0.0

    dirty_rets = np.concatenate([np.full(5, np.nan), np.array([np.inf, -np.inf]), np.random.default_rng(3).normal(0.0, 0.01, 40)])
    ts_dirty = compute_volatility_term_structure(
        symbol="BTC/USDT",
        timeframe="1d",
        model="ensemble",
        current_price=50000.0,
        sigma_1step=0.01,
        realized_log_returns=dirty_rets,
    )
    assert all(np.isfinite(p.mean_reverting_vol_pct) for p in ts_dirty.points)

    raw_dir = tmp_path / "raw"
    save_to_parquet(_make_ohlcv(n_bars=60, seed=55, base_price=60000.0), "BTC/USDT", "1d", raw_dir=raw_dir)
    save_to_parquet(_make_ohlcv(n_bars=60, seed=56, base_price=3000.0), "ETH/USDT", "1d", raw_dir=raw_dir)

    single_port = compute_portfolio_risk(weights={"BTC/USDT": 1.0}, capital_usd=10000.0, raw_dir=raw_dir)
    assert single_port.diversification_benefit_usd == 0.0
    assert single_port.short_term_avg_corr == 0.0
    assert single_port.contagion_status == "NORMAL"

    ext_shock = simulate_beta_shock(
        weights={"ETH/USDT": 1.0},
        driver_symbol="BTC/USDT",
        shock_pct=-15.0,
        capital_usd=10000.0,
        raw_dir=raw_dir,
    )
    assert any(a.symbol == "ETH/USDT" for a in ext_shock.assets)
    assert np.isfinite(ext_shock.portfolio_loss_usd)

    low_lev = evaluate_pretrade_risk(
        symbol="BTC/USDT",
        timeframe="15m",
        side="LONG",
        notional_usd=1000.0,
        leverage=0.1,
        stop_loss_pct=5.0,
        current_price=50000.0,
        sigma_1step=0.01,
        var_95_1bar_pct=1.6,
        var_99_1bar_pct=2.5,
        var_99_4bar_pct=5.0,
    )
    high_lev = evaluate_pretrade_risk(
        symbol="BTC/USDT",
        timeframe="15m",
        side="SHORT",
        notional_usd=1000.0,
        leverage=100.0,
        stop_loss_pct=0.2,
        current_price=50000.0,
        sigma_1step=0.01,
        var_95_1bar_pct=1.6,
        var_99_1bar_pct=2.5,
        var_99_4bar_pct=5.0,
    )
    assert low_lev.liquidation_price >= 0.0
    assert high_lev.status == "DANGER"
    assert "LIQUIDATION_IN_1BAR_VAR99" in high_lev.warnings


# ---------------------------------------------------------------------------
# 4. FAILURE CASES (MISSING DATA, NETWORK ERRORS & BACKGROUND JOB CRASHES)
# ---------------------------------------------------------------------------
def test_failure_cases_missing_symbols_short_history_network_and_retrain_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing symbols, short history, RSS/webhook network errors, and failed retrain jobs degrade cleanly."""
    raw_dir = tmp_path / "raw"
    save_to_parquet(_make_ohlcv(n_bars=8, seed=77, base_price=100.0), "SHORT/USDT", "1d", raw_dir=raw_dir)
    service = RiskService(artifacts_dir=tmp_path / "artifacts", raw_dir=raw_dir)

    prev_service = getattr(app.state, "risk_service", None)
    app.state.risk_service = service
    try:
        client = TestClient(app)

        for ep in (
            "/api/v1/forecast/UNKNOWN-SYM",
            "/api/v1/term-structure/UNKNOWN-SYM",
            "/api/v1/regime/UNKNOWN-SYM",
            "/api/v1/report/export/UNKNOWN-SYM",
        ):
            assert client.get(ep).status_code == 404

        assert client.post("/api/v1/risk/pretrade", json={"symbol": "UNKNOWN-SYM"}).status_code == 404
        assert client.get("/api/v1/regime/SHORT-USDT?timeframe=1d").status_code in {404, 422}
    finally:
        app.state.risk_service = prev_service

    # Webhook HTTP error must not raise unhandled exception
    def _failing_post(url: str, payload: dict) -> None:
        raise RuntimeError("500 Server Error")

    alert_svc = RiskAlertService(webhook_url="https://example.invalid/hook", post_fn=_failing_post)
    sent = alert_svc.notify(
        symbol="BTC/USDT",
        alert_type="var_breach",
        severity="danger",
        title="Test",
        message="Test failure isolation",
    )
    assert sent is False

    # News RAG RSS failure must fall back to seed/cache documents
    import src.rag.news_store as news_mod

    class _FailingClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            raise TimeoutError("RSS timeout")

        def __exit__(self, *args) -> None:
            return None

    monkeypatch.setattr(news_mod.httpx, "Client", _FailingClient)
    store = NewsRAGStore(cache_path=tmp_path / "news_cache.json", enable_network=True)
    docs = store.refresh(force=True)
    assert len(docs) > 0

    # Background retrain failure must mark job 'failed' cleanly
    import src.api.services.retrain_service as retrain_mod

    def _boom(**kwargs) -> list:
        raise RuntimeError("disk full")

    monkeypatch.setattr(retrain_mod, "run_walk_forward", _boom)
    mgr = RetrainManager()
    rec, started = mgr.trigger(symbol="SHORT/USDT", timeframe="1d", model="lightgbm", service=service)
    assert started is True

    deadline = time.monotonic() + 5.0
    while rec.status == "running" and time.monotonic() < deadline:
        time.sleep(0.05)

    assert rec.status == "failed"
    assert "disk full" in rec.message
