"""API integration tests for FastAPI risk endpoints, dashboard, and error handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.services.live_feed import LiveMarketFeed
from src.api.services.risk_service import RiskService
from src.evaluation.predict_report import generate_latest_multi_model_forecast
from src.evaluation.run_walk_forward import run_walk_forward
from src.ingestion.storage import save_to_parquet


def _make_ohlcv(symbol: str, n_bars: int = 220, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0002, 0.02, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    spread = np.abs(rng.normal(0.005, 0.002, size=n_bars))
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-01-01", periods=n_bars, freq="1D", tz="UTC"),
            "symbol": pd.Series([symbol] * n_bars, dtype="string"),
            "open": open_,
            "high": np.maximum(open_, close) * (1.0 + spread),
            "low": np.minimum(open_, close) * (1.0 - spread),
            "close": close,
            "volume": rng.uniform(1000.0, 3000.0, size=n_bars),
        }
    )


def test_api_forecast_risk_dashboard_and_error_responses(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    report_path = tmp_path / "benchmark.md"

    btc_df = _make_ohlcv("BTC/USDT", n_bars=220, seed=42)
    save_to_parquet(btc_df, symbol="BTC/USDT", timeframe="1d", raw_dir=raw_dir)
    run_walk_forward(
        symbol="BTC/USDT",
        timeframe="1d",
        model_choice="lightgbm",
        horizon=1,
        n_splits=2,
        max_train_size=120,
        raw_dir=raw_dir,
        artifacts_dir=artifacts_dir,
        report_path=report_path,
    )

    # Also save a short symbol (< 80 bars) to trigger 422 InsufficientHistoryError
    short_df = _make_ohlcv("SHORT", n_bars=30, seed=7)
    save_to_parquet(short_df, symbol="SHORT", timeframe="1d", raw_dir=raw_dir)
    (artifacts_dir / "SHORT_1d_lightgbm.joblib").write_bytes(
        (artifacts_dir / "BTC_USDT_1d_lightgbm.joblib").read_bytes()
    )

    latest_tbl = generate_latest_multi_model_forecast(
        symbol="BTC/USDT",
        timeframe="1d",
        capital=10_000.0,
        artifacts_dir=artifacts_dir,
        raw_dir=raw_dir,
    )
    assert len(latest_tbl) == 1
    assert latest_tbl.loc[0, "var_95_usd"] > 0.0

    with TestClient(app) as client:
        service = RiskService(artifacts_dir=artifacts_dir, raw_dir=raw_dir)
        service.load_artifacts()
        app.state.risk_service = service

        dash_res = client.get("/")
        assert dash_res.status_code == 200
        assert "ChronoRisk" in dash_res.text

        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert "BTC_USDT_1d_lightgbm" in health_res.json()["loaded_models"]

        fc_res = client.get("/api/v1/forecast/BTC-USDT?timeframe=1d&model=lightgbm")
        assert fc_res.status_code == 200
        fc_body = fc_res.json()
        assert fc_body["sigma_pred"] > 0.0
        assert fc_body["expected_high_95"] > fc_body["expected_low_95"]

        cmp_res = client.get("/api/v1/compare/BTC-USDT?timeframe=1d&capital_usd=10000")
        assert cmp_res.status_code == 200
        assert len(cmp_res.json()["models"]) == 1

        ser_res = client.get("/api/v1/series/BTC-USDT?timeframe=1d&model=lightgbm&limit=30")
        assert ser_res.status_code == 200
        pts = ser_res.json()["points"]
        assert len(pts) == 30
        assert "ema_20" in pts[0] and "rsi_14" in pts[0]

        val_res = client.get("/api/v1/validation/BTC-USDT?timeframe=1d&limit=100")
        assert val_res.status_code == 200
        val_body = val_res.json()
        assert val_body["latest_ema_20"] > 0.0
        assert 0.0 <= val_body["latest_rsi_14"] <= 100.0
        assert len(val_body["models"]) == 1
        assert "kupiec_p_value" in val_body["models"][0]
        assert "band_95_hit_rate_pct" in val_body["models"][0]

        last_close = float(btc_df["close"].iloc[-1])
        crash_price = last_close * 0.80
        risk_res = client.get(
            f"/api/v1/risk/BTC-USDT?timeframe=1d&model=lightgbm&current_price={crash_price:.4f}"
        )
        assert risk_res.status_code == 200
        body = risk_res.json()
        assert body["var_99"] > body["var_95"] > 0.0
        assert body["intraday_var_95_breach"] is True
        assert body["intraday_var_99_breach"] is True

        not_found = client.get("/api/v1/risk/UNKNOWN?timeframe=1d&model=lightgbm")
        assert not_found.status_code == 404

        insufficient = client.get("/api/v1/risk/SHORT?timeframe=1d&model=lightgbm")
        assert insufficient.status_code == 422

        class MockExchange:
            def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 5) -> list[list[float]]:
                now_ms = int(pd.Timestamp.now(tz="UTC").floor("15min").timestamp() * 1000)
                return [[now_ms, last_close, last_close * 1.01, crash_price, crash_price, 100.0]]

        app.state.live_feed = LiveMarketFeed(exchange=MockExchange(), raw_dir=raw_dir)
        live_res = client.get("/api/v1/live/BTC-USDT?timeframe=1d&model=lightgbm&capital_usd=10000")
        assert live_res.status_code == 200
        live_body = live_res.json()
        assert live_body["feed_status"] == "live"
        assert live_body["live_var_95_breach"] is True
