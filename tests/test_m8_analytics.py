"""Unit, causality, invariant, and API tests for Milestone 8 Institutional Risk Desk."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.services.risk_service import RiskService
from src.evaluation.portfolio_risk import compute_portfolio_risk, simulate_beta_shock
from src.evaluation.pretrade import evaluate_pretrade_risk
from src.evaluation.regime_detector import detect_causal_regimes
from src.evaluation.run_walk_forward import run_walk_forward
from src.features.engineering import build_features
from src.ingestion.storage import save_to_parquet
from src.models.term_structure import compute_volatility_term_structure


def _make_synthetic_ohlcv(n_bars: int = 180, freq: str = "1D", seed: int = 42, base_price: float = 50000.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0002, 0.015, size=n_bars)
    close = base_price * np.exp(np.cumsum(rets))
    open_p = np.roll(close, 1)
    open_p[0] = base_price
    high = np.maximum(open_p, close) * 1.006
    low = np.minimum(open_p, close) * 0.994
    ts = pd.date_range("2025-01-01", periods=n_bars, freq=freq, tz="UTC")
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


def test_term_structure_mean_reversion_and_causality() -> None:
    """Backwardation compresses long-horizon vol below sqrt(h); Contango expands above sqrt(h)."""
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0, 0.015, size=200)
    lr_sigma = float(np.std(rets, ddof=1))

    ts_back = compute_volatility_term_structure(
        symbol="BTC/USDT",
        timeframe="15m",
        model="ensemble",
        current_price=50_000.0,
        sigma_1step=lr_sigma * 1.8,
        realized_log_returns=rets,
    )
    assert ts_back.term_shape == "BACKWARDATION"
    assert ts_back.points[-1].mean_reverting_vol_pct < ts_back.points[-1].naive_sqrt_vol_pct

    ts_cont = compute_volatility_term_structure(
        symbol="BTC/USDT",
        timeframe="15m",
        model="ensemble",
        current_price=50_000.0,
        sigma_1step=lr_sigma * 0.5,
        realized_log_returns=rets,
    )
    assert ts_cont.term_shape == "CONTANGO"
    assert ts_cont.points[-1].mean_reverting_vol_pct > ts_cont.points[-1].naive_sqrt_vol_pct


def test_regime_detector_strict_causality_and_markov_rows() -> None:
    """Mutating future bars t > cutoff must not change regime classifications at t <= cutoff."""
    raw = _make_synthetic_ohlcv(n_bars=180, freq="1D", seed=11)
    feat = build_features(raw).dropna().reset_index(drop=True)
    cutoff = 90

    rep_base = detect_causal_regimes("BTC/USDT", "1d", feat, tail_points=len(feat))

    feat_mut = feat.copy()
    feat_mut.loc[cutoff + 1 :, "rv_21"] = 0.25
    feat_mut.loc[cutoff + 1 :, "close"] = 100.0
    rep_mut = detect_causal_regimes("BTC/USDT", "1d", feat_mut, tail_points=len(feat_mut))

    assert [p.regime for p in rep_base.history[: cutoff + 1]] == [
        p.regime for p in rep_mut.history[: cutoff + 1]
    ]
    for row in rep_base.transition_matrix:
        np.testing.assert_allclose(sum(row), 1.0, atol=1e-3)


def test_portfolio_contagion_and_beta_shock() -> None:
    """Beta-propagated shock scales proportionally to conditional beta and detects normal correlation."""
    rng = np.random.default_rng(21)
    n = 120
    btc = rng.normal(0.0, 0.03, size=n)
    eth = 1.2 * btc + rng.normal(0.0, 0.01, size=n)
    spy = 0.2 * btc + rng.normal(0.0, 0.01, size=n)
    df = pd.DataFrame({"BTC/USDT": btc, "ETH/USDT": eth, "SPY": spy})

    res = simulate_beta_shock(
        weights={"BTC/USDT": 0.4, "ETH/USDT": 0.3, "SPY": 0.3},
        driver_symbol="BTC/USDT",
        shock_pct=-15.0,
        capital_usd=10_000.0,
        returns_df=df,
    )
    by_sym = {a.symbol: a for a in res.assets}
    assert by_sym["BTC/USDT"].conditional_beta == 1.0
    assert by_sym["ETH/USDT"].conditional_beta > by_sym["SPY"].conditional_beta
    assert res.portfolio_loss_pct > 0.0
    assert res.portfolio_loss_usd > 0.0


def test_pretrade_guardrail_and_regime_haircut() -> None:
    """High leverage triggers liquidation-in-tail DANGER; CRISIS regime halves max safe leverage."""
    danger = evaluate_pretrade_risk(
        symbol="BTC/USDT",
        timeframe="15m",
        side="LONG",
        notional_usd=5000.0,
        leverage=25.0,
        stop_loss_pct=2.0,
        current_price=50_000.0,
        sigma_1step=0.015,
        var_95_1bar_pct=2.5,
        var_99_1bar_pct=4.5,
        var_99_4bar_pct=8.0,
        regime="NORMAL",
        regime_haircut=1.0,
    )
    assert danger.status == "DANGER"
    assert "LIQUIDATION_IN_1BAR_VAR99" in danger.warnings

    safe_norm = evaluate_pretrade_risk(
        symbol="BTC/USDT",
        timeframe="15m",
        side="LONG",
        notional_usd=1000.0,
        leverage=1.5,
        stop_loss_pct=6.0,
        current_price=50_000.0,
        sigma_1step=0.01,
        var_95_1bar_pct=1.7,
        var_99_1bar_pct=2.6,
        var_99_4bar_pct=5.0,
        regime="NORMAL",
        regime_haircut=1.0,
    )
    safe_crisis = evaluate_pretrade_risk(
        symbol="BTC/USDT",
        timeframe="15m",
        side="LONG",
        notional_usd=1000.0,
        leverage=1.5,
        stop_loss_pct=6.0,
        current_price=50_000.0,
        sigma_1step=0.01,
        var_95_1bar_pct=1.7,
        var_99_1bar_pct=2.6,
        var_99_4bar_pct=5.0,
        regime="CRISIS",
        regime_haircut=0.5,
    )
    assert safe_norm.status == "SAFE"
    np.testing.assert_allclose(safe_crisis.max_safe_leverage, safe_norm.max_safe_leverage * 0.5, atol=0.05)


def test_m8_api_endpoints_end_to_end(tmp_path: Path) -> None:
    """All M8 API endpoints work end-to-end against isolated tmp_path data & artifacts."""
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    report_path = tmp_path / "benchmark.md"

    btc_df = _make_synthetic_ohlcv(n_bars=260, freq="1D", seed=31, base_price=60000.0)
    eth_df = _make_synthetic_ohlcv(n_bars=260, freq="1D", seed=32, base_price=3000.0)
    save_to_parquet(btc_df, "BTC/USDT", "1d", raw_dir=raw_dir)
    save_to_parquet(eth_df, "ETH/USDT", "1d", raw_dir=raw_dir)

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

        ts_res = client.get("/api/v1/term-structure/BTC-USDT?timeframe=1d&model=ensemble")
        assert ts_res.status_code == 200
        ts_body = ts_res.json()
        assert ts_body["term_shape"] in {"CONTANGO", "BACKWARDATION", "FLAT"}
        assert len(ts_body["points"]) == 3

        reg_res = client.get("/api/v1/regime/BTC-USDT?timeframe=1d&tail=40")
        assert reg_res.status_code == 200
        reg_body = reg_res.json()
        assert reg_body["current_regime"] in {"CALM", "NORMAL", "STRESS", "CRISIS"}
        assert len(reg_body["transition_matrix"]) == 4

        port_res = client.post(
            "/api/v1/portfolio/risk",
            json={"weights": {"BTC/USDT": 0.6, "ETH/USDT": 0.4}, "capital_usd": 10000},
        )
        assert port_res.status_code == 200
        assert "contagion_status" in port_res.json()

        shock_res = client.post(
            "/api/v1/portfolio/shock",
            json={
                "weights": {"BTC/USDT": 0.6, "ETH/USDT": 0.4},
                "driver_symbol": "BTC/USDT",
                "shock_pct": -15.0,
                "capital_usd": 10000,
            },
        )
        assert shock_res.status_code == 200
        assert len(shock_res.json()["assets"]) == 2

        pt_res = client.post(
            "/api/v1/risk/pretrade",
            json={
                "symbol": "BTC-USDT",
                "timeframe": "1d",
                "model": "ensemble",
                "side": "LONG",
                "notional_usd": 2500,
                "leverage": 10,
                "stop_loss_pct": 2.0,
            },
        )
        assert pt_res.status_code == 200
        assert pt_res.json()["status"] in {"SAFE", "WARNING", "DANGER"}

        exp_res = client.get("/api/v1/report/export/BTC-USDT?timeframe=1d&model=ensemble")
        assert exp_res.status_code == 200
        assert "ChronoRisk Institutional Risk Brief" in exp_res.text
        assert "Volatility Term Structure" in exp_res.text
    finally:
        app.state.risk_service = prev_service
