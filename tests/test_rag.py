"""Unit, leakage, and API integration tests for ChronoRisk RAG A+B engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.services.risk_service import RiskService
from src.evaluation.run_walk_forward import run_walk_forward
from src.ingestion.storage import save_to_parquet
from src.rag.news_store import NewsDocument, NewsRAGStore
from src.rag.pattern_retriever import CausalPatternRetriever, RAG_FEATURE_NAMES


def _make_ohlcv(symbol: str, n_bars: int = 220, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0002, 0.02, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    spread = np.abs(rng.normal(0.005, 0.002, size=n_bars))
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n_bars, freq="15min", tz="UTC"),
            "symbol": pd.Series([symbol] * n_bars, dtype="string"),
            "open": open_,
            "high": np.maximum(open_, close) * (1.0 + spread),
            "low": np.minimum(open_, close) * (1.0 - spread),
            "close": close,
            "volume": rng.uniform(1000.0, 3000.0, size=n_bars),
        }
    )


def test_pattern_retriever_no_future_leakage() -> None:
    rng = np.random.default_rng(99)
    n = 150
    X_orig = rng.normal(0.0, 1.0, size=(n, 8))
    y_vol_orig = np.abs(rng.normal(0.005, 0.002, size=n)) + 1e-4
    y_ret_orig = rng.normal(0.0, 0.005, size=n)

    X_mut = X_orig.copy()
    y_vol_mut = y_vol_orig.copy()
    y_ret_mut = y_ret_orig.copy()
    cutoff = 90
    X_mut[cutoff:] = 50.0
    y_vol_mut[cutoff:] = 0.5
    y_ret_mut[cutoff:] = -0.4

    r1 = CausalPatternRetriever(top_k=10, horizon=1, min_history=20).fit(X_orig[:cutoff], y_vol_orig[:cutoff], y_ret_orig[:cutoff])
    r2 = CausalPatternRetriever(top_k=10, horizon=1, min_history=20).fit(X_mut[:cutoff], y_vol_mut[:cutoff], y_ret_mut[:cutoff])

    out1 = r1.transform_train_causal(X_orig[:cutoff])
    out2 = r2.transform_train_causal(X_mut[:cutoff])
    assert out1.shape == (cutoff, len(RAG_FEATURE_NAMES))
    np.testing.assert_allclose(out1, out2, rtol=0.0, atol=0.0)


def test_news_store_respects_as_of_timestamp() -> None:
    t0 = pd.Timestamp("2026-12-01T12:00:00Z")
    docs = [
        NewsDocument("Bitcoin ETF inflows rise", "CoinDesk", "https://a.test", t0 - pd.Timedelta(hours=1), 0.5, 0.3),
        NewsDocument("Bitcoin flash crash warning", "CoinDesk", "https://b.test", t0 + pd.Timedelta(hours=2), -0.8, 0.9),
    ]
    store = NewsRAGStore(enable_network=False)
    store.add_documents(docs)

    res = store.retrieve(query="Bitcoin crash ETF", symbol="BTC/USDT", as_of_utc=t0, top_k=5)
    assert len(res) == 1
    assert res[0].title == "Bitcoin ETF inflows rise"


def test_rag_analogs_and_explain_endpoints(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    artifacts_dir = tmp_path / "artifacts"
    report_path = tmp_path / "benchmark.md"

    btc_df = _make_ohlcv("BTC/USDT", n_bars=220, seed=42)
    save_to_parquet(btc_df, symbol="BTC/USDT", timeframe="15m", raw_dir=raw_dir)
    run_walk_forward(
        symbol="BTC/USDT",
        timeframe="15m",
        model_choice="lightgbm",
        horizon=1,
        n_splits=2,
        max_train_size=120,
        raw_dir=raw_dir,
        artifacts_dir=artifacts_dir,
        report_path=report_path,
    )

    with TestClient(app) as client:
        service = RiskService(artifacts_dir=artifacts_dir, raw_dir=raw_dir)
        service.load_artifacts()
        app.state.risk_service = service

        offline_store = NewsRAGStore(enable_network=False)
        offline_store.refresh(force=True)
        app.state.news_store = offline_store

        analogs_res = client.get("/api/v1/rag/analogs/BTC-USDT?timeframe=15m&top_k=3")
        assert analogs_res.status_code == 200
        analogs_body = analogs_res.json()
        assert len(analogs_body["analogs"]) == 3

        explain_res = client.get("/api/v1/rag/explain/BTC-USDT?timeframe=15m&model=lightgbm&capital_usd=10000&top_k=3")
        assert explain_res.status_code == 200
        explain_body = explain_res.json()
        assert explain_body["risk_level"] in {"LOW", "MODERATE", "ELEVATED", "CRITICAL"}
        assert len(explain_body["analogs"]) == 3
        assert len(explain_body["news_items"]) >= 1
        assert "actionable_guidance" in explain_body


def test_pattern_retriever_float32_and_max_bank_cap() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(120, 6))
    y_vol = np.abs(rng.normal(0.01, 0.002, size=120)) + 1e-4
    y_ret = rng.normal(0.0, 0.01, size=120)

    ret = CausalPatternRetriever(top_k=10, horizon=1, min_history=20, max_bank_size=50).fit(X, y_vol, y_ret)
    assert ret._bank_norm is not None
    assert ret._bank_norm.dtype == np.float32
    assert len(ret._bank_norm) == 50

    out_train = ret.transform_train_causal(X)
    assert out_train.shape == (120, len(RAG_FEATURE_NAMES))
    assert not np.isnan(out_train).any()


def test_news_store_precomputed_tfidf_and_vietnamese_fpt() -> None:
    t0 = pd.Timestamp("2026-12-09T12:00:00Z")
    docs = [
        NewsDocument("FPT tăng mạnh nhờ mua ròng khối ngoại và kỳ vọng lãi suất giảm", "CafeF VN", "https://cafef.vn", t0 - pd.Timedelta(hours=1), 0.6, 0.4),
        NewsDocument("QQQ drops as Fed signals hawkish rate path", "Yahoo QQQ", "https://finance.yahoo.com", t0 - pd.Timedelta(hours=2), -0.7, 0.7),
    ]
    store = NewsRAGStore(enable_network=False)
    store.add_documents(docs)
    vec_id = id(store._vectorizer)
    assert store._doc_matrix is not None

    res_fpt = store.retrieve(query="FPT vnindex lãi suất", symbol="FPT", as_of_utc=t0, top_k=2)
    assert res_fpt[0].source == "CafeF VN"
    assert id(store._vectorizer) == vec_id  # Reused cached vectorizer without refitting


def test_news_store_bigrams_negation_and_time_decay() -> None:
    from src.rag.news_store import score_headline

    s_cut, _ = score_headline("Fed rate cut sparks massive ETF inflow")
    s_hike, r_hike = score_headline("Fed rate hike triggers flash crash")
    s_neg, _ = score_headline("Bitcoin outlook is not bullish today")
    assert s_cut > 0.0
    assert s_hike < 0.0 and r_hike >= 0.5
    assert s_neg < 0.0

    t0 = pd.Timestamp("2026-12-10T12:00:00Z")
    docs = [
        NewsDocument("Bitcoin ETF inflow surges on macro easing", "New Desk", "https://example.com/1", t0 - pd.Timedelta(hours=1), 0.7, 0.4),
        NewsDocument("Bitcoin ETF inflow surges on macro easing", "Old Desk", "https://example.com/2", t0 - pd.Timedelta(hours=72), 0.7, 0.4),
    ]
    store = NewsRAGStore(enable_network=False)
    store.add_documents(docs)
    res = store.retrieve(query="bitcoin etf inflow", symbol="BTC/USDT", as_of_utc=t0, top_k=2)
    assert res[0].source == "New Desk"
    assert res[0].relevance_score > res[1].relevance_score
