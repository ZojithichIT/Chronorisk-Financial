# ChronoRisk Development Roadmap (AI/ML Engineer + Quant Risk Analyst)

This roadmap outlines the 3-milestone expansion agreed upon for positioning **ChronoRisk** as a production-grade **Multi-Asset Volatility & Portfolio Risk Engine** combining **Quantitative Risk Modeling** and **Causal RAG + MLOps**.

---

## Milestone 1 — Multi-Asset Expansion & Resource-Efficient RAG (`exp/multi-asset-rag-opt`)
- **6-Asset Multi-Market Coverage:**
  - **Crypto (15m & 1d via `ccxt`):** `BTC/USDT`, `ETH/USDT`, `SOL/USDT`
  - **US Equities (1d via `yfinance`):** `SPY`, `QQQ`
  - **Vietnam Equities (1d via `vnstock` / `yfinance` fallback):** `FPT`
- **RAG A Optimization (Time-Series Pattern RAG):**
  - Store memory bank in `float32` and cap at the most recent `3,000` bars per asset (`~0.12 MB/asset`) for fast cosine retrieval.
  - Cache Top-K historical analogs per closed candle (`(symbol, timeframe, bar_ts, top_k)`) so repeated intraday ticks reuse cached results in `< 0.1ms`.
- **RAG B Optimization (Shared News & Macro Corpus):**
  - Extend free RSS feeds to cover **QQQ** (`Yahoo Finance`) and **Vietnam Equities** (`CafeF`, `Vietstock`) with bilingual EN/VN financial sentiment & event-risk scoring.
  - Precompute and cache the shared `TfidfVectorizer` + document matrix once per 10-minute refresh cycle instead of re-fitting per API request.

---

## Milestone 2 — Portfolio Risk Engine & Fat-Tail Calibration (`exp/portfolio-risk-engine`)
- **Multi-Asset Portfolio Risk:**
  - Dynamic **EWMA / rolling correlation & covariance matrix** across held assets.
  - **Portfolio VaR 95%/99% & CVaR** vs. standalone sum of VaRs (**Diversification Benefit**).
  - **Historical & Hypothetical Stress Testing** (e.g., `-15%` Crypto Shock, `2020-03` Liquidity Crunch, Rate-Hike Shock).
- **Fat-Tail & Sequential Calibration:**
  - **Student-t / Cornish-Fisher VaR** alongside Gaussian parametric VaR for heavy-tailed crypto returns.
  - **Christoffersen Independence Test** (testing for clustered VaR breaches alongside Kupiec POF).

---

## Milestone 3 — MLOps, CI/CD & Portfolio Polish (`exp/mlops-ci-polish`)
- **GitHub Actions CI:** Automated `pytest` (unit, leakage, RAG, API) on every push and pull request.
- **Model Drift Monitor:** Rolling window tracker alerting when `Kupiec p < 0.05` or `QLIKE` drifts above baseline threshold.
- **Documentation & Showcase:** Real Dashboard screenshots, architecture diagrams, and portfolio stress-test examples in `README.md`.
