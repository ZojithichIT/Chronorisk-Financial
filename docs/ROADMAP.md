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

---

## Milestone 4–5 — Causal ACI Ensemble, Unslop UI & MLOps Hot-Reload
- **Causal Volatility Ensemble + ACI (`src/models/ensemble.py`):** Inverse-QLIKE weighting across `GARCH + LightGBM + LSTM` with Adaptive Conformal Inference (`aci_eta=0.15`, `shock_z_threshold=2.5`) achieving **7/7 PASS** on both Kupiec and Christoffersen across all 6 assets.
- **Volatility-Targeted Backtest + Rebalance Deadband (`src/evaluation/backtest.py`):** 10% deadband reduces turnover by 29%–81% while preserving MDD reduction (`BTC 1d`: `50.27% -> 14.09%`).
- **MLOps Retrain & Alerting:** Background walk-forward retraining with atomic hot-reload (`POST /api/v1/monitoring/retrain/{symbol}`) and cooldown-protected webhook alerts (`CHRONORISK_ALERT_WEBHOOK_URL`).

---

## Milestone 6–8 — Portfolio Optimizer, RAG v2 & Institutional Risk Desk
- **Causal EWMA Portfolio Optimizer:** `Risk Parity` & `Minimum Variance` (`GET /api/v1/portfolio/optimize`), **Contagion Monitor** (`CONTAGION_SPIKE` / `DECORRELATED`), and **Beta-Propagated What-If Shock Simulator** (`POST /api/v1/portfolio/shock`).
- **Multi-Horizon Term Structure & Risk Fan Cone (`src/models/term_structure.py`):** GARCH mean-reverting multi-bar volatility cone (`Contango / Backwardation / Flat`).
- **Causal Regime Detector & Pre-Trade Guardrail (`src/evaluation/regime_detector.py`, `src/evaluation/pretrade.py`):** `CALM / NORMAL / STRESS / CRISIS` classification with 4×4 Markov transition matrix, regime leverage haircuts, Student-t stop-loss hit probability, liquidation vs. `VaR 99%` checks, and Markdown Risk Brief export (`GET /api/v1/report/export/{symbol}`).

---

## Milestone 9 — Basel III Expected Shortfall Backtest, Crash Replay & CV Polish
- **Acerbi-Szekely $Z_2$ Expected Shortfall Test (`src/evaluation/risk_metrics.py`):** Validates tail-loss depth calibration alongside Kupiec & Christoffersen in `Validation`.
- **Interactive Historical Crash Replay (`src/evaluation/backtest.py`):** Automatically surfaces Top 3 worst peak-to-trough drawdown windows for one-click zoom comparison in `Backtest`.
- **Integration & Marker Suite:** 63/63 `pytest` tests (`unit` & `integration` markers), including full E2E, invalid-input, edge-case, and fault-tolerance coverage.
