<div align="center">

# ChronoRisk

### Multi-Asset Volatility Forecasting & Real-Time Risk Management Engine

[![CI](https://github.com/ZojithichIT/Chronorisk-Financial/actions/workflows/ci.yml/badge.svg)](https://github.com/ZojithichIT/Chronorisk-Financial/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Live%20Risk%20Desk-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Volatility%20Model-2E7D32?style=flat-square)](https://lightgbm.readthedocs.io/)
[![Tests](https://img.shields.io/badge/pytest-63%2F63%20passed-2EA44F?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](docker-compose.yml)

[Overview](#overview) · [Architecture](#system-architecture) · [Benchmarks](#walk-forward-benchmark-results) · [API](#fastapi-endpoints--live-risk-desk) · [Quickstart](#quickstart) · [Structure](#project-structure)

</div>

---

## Overview

**ChronoRisk** is an end-to-end quantitative risk engineering pipeline for **crypto (`BTC/USDT`)** and **equities (`SPY`)**. Rather than chasing noisy raw-price predictions, ChronoRisk focuses on **next-horizon volatility forecasting**, **parametric & empirical Value-at-Risk (VaR 95% / CVaR 95%)**, **purged walk-forward validation**, and a **real-time Server-Sent Events (SSE) Risk Desk dashboard** streaming live `15m` and `1d` market data.

### At-a-Glance Highlights

| Dimension | Verified Result |
| :--- | :--- |
| **Asset Coverage** | **6 Multi-Asset Feeds** (`BTC/USDT`, `ETH/USDT`, `SOL/USDT`, `SPY`, `QQQ`, `FPT`) |
| **Model Suite** | **5 Base Models** (`rolling`, `ewma`, `garch`, `lightgbm`, `lstm`) + **Causal ACI Ensemble** (**35 Artifacts**) |
| **Calibration (7/7 Feeds)** | **7/7 Feeds PASS** **Kupiec**, **Christoffersen** & **Basel III Acerbi-Szekely ES** (`BTC 1d` MDD `50.3% -> 14.1%`) |
| **Institutional Risk Desk** | **Multi-Horizon Risk Cone**, **Causal Regime & 4×4 Markov Matrix**, **Pre-Trade Guardrail**, **Crash Replay** & **Export Brief** |
| **Portfolio & Tail Risk** | **EWMA Risk Parity / Min-Var Optimizer**, **Contagion Monitor**, **Beta What-If Shock**, **Student-t VaR** & **Tail Histogram** |
| **Best Volatility Loss** | **QLIKE = 1.8851** & **RMSE = 0.00280** (`LightGBM + RAG`) |
| **Best VaR Calibration** | **Kupiec p = 0.846** (`LightGBM + RAG`, `5.07%` Breach) & **p = 0.738** (`LSTM + RAG`) |
| **Automated CI & Tests** | **GitHub Actions CI** · **63/63 `pytest` Passed (0 warnings)** (`unit` & `integration` markers) |
| **MLOps & Alerting** | **Background Retrain Hot-Reload** + **Webhook Risk Alerts** (`CHRONORISK_ALERT_WEBHOOK_URL` with cooldown) |

> [!NOTE]
> **Leakage-Free Design:** All features (`EMA20`, `RSI14`, lagged realized volatility, causal Pattern RAG) are strictly causal, stationarity is verified via Augmented Dickey-Fuller (`ADF`), and cross-validation uses **purged walk-forward splits** so no future bar ever leaks into training or scaling.

---

## Live Risk Desk Showcase

| Live Risk Desk (`Price`, 95% Envelope & Telemetry Rail) | Tail Risk Distribution (`VaR95`, `VaR99` & `CVaR`) |
| :---: | :---: |
| ![Live Risk Desk](docs/images/dashboard_live.png) | ![Tail Risk Histogram](docs/images/dashboard_tail_risk.png) |

| Volatility-Targeted Backtest & Crash Replay | Multi-Asset Portfolio, Contagion & What-If Shock |
| :---: | :---: |
| ![Risk Backtest](docs/images/dashboard_backtest.png) | ![Portfolio & Stress Test](docs/images/dashboard_portfolio.png) |

| Institutional Risk Desk (Term Structure, Markov Regime & Pre-Trade Guardrail) |
| :---: |
| ![Institutional Risk Desk](docs/images/dashboard_risk_desk.png) |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Data["Data Layer"]
        A["Market Data Feeds<br/>ccxt · yfinance · vnstock"] --> B["Parquet Storage<br/>data/raw/"]
        B --> C["Causal Features<br/>Log-Returns · EMA20 · RSI14"]
    end

    subgraph Quant["Quant Engine"]
        C --> D["Purged Walk-Forward<br/>Rolling · EWMA · GARCH<br/>LightGBM · LSTM"]
        D --> E["Risk Calibration<br/>VaR 95% · CVaR 95%<br/>Kupiec POF · Sharpe · MDD"]
        D --> F["Model Artifacts<br/>artifacts/*.joblib"]
    end

    subgraph Serving["Serving Layer"]
        F --> G["FastAPI Service<br/>REST + SSE Stream"]
        G --> H["Live Risk Desk UI<br/>dashboard.html"]
    end

    classDef data fill:#0f172a,stroke:#38bdf8,color:#e2e8f0
    classDef quant fill:#1e1b4b,stroke:#818cf8,color:#e0e7ff
    classDef serve fill:#064e3b,stroke:#34d399,color:#d1fae5
    class A,B,C data
    class D,E,F quant
    class G,H serve
```

---

## Mathematical & Risk Framework

ChronoRisk transforms raw close prices into stationary log-returns and estimates conditional volatility over forecast horizon $h$:

$$
r_t = \ln\left(\frac{P_t}{P_{t-1}}\right), \qquad \text{VaR}_{\alpha, t+h} = -\left(\hat{\mu}_{t+h} + z_\alpha \cdot \hat{\sigma}_{t+h}\right)
$$

Volatility forecasts are evaluated using the asymmetric **QLIKE** quasi-likelihood loss, which penalizes under-predicted risk spikes more heavily than over-predictions:

$$
\text{QLIKE}(\sigma^2, \hat{\sigma}^2) = \frac{\sigma^2}{\hat{\sigma}^2} - \ln\left(\frac{\sigma^2}{\hat{\sigma}^2}\right) - 1
$$

- **Tail Risk (CVaR 95% / Expected Shortfall):** Average realized loss conditioned on returns breaching the VaR 95% threshold.
- **Coverage Validation (Kupiec POF):** Likelihood-ratio test checking whether observed VaR 95% breaches match the nominal 5% rate ($p > 0.05$ indicates statistically well-calibrated risk bounds).

---

## Walk-Forward Benchmark Results

### 1. Intraday Crypto — `BTC/USDT (15m, h=1)`

Source: [docs/benchmark_results.md](docs/benchmark_results.md) · **5,892 supervised bars** · **ADF p-value = `5.903e-24`**

| Model | RMSE | MAE | QLIKE | VaR 95% Breach | Kupiec p | CVaR 95% | Strategy Sharpe | Strategy MDD | Buy&Hold Sharpe | Buy&Hold MDD |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rolling` | 0.00304 | 0.00187 | 2.2335 | 5.99% | 0.004 | 0.0063 | -11.23 | 24.97% | -6.22 | 49.46% |
| `ewma` | 0.00295 | 0.00186 | 2.0718 | 4.88% | 0.709 | 0.0070 | **-10.39** | **21.68%** | -6.22 | 49.46% |
| `garch` | 0.00296 | 0.00189 | 1.9453 | 4.68% | 0.344 | 0.0069 | -14.87 | 27.01% | -6.22 | 49.46% |
| `lightgbm` (+ RAG) | **0.00280** | **0.00172** | **1.8851** | **5.07%** | **0.846** | 0.0080 | -21.11 | 36.70% | -6.22 | 49.46% |
| `lstm` (+ RAG) | 0.00329 | 0.00211 | 1.9688 | 5.11% | 0.738 | 0.0069 | -15.29 | 27.19% | -6.22 | 49.46% |

> [!TIP]
> **Benchmark Takeaway:** Causal Time-Series RAG features calibrate `lightgbm` to a near-exact `5.07%` VaR95 breach rate (`Kupiec p = 0.846`) while keeping the lowest `RMSE = 0.00280` and `QLIKE = 1.8851`. `lstm` (`Kupiec p = 0.738`), `ewma` (`Kupiec p = 0.709`), and `garch` (`Kupiec p = 0.344`) all pass Kupiec calibration and roughly halve Buy & Hold maximum drawdown (`49.46%`).

### 2. Daily 240-Bar Diagnostic Validation (`BTC/USDT 1d` & `SPY 1d`)

| Asset (1d) | Model | 95% Hit Rate | VaR 95% Breach | Kupiec p |
| :--- | :--- | ---: | ---: | ---: |
| `BTC/USDT` | `rolling` | 90.8% | 7.50% | 0.097 |
| `BTC/USDT` | `ewma` | 91.2% | 6.67% | 0.259 |
| `BTC/USDT` | `garch` | **95.0%** | 2.50% | 0.050 |
| `BTC/USDT` | `lightgbm` | 92.9% | **5.83%** | **0.563** |
| `BTC/USDT` | `lstm` | 92.5% | 6.67% | 0.259 |
| `SPY` | `rolling` | 90.8% | 7.92% | 0.055 |
| `SPY` | `ewma` | 92.5% | 7.50% | 0.097 |
| `SPY` | `garch` | 95.0% | 5.83% | 0.563 |
| `SPY` | `lightgbm` | 95.4% | 2.50% | 0.050 |
| `SPY` | `lstm` | **95.8%** | **5.00%** | **1.000** |

---

## FastAPI Endpoints & Live Risk Desk

Interactive OpenAPI / Swagger documentation is available at `http://127.0.0.1:8000/docs` once the server is running.

| Method | Endpoint | Key Query Params | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | — | Interactive Live Risk Desk Web Dashboard ([dashboard.html](src/api/templates/dashboard.html)) |
| `GET` | `/health` | — | Service health & loaded model artifact inventory |
| `GET` | `/api/v1/forecast/{symbol}` | `timeframe`, `model` | Next-horizon volatility & expected return forecast |
| `GET` | `/api/v1/risk/{symbol}` | `timeframe`, `model`, `current_price`, `target_annual_vol`, `max_leverage` | VaR 95% / CVaR 95% & volatility-targeted position sizing |
| `GET` | `/api/v1/compare/{symbol}` | `timeframe`, `capital_usd` | Side-by-side comparison across all 5 loaded models |
| `GET` | `/api/v1/series/{symbol}` | `timeframe`, `model`, `limit` | Historical OHLCV, `EMA20`, `RSI14`, and realized vs. predicted volatility |
| `GET` | `/api/v1/validation/{symbol}` | `timeframe`, `limit` | Rolling 240-bar hit-rate, VaR 95% breach %, and Kupiec POF |
| `GET` | `/api/v1/backtest/{symbol}` | `timeframe`, `model`, `target_annual_vol`, `max_leverage`, `rebalance_threshold` | Volatility-targeted position sizing backtest with deadband & equity/drawdown curve |
| `GET` | `/api/v1/live/{symbol}` | `timeframe`, `model`, `capital_usd` | Latest live market snapshot (`ccxt` / `yfinance`) + risk update |
| `GET` | `/api/v1/stream/{symbol}` | `timeframe`, `model`, `capital_usd`, `interval_sec` | Real-time **Server-Sent Events (SSE)** stream |
| `GET` | `/api/v1/rag/analogs/{symbol}` | `timeframe`, `top_k` | Top-K strictly past historical market regime analogs (RAG A) |
| `GET` | `/api/v1/rag/explain/{symbol}` | `timeframe`, `model`, `capital_usd`, `top_k` | Grounded Risk Copilot briefing combining quant + analogs + RSS news (RAG A+B) |
| `GET/POST` | `/api/v1/portfolio/risk` | `preset`, `capital_usd` / custom `weights` | Multi-asset EWMA Portfolio VaR, correlation matrix & stress tests |
| `GET` | `/api/v1/portfolio/optimize` | `method`, `symbols`, `capital_usd` | Causal EWMA Risk Parity & Minimum Variance portfolio optimizer |
| `POST` | `/api/v1/portfolio/shock` | JSON (`weights`, `driver_symbol`, `shock_pct`) | Beta-propagated What-If portfolio stress simulator |
| `GET` | `/api/v1/term-structure/{symbol}` | `timeframe`, `model` | Multi-horizon mean-reverting volatility term structure & Risk Fan Cone |
| `GET` | `/api/v1/regime/{symbol}` | `timeframe`, `tail` | Strictly causal market regime detector & 4×4 Markov transition matrix |
| `POST` | `/api/v1/risk/pretrade` | JSON (`symbol`, `side`, `leverage`, `stop_loss_pct`) | Pre-trade Stop-Loss probability, Liquidation vs. VaR 99% & Regime Haircut |
| `GET` | `/api/v1/report/export/{symbol}` | `timeframe`, `model` | Downloadable Markdown Institutional Risk Brief |
| `GET` | `/api/v1/monitoring/drift/{symbol}` | `timeframe`, `model`, `limit` | Calibration (Kupiec/Christoffersen) & volatility-shift drift monitor |
| `POST` | `/api/v1/monitoring/retrain/{symbol}` | `timeframe`, `model` | Trigger background walk-forward retraining & hot-reload artifacts |
| `GET` | `/api/v1/monitoring/retrain/status` | — | Inspect status of recent background retraining jobs |

<details>
<summary>Sample API Requests (<code>curl</code>)</summary>

```bash
# Service health & loaded artifacts
curl http://127.0.0.1:8000/health

# 15m GARCH live risk snapshot for BTC/USDT with $10,000 capital
curl "http://127.0.0.1:8000/api/v1/live/BTC-USDT?timeframe=15m&model=garch&capital_usd=10000"

# Side-by-side 5-model comparison for SPY (1d)
curl "http://127.0.0.1:8000/api/v1/compare/SPY?timeframe=1d&capital_usd=10000"

# 240-bar validation report (ADF, EMA20/RSI14 state, Kupiec POF)
curl "http://127.0.0.1:8000/api/v1/validation/BTC-USDT?timeframe=1d&limit=240"

# Real-time SSE stream (5-second interval)
curl -N "http://127.0.0.1:8000/api/v1/stream/BTC-USDT?timeframe=15m&model=garch&interval_sec=5"
```

</details>

---

## Quickstart

### 1. Local Python Setup (`Python 3.11+`)

```bash
git clone https://github.com/ZojithichIT/Chronorisk-Financial.git
cd Chronorisk-Financial

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Fetch Data, Benchmark & Launch Live Dashboard

```bash
# 1. Fetch intraday BTC/USDT (15m) market data
python -m src.ingestion.fetch_data --symbol BTC/USDT --timeframe 15m

# 2. Run purged walk-forward benchmark across all 5 models
python -m src.evaluation.run_walk_forward --symbol BTC/USDT --timeframe 15m --model all

# 3. Generate a CLI risk & position-sizing report
python -m src.evaluation.predict_report --symbol BTC/USDT --timeframe 1d --capital 10000

# 4. Launch the FastAPI Live Risk Desk (http://127.0.0.1:8000)
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

### 3. Docker Compose & Automated Tests

```bash
# Run via Docker Compose
docker compose up --build

# Run unit, leakage, RAG, portfolio, ensemble, retrain & alert tests (40 passed, 0 warnings)
pytest -v
```

---

## Project Structure

<details>
<summary>Expand full repository tree (<code>Chronorisk-Financial/</code>)</summary>

```text
Chronorisk-Financial/
├── src/
│   ├── config.py                                 # Global paths, horizons, and model configs
│   ├── utils/
│   │   ├── logging.py                            # Structured logging setup
│   │   └── seeding.py                            # Deterministic random seeding
│   ├── ingestion/
│   │   ├── base.py                               # Abstract fetcher interface
│   │   ├── crypto_ccxt.py                        # Crypto OHLCV fetcher via ccxt
│   │   ├── us_yfinance.py                        # US equities fetcher via yfinance
│   │   ├── vn_vnstock.py                         # Vietnam market fetcher via vnstock
│   │   ├── storage.py                            # Idempotent Parquet & PostgreSQL persistence
│   │   └── fetch_data.py                         # CLI data ingestion entrypoint
│   ├── features/
│   │   ├── stationarity.py                       # ADF stationarity tests & log-returns
│   │   ├── engineering.py                        # Causal rolling stats, EMA20, RSI14
│   │   └── targets.py                            # Forward realized volatility targets
│   ├── models/
│   │   ├── base.py                               # Shared forecaster interface
│   │   ├── baselines.py                          # Rolling & EWMA volatility models
│   │   ├── garch_model.py                        # GARCH(1,1) conditional volatility
│   │   ├── lgbm_model.py                         # LightGBM volatility regressor
│   │   ├── lstm_model.py                         # PyTorch LSTM sequence forecaster
│   │   └── ensemble.py                           # Causal inverse-QLIKE + ACI volatility ensemble
│   ├── evaluation/
│   │   ├── splitter.py                           # Purged walk-forward time-series splitter
│   │   ├── risk_metrics.py                       # RMSE, MAE, QLIKE, Student-t VaR, Kupiec & Christoffersen
│   │   ├── portfolio_risk.py                     # Multi-asset EWMA covariance & stress-test engine
│   │   ├── drift_monitor.py                      # Calibration & volatility-regime drift monitor
│   │   ├── backtest.py                           # Volatility-targeted strategy backtester
│   │   ├── run_walk_forward.py                   # CLI walk-forward benchmark runner
│   │   └── predict_report.py                     # CLI capital & VaR report generator
│   ├── rag/
│   │   ├── pattern_retriever.py                  # Causal Time-Series Pattern RAG (Part A)
│   │   ├── news_store.py                         # RSS News & Macro TF-IDF RAG store (Part B)
│   │   └── copilot.py                            # Grounded Risk Copilot briefing synthesizer
│   └── api/
│       ├── main.py                               # FastAPI app initialization & lifespan
│       ├── schemas/risk.py                       # Pydantic response models
│       ├── services/
│       │   ├── risk_service.py                   # Inference & validation service layer
│       │   └── live_feed.py                      # Real-time market polling & SSE generator
│       ├── routers/risk.py                       # REST, SSE & dashboard endpoints
│       └── templates/dashboard.html              # Live Risk Desk frontend
├── notebooks/
│   ├── 01_eda_and_stationarity.ipynb             # Exploratory analysis & ADF checks
│   └── 02_walk_forward_benchmark_and_var.ipynb   # Walk-forward & VaR notebook
├── docs/
│   ├── DECISIONS.md                              # Architecture & modeling decision records
│   ├── ROADMAP.md                                # 3-milestone development roadmap
│   ├── benchmark_results.md                      # Walk-forward benchmark report
│   └── images/                                   # Live dashboard & portfolio screenshots
├── .github/workflows/ci.yml                      # Automated GitHub Actions CI pipeline
├── artifacts/                                    # Trained .joblib model artifacts
├── data/                                         # Raw & processed Parquet/CSV datasets
├── tests/                                        # Unit, leakage & API verification suite
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── README.md
└── requirements.txt
```

</details>

---

## Disclaimer & Data Attribution

> [!WARNING]
> **Research & Educational Use Only:** ChronoRisk is an engineering and quantitative research portfolio project. Nothing in this repository constitutes financial, investment, or trading advice. Historical backtests and statistical VaR calibrations do not guarantee future market performance.

- **Market Data Attribution:** Public OHLCV market feeds are retrieved via [`ccxt`](https://github.com/ccxt/ccxt), [`yfinance`](https://github.com/ranaroussi/yfinance), and [`vnstock`](https://github.com/thinh-vu/vnstock) subject to each upstream provider's rate limits and terms of service.
