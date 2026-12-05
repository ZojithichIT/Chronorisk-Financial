# ChronoRisk — Multi-Asset Volatility Forecasting & Risk Management Engine

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Live%20Risk%20Desk-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Quantile%20%26%20Vol-2E7D32)](https://lightgbm.readthedocs.io/)
[![Tests](https://img.shields.io/badge/pytest-20%20passed-success)](tests/)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?logo=docker&logoColor=white)](docker-compose.yml)

**ChronoRisk** is an end-to-end quantitative risk engineering pipeline for **crypto (`BTC/USDT`)** and **equities (`SPY`)**. Rather than chasing noisy raw-price predictions, ChronoRisk focuses on **next-horizon volatility forecasting**, **parametric & empirical Value-at-Risk ($\text{VaR}_{95\%}$ / $\text{CVaR}_{95\%}$)**, **purged walk-forward validation**, and a **real-time Server-Sent Events (SSE) Risk Desk dashboard** streaming live `15m` / `1d` market data.

---

## Key Highlights

- **Leakage-Free Time-Series Pipeline:** Stationary log-returns verified via Augmented Dickey-Fuller (`ADF p = 9.932e-23` on `BTC/USDT 15m`), strict causal feature engineering (`EMA20`, `RSI14`, lagged realized volatility), and purged walk-forward splitting to prevent look-ahead bias.
- **5-Model Benchmark Suite:** Compares classical econometric baselines (**Rolling Volatility**, **EWMA**, **GARCH(1,1)**) against ML/DL architectures (**LightGBM** and **PyTorch LSTM**).
- **Statistical Risk Calibration:** Evaluates tail-risk coverage using **VaR Breach Rate**, **Kupiec Proportion of Failures (POF) Likelihood Ratio Test**, **CVaR / Expected Shortfall**, and **QLIKE** loss.
- **Live Streaming Risk Desk (`FastAPI` + `SSE`):** Real-time Web Dashboard (`GET /`) and REST + SSE API (`/api/v1/stream/{symbol}`) with live `ccxt` / `yfinance` feeds, position sizing recommendations, and 240-bar diagnostic validation overlays.

---

## System Architecture

```mermaid
flowchart LR
    A["Market Data Feeds<br/>(ccxt · yfinance · vnstock)"] --> B["Parquet Storage<br/>(data/raw/)"]
    B --> C["Stationary Features & Targets<br/>(Log-Returns · EMA20 · RSI14)"]
    C --> D["Purged Walk-Forward Engine<br/>(Rolling · EWMA · GARCH · LightGBM · LSTM)"]
    D --> E["Risk & Backtest Calibration<br/>(VaR95 · CVaR95 · Kupiec POF · Sharpe · MDD)"]
    D --> F["Model Artifacts<br/>(artifacts/*.joblib)"]
    F --> G["FastAPI Service & Live Feed<br/>(REST + SSE Stream)"]
    G --> H["Live Risk Desk UI<br/>(src/api/templates/dashboard.html)"]
```

---

## Mathematical & Risk Framework

ChronoRisk transforms raw close prices $P_t$ into stationary log-returns and estimates conditional volatility $\hat{\sigma}_{t+h}$ over horizon $h$:

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right), \qquad \text{VaR}_{\alpha, t+h} = -\left(\hat{\mu}_{t+h} + z_\alpha \cdot \hat{\sigma}_{t+h}\right)$$

- **Volatility Accuracy (`QLIKE`):** Asymmetric quasi-likelihood loss penalizing under-predicted risk spikes more heavily than over-predictions:
  $$\text{QLIKE}(\sigma^2, \hat{\sigma}^2) = \frac{\sigma^2}{\hat{\sigma}^2} - \ln\left(\frac{\sigma^2}{\hat{\sigma}^2}\right) - 1$$
- **Tail Risk (`CVaR` / Expected Shortfall):** Average loss conditioned on breaches exceeding $\text{VaR}_{95\%}$.
- **Coverage Validation (`Kupiec POF`):** Tests whether the observed $\text{VaR}_{95\%}$ breach frequency matches the theoretical $5\%$ nominal rate ($p > 0.05$ indicates statistically well-calibrated risk bounds).

---

## Walk-Forward Benchmark Results

### 1. Intraday Crypto — `BTC/USDT (15m, h=1)`
Source: [docs/benchmark_results.md](docs/benchmark_results.md)
- **Supervised Dataset Size:** `5,758` bars
- **Stationarity Check (`ADF` p-value on log-returns):** `9.932e-23`

| Model | RMSE | MAE | QLIKE | VaR95 Breach % | Kupiec p | CVaR95 | Strategy Sharpe | Strategy MDD | Buy&Hold Sharpe | Buy&Hold MDD |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rolling` | 0.00292 | 0.00179 | 2.2440 | 6.16% | 0.001 | 0.0062 | -12.46 | 25.56% | -7.60 | 49.46% |
| `ewma` | 0.00282 | 0.00177 | 2.0803 | **4.99%** | **0.971** | 0.0068 | **-11.46** | **22.10%** | -7.60 | 49.46% |
| `garch` | 0.00280 | 0.00174 | 2.0131 | 4.82% | 0.589 | 0.0067 | -15.69 | 28.43% | -7.60 | 49.46% |
| `lightgbm` | **0.00268** | **0.00169** | **1.8811** | 4.70% | 0.366 | 0.0080 | -24.94 | 39.16% | -7.60 | 49.46% |
| `lstm` | 0.00299 | 0.00175 | 1.8860 | 4.82% | 0.589 | 0.0077 | -18.15 | 30.06% | -7.60 | 49.46% |

> **Key Takeaway:** `lightgbm` achieves the lowest point-forecast error (`RMSE = 0.00268`, `QLIKE = 1.8811`), while `ewma` (`Kupiec p = 0.971`, breach `4.99%`), `garch`, and `lstm` (`Kupiec p = 0.589`) maintain statistically well-calibrated `VaR95` risk bounds and cut maximum drawdown roughly in half compared to Buy & Hold (`49.46%`).

### 2. Daily 240-Bar Diagnostic Validation (`BTC/USDT 1d` & `SPY 1d`)

| Asset (1d) | Model | 95% Hit Rate | VaR95 Breach % | Kupiec p |
| :--- | :--- | ---: | ---: | ---: |
| `BTC/USDT` | `rolling` | 91.2% | 6.67% | 0.259 |
| `BTC/USDT` | `ewma` | 91.7% | 5.83% | **0.563** |
| `BTC/USDT` | `garch` | 95.4% | 1.67% | 0.006 |
| `BTC/USDT` | `lightgbm` | 92.1% | 4.17% | 0.542 |
| `BTC/USDT` | `lstm` | **95.8%** | 2.92% | 0.109 |
| `SPY` | `rolling` | 90.8% | 7.92% | 0.055 |
| `SPY` | `ewma` | 92.5% | 7.50% | 0.097 |
| `SPY` | `garch` | 95.0% | 5.83% | 0.563 |
| `SPY` | `lightgbm` | 94.2% | **4.58%** | **0.764** |
| `SPY` | `lstm` | **96.7%** | 3.75% | 0.353 |

---

## FastAPI Endpoints & Live Risk Desk

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive Live Risk Desk Web Dashboard ([src/api/templates/dashboard.html](src/api/templates/dashboard.html)) |
| `GET` | `/health` | Service health & model artifact status check |
| `GET` | `/api/v1/forecast/{symbol}` | Next-horizon volatility & confidence interval forecast |
| `GET` | `/api/v1/risk/{symbol}` | $\text{VaR}_{95\%}$, $\text{CVaR}_{95\%}$, and volatility-targeted position sizing |
| `GET` | `/api/v1/compare/{symbol}` | Cross-model benchmark comparison (`rolling`, `ewma`, `garch`, `lightgbm`, `lstm`) |
| `GET` | `/api/v1/series/{symbol}` | Historical OHLCV, `EMA20`, `RSI14`, and realized vs. predicted volatility series |
| `GET` | `/api/v1/validation/{symbol}` | Rolling 240-bar hit-rate, VaR breach %, and Kupiec POF diagnostics |
| `GET` | `/api/v1/live/{symbol}` | Latest live market snapshot (`ccxt` / `yfinance`) with on-the-fly risk update |
| `GET` | `/api/v1/stream/{symbol}` | Real-time **Server-Sent Events (SSE)** stream for continuous dashboard updates |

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

### 2. Fetch Data, Train/Evaluate & Launch Live Dashboard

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

### 3. Docker Compose

```bash
docker compose up --build
```

### 4. Automated Test Suite (`pytest`)

```bash
pytest -v
# Latest verified run: 20 passed
```

---

## Project Structure

```text
chronorisk-financial-timeseries/
├── src/
│   ├── config.py                     # Global paths, horizons, and model configs
│   ├── utils/
│   │   ├── logging.py                # Structured logging setup
│   │   └── seeding.py                # Deterministic random seeding
│   ├── ingestion/
│   │   ├── base.py                   # Abstract fetcher interface
│   │   ├── crypto_ccxt.py            # Crypto OHLCV fetcher via ccxt
│   │   ├── us_yfinance.py            # US equities fetcher via yfinance
│   │   ├── vn_vnstock.py             # Vietnam market fetcher via vnstock
│   │   ├── storage.py                # Idempotent Parquet persistence
│   │   └── fetch_data.py             # CLI data ingestion entrypoint
│   ├── features/
│   │   ├── stationarity.py           # ADF stationarity tests & log-returns
│   │   ├── engineering.py            # Causal rolling stats, EMA20, RSI14
│   │   └── targets.py                # Forward realized volatility targets
│   ├── models/
│   │   ├── base.py                   # Shared forecaster interface
│   │   ├── baselines.py              # Rolling & EWMA volatility models
│   │   ├── garch_model.py            # GARCH(1,1) conditional volatility
│   │   ├── lgbm_model.py             # LightGBM volatility regressor
│   │   └── lstm_model.py             # PyTorch LSTM sequence forecaster
│   ├── evaluation/
│   │   ├── splitter.py               # Purged walk-forward time-series splitter
│   │   ├── risk_metrics.py           # RMSE, MAE, QLIKE, VaR, CVaR, Kupiec POF
│   │   ├── backtest.py               # Volatility-targeted strategy backtester
│   │   ├── run_walk_forward.py       # CLI walk-forward benchmark runner
│   │   └── predict_report.py         # CLI capital & VaR report generator
│   └── api/
│       ├── main.py                   # FastAPI app initialization & lifespan
│       ├── schemas/risk.py           # Pydantic response models
│       ├── services/
│       │   ├── risk_service.py       # Inference & validation service layer
│       │   └── live_feed.py          # Real-time market polling & SSE generator
│       ├── routers/risk.py           # REST, SSE & dashboard endpoints
│       └── templates/dashboard.html  # Live Risk Desk frontend
├── artifacts/                        # Trained .joblib model artifacts
├── data/                             # Raw & processed Parquet market datasets
├── docs/                             # Benchmark results & design records
├── tests/                            # Unit, leakage & API verification suite
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Disclaimer & Data Attribution

- **Research & Educational Use Only:** ChronoRisk is an engineering and quantitative research portfolio project. Nothing in this repository constitutes financial, investment, or trading advice. Historical backtests and statistical VaR calibrations do not guarantee future market performance.
- **Market Data Attribution:** Public OHLCV market feeds are retrieved via [`ccxt`](https://github.com/ccxt/ccxt), [`yfinance`](https://github.com/ranaroussi/yfinance), and [`vnstock`](https://github.com/thinh-vu/vnstock) subject to each upstream provider's rate limits and terms of service.
