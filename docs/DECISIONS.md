# Architecture & Quantitative Decisions — ChronoRisk

1. **Prediction Target:** Forecast realized volatility and log-returns rather than raw closing prices to prevent lag-1 naive convergence.
2. **Validation Strategy:** Purged Walk-Forward Validation (`TimeSeriesSplit` with `gap >= forecast_horizon`) to eliminate overlapping rolling-window leakage.
3. **Storage Format:** Local development uses `.parquet` (UTC timestamps); production/API layer uses PostgreSQL with `(symbol, timestamp)` unique constraints.
4. **Evaluation Standard:** Models must beat a Naive Baseline on both statistical metrics and risk-adjusted financial metrics (VaR breach rate, Sharpe Ratio, Max Drawdown).
5. **Timeframe-Aware Annualization:** Volatility and Sharpe ratios scale dynamically by asset class and timeframe (`1d`, `4h`, `1h`, `15m`, `5m`, `1m`), accounting for 24/7 crypto markets (`365` days) vs. equity trading sessions (`252` days).
6. **Incremental Closed-Bar Ingestion:** Historical ingestion resumes incrementally from the latest stored `(symbol, timestamp)` and drops unclosed in-flight bars by default to prevent partial-bar volatility distortion during training/backtesting.
7. **Causal Inverse-QLIKE + ACI Ensemble:** Base models (`GARCH`, `LightGBM`, `LSTM`) are combined strictly causally using exponentially-decayed rolling QLIKE weights and shock-aware Adaptive Conformal Inference (Gibbs & Candès 2021) instead of heuristic post-hoc multipliers.
8. **10% Rebalance Deadband:** Volatility-targeted portfolio weights only rebalance when `|target - held| >= 0.10`, cutting transaction costs and turnover without sacrificing drawdown protection.
9. **Backward-Compatible RAG Extensions:** Saved `.joblib` `CausalPatternRetriever` feature schemas are preserved; live pattern enhancements (`vol_accel`, recency weighting) and EN/VN bigram + negation News RAG run at query time without invalidating trained artifacts.
10. **Basel III Tail Calibration & Regime Haircuts:** Expected Shortfall is validated via the Acerbi-Szekely $Z_2$ test alongside Kupiec/Christoffersen, while causal market regimes (`STRESS` 0.75x, `CRISIS` 0.50x) constrain Pre-Trade Max Safe Leverage without distorting statistical VaR calibration.
