"""Inference service for volatility forecasting, VaR/CVaR, and intraday breach detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.stats import norm

from src.api.schemas.risk import (
    AllModelsForecastResponse,
    BacktestPoint,
    BacktestReportResponse,
    CrashWindowItem,
    ForecastResponse,
    ModelComparisonItem,
    ModelValidationItem,
    PredictionSeriesResponse,
    RiskReportResponse,
    SeriesPoint,
    ValidationReportResponse,
)
from src.config import get_settings
from src.evaluation.backtest import (
    BacktestConfig,
    compute_vol_target_weights,
    detect_top_crash_windows,
    run_volatility_target_backtest,
)
from src.evaluation.risk_metrics import (
    acerbi_szekely_es_test,
    christoffersen_independence_test,
    compute_parametric_var,
    compute_student_t_var,
    estimate_student_t_df,
    kupiec_pof_test,
    mae,
    qlike,
    rmse,
)
from src.features.engineering import build_features
from src.features.stationarity import run_adf_test
from src.ingestion.storage import load_from_parquet, symbol_to_filename
from src.models.ensemble import EnsembleOutput, combine_causal_volatility_ensemble
from src.utils.logging import get_logger

logger = get_logger(__name__)

_MIN_HISTORY_BARS = 80
_MODEL_ORDER = ("ensemble", "garch", "lightgbm", "lstm", "ewma", "rolling")
_ENSEMBLE_MEMBERS = ("garch", "lightgbm", "lstm")


class SymbolNotFoundError(Exception):
    """Raised when no market data or trained artifact exists for the requested symbol."""


class InsufficientHistoryError(Exception):
    """Raised when historical OHLCV bars are too short to compute causal features."""


def _normalize_api_symbol(raw_symbol: str) -> str:
    cleaned = raw_symbol.strip()
    if "-" in cleaned and "/" not in cleaned:
        parts = cleaned.split("-")
        if len(parts) == 2 and all(len(p) >= 2 for p in parts):
            return f"{parts[0]}/{parts[1]}"
    return cleaned


class RiskService:
    """Loads model artifacts once at startup and serves risk forecasts."""

    def __init__(
        self,
        artifacts_dir: Path | None = None,
        raw_dir: Path | None = None,
    ) -> None:
        settings = get_settings()
        self.artifacts_dir = artifacts_dir or settings.artifacts_dir
        self.raw_dir = raw_dir or settings.raw_data_dir
        self.artifacts: dict[str, dict[str, Any]] = {}

    def load_artifacts(self) -> list[str]:
        """Load all ``*.joblib`` model bundles from ``artifacts_dir`` into memory."""
        self.artifacts.clear()
        if not self.artifacts_dir.exists():
            logger.warning("Artifacts directory does not exist: %s", self.artifacts_dir)
            return []

        for path in sorted(self.artifacts_dir.glob("*.joblib")):
            bundle = joblib.load(path)
            self.artifacts[path.stem] = bundle

        logger.info("Loaded %d model artifact(s) from %s.", len(self.artifacts), self.artifacts_dir)
        return sorted(self.artifacts.keys())

    def _get_bundle(self, symbol: str, timeframe: str, model: str) -> dict[str, Any]:
        stem = symbol_to_filename(symbol, timeframe).replace(".parquet", "")
        key = f"{stem}_{model}"
        if key not in self.artifacts:
            raise SymbolNotFoundError(
                f"No trained artifact found for symbol={symbol!r}, timeframe={timeframe!r}, model={model!r}."
            )
        return self.artifacts[key]

    def _load_valid_features(self, symbol: str, timeframe: str, bundle: dict[str, Any]) -> Any:
        df_raw = load_from_parquet(symbol, timeframe, raw_dir=self.raw_dir)
        if df_raw.empty:
            raise SymbolNotFoundError(f"No market data found for {symbol} ({timeframe}).")
        if len(df_raw) < _MIN_HISTORY_BARS:
            raise InsufficientHistoryError(
                f"Insufficient historical bars for {symbol}: need >= {_MIN_HISTORY_BARS}, got {len(df_raw)}."
            )

        feat_df = build_features(df_raw)
        feature_cols: list[str] = bundle["feature_cols"]
        valid_df = feat_df.dropna(subset=feature_cols).reset_index(drop=True)
        if valid_df.empty:
            raise InsufficientHistoryError(
                f"No valid non-NaN feature rows available for {symbol} ({timeframe})."
            )
        return valid_df

    def _build_scaled_features(
        self,
        valid_df: pd.DataFrame,
        bundle: dict[str, Any],
        tail_rows: int | None = None,
    ) -> np.ndarray:
        """Build feature matrix (plus causal RAG features when present) and apply fold scaler."""
        df_slice = valid_df.iloc[-tail_rows:] if tail_rows is not None else valid_df
        feature_cols: list[str] = bundle["feature_cols"]
        X_base = df_slice[feature_cols].to_numpy(dtype=np.float64)
        retriever = bundle.get("rag_retriever")
        state_cols: list[str] = bundle.get("rag_state_cols") or []
        if retriever is not None and state_cols:
            X_state = df_slice[state_cols].to_numpy(dtype=np.float64)
            rag_feats = retriever.transform(X_state)
            X_full = np.hstack([X_base, rag_feats])
        else:
            X_full = X_base
        return bundle["scaler"].transform(X_full)

    def _predict_base_series(
        self,
        valid_df: Any,
        bundle: dict[str, Any],
        model_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute full in-sample causal 1-step-ahead ``(mu, sigma)`` arrays for a base model."""
        model = bundle["model"]
        if model_name in {"rolling", "ewma", "garch"}:
            returns_hist = valid_df["log_return"].to_numpy(dtype=np.float64)
            target_idx = np.arange(len(returns_hist), dtype=np.int64)
            pred = model.predict(returns_hist, target_idx)
        else:
            X_scaled = self._build_scaled_features(valid_df, bundle)
            pred = model.predict(X_scaled)
        return np.asarray(pred.mu, dtype=np.float64), np.asarray(pred.sigma, dtype=np.float64)

    def _available_ensemble_bundles(self, symbol: str, timeframe: str) -> list[tuple[str, dict[str, Any]]]:
        """Return loaded member ``(name, bundle)`` pairs for ``symbol`` and ``timeframe``."""
        found: list[tuple[str, dict[str, Any]]] = []
        for member in _ENSEMBLE_MEMBERS:
            try:
                found.append((member, self._get_bundle(symbol, timeframe, member)))
            except SymbolNotFoundError:
                continue
        return found

    def _predict_ensemble_series(
        self,
        symbol: str,
        timeframe: str,
        valid_df: Any | None = None,
    ) -> tuple[dict[str, Any], Any, EnsembleOutput]:
        """Combine available member models via causal inverse-QLIKE weights and adaptive scaling."""
        members = self._available_ensemble_bundles(symbol, timeframe)
        if not members:
            raise SymbolNotFoundError(f"No ensemble member artifacts found for {symbol} ({timeframe}).")

        primary_bundle = members[0][1]
        df_features = valid_df if valid_df is not None else self._load_valid_features(symbol, timeframe, primary_bundle)
        returns_hist = df_features["log_return"].to_numpy(dtype=np.float64)

        model_mu: dict[str, np.ndarray] = {}
        model_sigma: dict[str, np.ndarray] = {}
        for m_name, m_bundle in members:
            mu_arr, sig_arr = self._predict_base_series(df_features, m_bundle, m_name)
            model_mu[m_name] = mu_arr
            model_sigma[m_name] = sig_arr

        ens_out = combine_causal_volatility_ensemble(
            realized_log_returns=returns_hist,
            model_mu=model_mu,
            model_sigma=model_sigma,
        )
        return primary_bundle, df_features, ens_out

    def _predict_latest(self, symbol: str, timeframe: str, model_name: str) -> tuple[dict[str, Any], float, float, float, object]:
        resolved_symbol = _normalize_api_symbol(symbol)
        if model_name == "ensemble":
            bundle, valid_df, ens_out = self._predict_ensemble_series(resolved_symbol, timeframe)
            latest_row = valid_df.iloc[-1]
            return (
                bundle,
                float(ens_out.mu[-1]),
                float(ens_out.sigma[-1]),
                float(latest_row["close"]),
                latest_row["timestamp"].to_pydatetime(),
            )

        bundle = self._get_bundle(resolved_symbol, timeframe, model_name)
        valid_df = self._load_valid_features(resolved_symbol, timeframe, bundle)

        latest_row = valid_df.iloc[-1]
        as_of_ts = latest_row["timestamp"].to_pydatetime()
        last_close = float(latest_row["close"])
        model = bundle["model"]

        if model_name in {"rolling", "ewma", "garch"}:
            returns_hist = valid_df["log_return"].to_numpy(dtype=np.float64)
            target_idx = np.array([len(returns_hist) - 1], dtype=np.int64)
            pred = model.predict(returns_hist, target_idx)
        else:
            if model_name == "lstm":
                X_scaled = self._build_scaled_features(valid_df, bundle, tail_rows=model.seq_len)
                pred_all = model.predict(X_scaled)
                return bundle, float(pred_all.mu[-1]), float(pred_all.sigma[-1]), last_close, as_of_ts
            X_scaled = self._build_scaled_features(valid_df, bundle, tail_rows=1)
            pred = model.predict(X_scaled)

        return bundle, float(pred.mu[0]), float(pred.sigma[0]), last_close, as_of_ts

    def get_forecast(
        self,
        symbol: str,
        timeframe: str = "1d",
        model: str = "lightgbm",
    ) -> ForecastResponse:
        """Compute next-bar volatility and return forecast."""
        bundle, mu_val, sigma_val, last_close, as_of_ts = self._predict_latest(symbol, timeframe, model)
        ann_factor = float(bundle.get("annualization_factor", 365.0))
        return ForecastResponse(
            symbol=_normalize_api_symbol(symbol),
            timeframe=timeframe,
            model=model,
            as_of_timestamp=as_of_ts,
            last_close=last_close,
            mu_pred=mu_val,
            sigma_pred=sigma_val,
            annualized_volatility=float(sigma_val * np.sqrt(ann_factor)),
            expected_low_95=float(last_close * np.exp(mu_val - 1.96 * sigma_val)),
            expected_high_95=float(last_close * np.exp(mu_val + 1.96 * sigma_val)),
        )

    def get_risk_report(
        self,
        symbol: str,
        timeframe: str = "1d",
        model: str = "lightgbm",
        current_price: float | None = None,
        target_annual_vol: float = 0.15,
        max_leverage: float = 1.5,
    ) -> RiskReportResponse:
        """Compute VaR, CVaR, volatility-target weight, and optional intraday breach."""
        bundle, mu_val, sigma_val, last_close, as_of_ts = self._predict_latest(symbol, timeframe, model)
        ann_factor = float(bundle.get("annualization_factor", 365.0))

        mu_arr = np.array([mu_val], dtype=np.float64)
        sig_arr = np.array([sigma_val], dtype=np.float64)
        var95 = float(compute_parametric_var(mu_arr, sig_arr, alpha=0.95)[0])
        var99 = float(compute_parametric_var(mu_arr, sig_arr, alpha=0.99)[0])
        try:
            df_raw = load_from_parquet(_normalize_api_symbol(symbol), timeframe, raw_dir=self.raw_dir)
            if len(df_raw) >= 40:
                recent_rets = np.log(df_raw["close"].astype(float) / df_raw["close"].astype(float).shift(1)).dropna().to_numpy()[-240:]
                est_df = estimate_student_t_df(recent_rets)
                if est_df < 15.0:
                    t_var99 = float(compute_student_t_var(mu_arr, sig_arr, df=est_df, alpha=0.99)[0])
                    var99 = max(var99, t_var99)
        except Exception:
            pass

        cvar95 = float(-mu_val + sigma_val * (norm.pdf(norm.ppf(0.05)) / 0.05))
        cvar99 = float(-mu_val + sigma_val * (norm.pdf(norm.ppf(0.01)) / 0.01))
        weight = float(
            compute_vol_target_weights(
                sig_arr,
                target_annual_vol=target_annual_vol,
                max_leverage=max_leverage,
                annualization_factor=ann_factor,
            )[0]
        )

        intraday_ret: float | None = None
        breach95: bool | None = None
        breach99: bool | None = None
        if current_price is not None:
            if current_price <= 0.0:
                raise InsufficientHistoryError("current_price must be positive.")
            intraday_ret = float(np.log(current_price / last_close))
            breach95 = bool(intraday_ret < -var95)
            breach99 = bool(intraday_ret < -var99)

        return RiskReportResponse(
            symbol=_normalize_api_symbol(symbol),
            timeframe=timeframe,
            model=model,
            as_of_timestamp=as_of_ts,
            last_close=last_close,
            sigma_pred=sigma_val,
            annualized_volatility=float(sigma_val * np.sqrt(ann_factor)),
            expected_low_95=float(last_close * np.exp(mu_val - 1.96 * sigma_val)),
            expected_high_95=float(last_close * np.exp(mu_val + 1.96 * sigma_val)),
            var_95=var95,
            var_99=var99,
            cvar_95=cvar95,
            cvar_99=cvar99,
            target_weight=weight,
            intraday_return=intraday_ret,
            intraday_var_95_breach=breach95,
            intraday_var_99_breach=breach99,
        )

    def get_all_models_risk(
        self,
        symbol: str,
        timeframe: str = "1d",
        capital_usd: float = 10_000.0,
        target_annual_vol: float = 0.15,
        max_leverage: float = 1.5,
    ) -> AllModelsForecastResponse:
        """Return concrete side-by-side forecasts across all loaded models for ``symbol``."""
        resolved_symbol = _normalize_api_symbol(symbol)
        items: list[ModelComparisonItem] = []

        has_ensemble = len(self._available_ensemble_bundles(resolved_symbol, timeframe)) >= 2
        for m_name in _MODEL_ORDER:
            if m_name == "ensemble" and not has_ensemble:
                continue
            try:
                rk = self.get_risk_report(
                    symbol=resolved_symbol,
                    timeframe=timeframe,
                    model=m_name,
                    target_annual_vol=target_annual_vol,
                    max_leverage=max_leverage,
                )
            except SymbolNotFoundError:
                continue

            items.append(
                ModelComparisonItem(
                    model=m_name,
                    as_of_timestamp=rk.as_of_timestamp,
                    last_close=round(rk.last_close, 2),
                    pred_vol_daily_pct=round(rk.sigma_pred * 100.0, 2),
                    pred_vol_annual_pct=round(rk.annualized_volatility * 100.0, 2),
                    expected_low_95=round(rk.expected_low_95, 2),
                    expected_high_95=round(rk.expected_high_95, 2),
                    var_95_pct=round(rk.var_95 * 100.0, 2),
                    var_95_usd=round(capital_usd * rk.var_95, 2),
                    var_99_pct=round(rk.var_99 * 100.0, 2),
                    var_99_usd=round(capital_usd * rk.var_99, 2),
                    target_weight_pct=round(rk.target_weight * 100.0, 1),
                    recommended_position_usd=round(capital_usd * rk.target_weight, 2),
                )
            )

        if not items:
            raise SymbolNotFoundError(f"No trained artifacts found for {resolved_symbol} ({timeframe}).")

        return AllModelsForecastResponse(
            symbol=resolved_symbol,
            timeframe=timeframe,
            capital_usd=capital_usd,
            models=items,
        )

    def get_recent_series(
        self,
        symbol: str,
        timeframe: str = "1d",
        model_name: str = "garch",
        limit: int = 120,
    ) -> PredictionSeriesResponse:
        """Return recent causal 1-step-ahead forecasts aligned against realized next-bar returns."""
        resolved_symbol = _normalize_api_symbol(symbol)
        if model_name == "ensemble":
            bundle, valid_df, ens_out = self._predict_ensemble_series(resolved_symbol, timeframe)
            pred_mu, pred_sig = ens_out.mu, ens_out.sigma
        else:
            bundle = self._get_bundle(resolved_symbol, timeframe, model_name)
            valid_df = self._load_valid_features(resolved_symbol, timeframe, bundle)
            pred_mu, pred_sig = self._predict_base_series(valid_df, bundle, model_name)

        # Align bar t prediction (for t+1) with bar t+1 realized return
        n_bars = len(valid_df)
        if n_bars < 3:
            raise InsufficientHistoryError(f"Insufficient bars for series alignment on {resolved_symbol}.")

        start_pos = max(0, (n_bars - 1) - limit)
        points: list[SeriesPoint] = []
        var95_all = compute_parametric_var(pred_mu, pred_sig, alpha=0.95)
        ema_20_series = valid_df["close"].ewm(span=20, adjust=False).mean()

        for idx in range(start_pos, n_bars - 1):
            next_ret = float(valid_df["log_return"].iloc[idx + 1])
            close_t = float(valid_df["close"].iloc[idx])
            mu_t = float(pred_mu[idx])
            sig_t = float(pred_sig[idx])
            var95_t = float(var95_all[idx])

            points.append(
                SeriesPoint(
                    timestamp=valid_df["timestamp"].iloc[idx + 1].to_pydatetime(),
                    open=round(float(valid_df["open"].iloc[idx + 1]), 2),
                    high=round(float(valid_df["high"].iloc[idx + 1]), 2),
                    low=round(float(valid_df["low"].iloc[idx + 1]), 2),
                    close=round(float(valid_df["close"].iloc[idx + 1]), 2),
                    ema_20=round(float(ema_20_series.iloc[idx + 1]), 2),
                    rsi_14=round(float(valid_df["rsi_14"].iloc[idx + 1]), 2),
                    realized_return_pct=round(next_ret * 100.0, 3),
                    realized_vol_pct=round(abs(next_ret) * 100.0, 3),
                    pred_vol_pct=round(sig_t * 100.0, 3),
                    var_95_pct=round(var95_t * 100.0, 3),
                    expected_low_95=round(close_t * float(np.exp(mu_t - 1.96 * sig_t)), 2),
                    expected_high_95=round(close_t * float(np.exp(mu_t + 1.96 * sig_t)), 2),
                    var_95_breach=bool(next_ret < -var95_t),
                )
            )

        return PredictionSeriesResponse(
            symbol=resolved_symbol,
            timeframe=timeframe,
            model=model_name,
            points=points,
        )

    def get_validation_report(
        self,
        symbol: str,
        timeframe: str = "1d",
        limit: int = 240,
    ) -> ValidationReportResponse:
        """Evaluate stationarity, EMA20/RSI(14) state, and statistical reliability across models."""
        resolved_symbol = _normalize_api_symbol(symbol)
        settings = get_settings()

        first_bundle: dict[str, Any] | None = None
        for m_name in _MODEL_ORDER:
            try:
                first_bundle = self._get_bundle(resolved_symbol, timeframe, m_name)
                break
            except SymbolNotFoundError:
                continue

        if first_bundle is None:
            raise SymbolNotFoundError(f"No trained artifacts found for {resolved_symbol} ({timeframe}).")

        valid_df = self._load_valid_features(resolved_symbol, timeframe, first_bundle)
        n_bars = len(valid_df)
        if n_bars < 30:
            raise InsufficientHistoryError(f"Need >= 30 valid bars for validation on {resolved_symbol}.")

        adf_res = run_adf_test(valid_df["log_return"])
        ema_20_latest = float(valid_df["close"].ewm(span=20, adjust=False).mean().iloc[-1])
        rsi_14_latest = float(valid_df["rsi_14"].iloc[-1])
        rsi_regime = "Overbought" if rsi_14_latest >= 70.0 else ("Oversold" if rsi_14_latest <= 30.0 else "Neutral")

        start_pos = max(0, (n_bars - 1) - limit)
        eval_slice = slice(start_pos, n_bars - 1)
        realized_ret = valid_df["log_return"].to_numpy(dtype=np.float64)[1:][start_pos:]
        realized_vol = np.maximum(np.abs(realized_ret), 1e-6)
        close_t = valid_df["close"].to_numpy(dtype=np.float64)[:-1][start_pos:]
        close_next = valid_df["close"].to_numpy(dtype=np.float64)[1:][start_pos:]

        asset_class = str(first_bundle.get("asset_class", "crypto"))
        ann_factor = float(first_bundle.get("annualization_factor", 365.0))
        fee_rate = settings.trading_fees.get(asset_class, 0.001)

        has_ensemble = len(self._available_ensemble_bundles(resolved_symbol, timeframe)) >= 2
        items: list[ModelValidationItem] = []
        for m_name in _MODEL_ORDER:
            if m_name == "ensemble":
                if not has_ensemble:
                    continue
                _, _, ens_out = self._predict_ensemble_series(resolved_symbol, timeframe, valid_df=valid_df)
                full_mu, full_sig = ens_out.mu, ens_out.sigma
            else:
                try:
                    bundle = self._get_bundle(resolved_symbol, timeframe, m_name)
                except SymbolNotFoundError:
                    continue
                full_mu, full_sig = self._predict_base_series(valid_df, bundle, m_name)

            mu_p = full_mu[eval_slice]
            sig_p = full_sig[eval_slice]
            var95 = compute_parametric_var(mu_p, sig_p, alpha=0.95)
            es95 = np.maximum(-mu_p + sig_p * float(norm.pdf(norm.ppf(0.05)) / 0.05), 1e-8)
            kupiec = kupiec_pof_test(realized_ret, var95, alpha=0.95)
            christoffersen = christoffersen_independence_test(realized_ret, var95)
            es_res = acerbi_szekely_es_test(realized_ret, var95, es95, alpha=0.95)
            est_df = estimate_student_t_df(realized_ret)
            t_var95 = compute_student_t_var(mu_p, sig_p, df=est_df, alpha=0.95)

            low_95 = close_t * np.exp(mu_p - 1.96 * sig_p)
            high_95 = close_t * np.exp(mu_p + 1.96 * sig_p)
            hit_rate = float(np.mean((close_next >= low_95) & (close_next <= high_95)) * 100.0)

            bt = run_volatility_target_backtest(
                realized_log_returns=realized_ret,
                predicted_sigma=sig_p,
                config=BacktestConfig(
                    target_annual_vol=0.15,
                    max_leverage=1.5,
                    fee_rate=fee_rate,
                    annualization_factor=ann_factor,
                ),
            )

            items.append(
                ModelValidationItem(
                    model=m_name,
                    n_obs=kupiec.n_obs,
                    rmse_vol=round(rmse(realized_vol, sig_p), 5),
                    mae_vol=round(mae(realized_vol, sig_p), 5),
                    qlike_vol=round(qlike(realized_vol, sig_p), 4),
                    band_95_hit_rate_pct=round(hit_rate, 1),
                    var_95_breach_pct=round(kupiec.empirical_rate * 100.0, 2),
                    var_95_breaches=kupiec.n_breaches,
                    kupiec_lr=round(kupiec.lr_pof, 3),
                    kupiec_p_value=round(kupiec.p_value, 4),
                    kupiec_passed=kupiec.passed,
                    christoffersen_p_value=round(christoffersen.p_value, 4),
                    student_t_var_95_pct=round(float(t_var95[-1]) * 100.0, 2),
                    es_z2_stat=es_res.z2_statistic,
                    es_ratio=es_res.realized_to_pred_es_ratio,
                    es_passed=es_res.passed,
                    reliability_grade="PASS" if (kupiec.passed and christoffersen.passed) else "WARN",
                    strategy_mdd_pct=round(bt.strategy_mdd * 100.0, 2),
                    benchmark_mdd_pct=round(bt.benchmark_mdd * 100.0, 2),
                )
            )

        return ValidationReportResponse(
            symbol=resolved_symbol,
            timeframe=timeframe,
            adf_p_value=float(adf_res.p_value),
            is_stationary=adf_res.is_stationary,
            latest_ema_20=round(ema_20_latest, 2),
            latest_rsi_14=round(rsi_14_latest, 2),
            rsi_regime=rsi_regime,
            models=items,
        )

    def get_backtest_report(
        self,
        symbol: str,
        timeframe: str = "1d",
        model: str = "ensemble",
        limit: int = 240,
        target_annual_vol: float = 0.15,
        max_leverage: float = 1.5,
        fee_bps: float | None = None,
        rebalance_threshold: float = 0.10,
    ) -> BacktestReportResponse:
        """Simulate volatility-targeted position sizing vs. Buy & Hold with transaction costs."""
        resolved_symbol = _normalize_api_symbol(symbol)
        settings = get_settings()

        ensemble_weights: dict[str, float] | None = None
        aci_multiplier: float | None = None
        if model == "ensemble":
            bundle, valid_df, ens_out = self._predict_ensemble_series(resolved_symbol, timeframe)
            full_sig = ens_out.sigma
            ensemble_weights = ens_out.latest_weights
            aci_multiplier = round(float(ens_out.adaptive_multipliers[-1]), 3)
        else:
            bundle = self._get_bundle(resolved_symbol, timeframe, model)
            valid_df = self._load_valid_features(resolved_symbol, timeframe, bundle)
            _, full_sig = self._predict_base_series(valid_df, bundle, model)

        n_bars = len(valid_df)
        if n_bars < 30:
            raise InsufficientHistoryError(f"Need >= 30 valid bars for backtest on {resolved_symbol}.")

        start_pos = max(0, (n_bars - 1) - limit)
        eval_slice = slice(start_pos, n_bars - 1)
        realized_ret = valid_df["log_return"].to_numpy(dtype=np.float64)[1:][start_pos:]
        sig_p = full_sig[eval_slice]
        timestamps = valid_df["timestamp"].iloc[start_pos + 1 :].tolist()

        asset_class = str(bundle.get("asset_class", "crypto"))
        ann_factor = float(bundle.get("annualization_factor", 365.0))
        resolved_fee_rate = (fee_bps / 10_000.0) if fee_bps is not None else settings.trading_fees.get(asset_class, 0.001)

        bt = run_volatility_target_backtest(
            realized_log_returns=realized_ret,
            predicted_sigma=sig_p,
            config=BacktestConfig(
                target_annual_vol=target_annual_vol,
                max_leverage=max_leverage,
                fee_rate=resolved_fee_rate,
                annualization_factor=ann_factor,
                rebalance_threshold=rebalance_threshold,
            ),
        )

        strat_dd = (bt.strategy_equity / np.maximum.accumulate(bt.strategy_equity) - 1.0) * 100.0
        bench_dd = (bt.benchmark_equity / np.maximum.accumulate(bt.benchmark_equity) - 1.0) * 100.0

        points = [
            BacktestPoint(
                timestamp=ts.to_pydatetime(),
                strategy_equity=round(float(bt.strategy_equity[idx]), 4),
                benchmark_equity=round(float(bt.benchmark_equity[idx]), 4),
                position_weight_pct=round(float(bt.weights[idx]) * 100.0, 2),
                strategy_drawdown_pct=round(float(strat_dd[idx]), 2),
                benchmark_drawdown_pct=round(float(bench_dd[idx]), 2),
            )
            for idx, ts in enumerate(timestamps)
        ]

        strat_mdd_pct = float(bt.strategy_mdd * 100.0)
        bench_mdd_pct = float(bt.benchmark_mdd * 100.0)
        crash_eps = detect_top_crash_windows(
            benchmark_equity=bt.benchmark_equity,
            strategy_equity=bt.strategy_equity,
            timestamps=[ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts for ts in timestamps],
            top_k=3,
        )
        crash_windows = [
            CrashWindowItem(
                label=cw.label,
                start_idx=cw.start_idx,
                trough_idx=cw.trough_idx,
                end_idx=cw.end_idx,
                start_time=points[cw.start_idx].timestamp,
                end_time=points[cw.end_idx].timestamp,
                benchmark_mdd_pct=cw.benchmark_mdd_pct,
                strategy_mdd_pct=cw.strategy_mdd_pct,
                mdd_saved_pct=cw.mdd_saved_pct,
            )
            for cw in crash_eps
        ]

        return BacktestReportResponse(
            symbol=resolved_symbol,
            timeframe=timeframe,
            model=model,
            n_obs=len(points),
            target_annual_vol_pct=round(target_annual_vol * 100.0, 2),
            max_leverage=round(max_leverage, 2),
            fee_bps=round(resolved_fee_rate * 10_000.0, 2),
            strategy_sharpe=round(bt.strategy_sharpe, 3),
            benchmark_sharpe=round(bt.benchmark_sharpe, 3),
            strategy_sortino=round(bt.strategy_sortino, 3),
            strategy_mdd_pct=round(strat_mdd_pct, 2),
            benchmark_mdd_pct=round(bench_mdd_pct, 2),
            mdd_reduction_pct=round(abs(bench_mdd_pct) - abs(strat_mdd_pct), 2),
            strategy_total_return_pct=round((float(bt.strategy_equity[-1]) - 1.0) * 100.0, 2),
            benchmark_total_return_pct=round((float(bt.benchmark_equity[-1]) - 1.0) * 100.0, 2),
            annualized_turnover_pct=round(bt.annualized_turnover * 100.0, 1),
            rebalance_threshold_pct=round(rebalance_threshold * 100.0, 1),
            aci_multiplier=aci_multiplier,
            ensemble_weights=ensemble_weights,
            crash_windows=crash_windows,
            points=points,
        )
