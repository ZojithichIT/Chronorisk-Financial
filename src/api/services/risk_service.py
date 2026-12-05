"""Inference service for volatility forecasting, VaR/CVaR, and intraday breach detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.stats import norm

from src.api.schemas.risk import (
    AllModelsForecastResponse,
    ForecastResponse,
    ModelComparisonItem,
    PredictionSeriesResponse,
    RiskReportResponse,
    SeriesPoint,
)
from src.config import get_settings
from src.evaluation.backtest import compute_vol_target_weights
from src.evaluation.risk_metrics import compute_parametric_var
from src.features.engineering import build_features
from src.ingestion.storage import load_from_parquet, symbol_to_filename
from src.utils.logging import get_logger

logger = get_logger(__name__)

_MIN_HISTORY_BARS = 80
_MODEL_ORDER = ("rolling", "ewma", "garch", "lightgbm", "lstm")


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

    def _predict_latest(self, symbol: str, timeframe: str, model_name: str) -> tuple[dict[str, Any], float, float, float, object]:
        resolved_symbol = _normalize_api_symbol(symbol)
        bundle = self._get_bundle(resolved_symbol, timeframe, model_name)
        valid_df = self._load_valid_features(resolved_symbol, timeframe, bundle)

        latest_row = valid_df.iloc[-1]
        as_of_ts = latest_row["timestamp"].to_pydatetime()
        last_close = float(latest_row["close"])
        model = bundle["model"]
        feature_cols: list[str] = bundle["feature_cols"]

        if model_name in {"rolling", "ewma", "garch"}:
            returns_hist = valid_df["log_return"].to_numpy(dtype=np.float64)
            target_idx = np.array([len(returns_hist) - 1], dtype=np.int64)
            pred = model.predict(returns_hist, target_idx)
        else:
            scaler = bundle["scaler"]
            X_latest = valid_df[feature_cols].to_numpy(dtype=np.float64)
            X_scaled = scaler.transform(X_latest)
            if model_name == "lstm":
                pred_all = model.predict(X_scaled[-model.seq_len :])
                return bundle, float(pred_all.mu[-1]), float(pred_all.sigma[-1]), last_close, as_of_ts
            pred = model.predict(X_scaled[-1:])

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

        for m_name in _MODEL_ORDER:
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
        bundle = self._get_bundle(resolved_symbol, timeframe, model_name)
        valid_df = self._load_valid_features(resolved_symbol, timeframe, bundle)
        model = bundle["model"]
        feature_cols: list[str] = bundle["feature_cols"]

        if model_name in {"rolling", "ewma", "garch"}:
            returns_hist = valid_df["log_return"].to_numpy(dtype=np.float64)
            target_idx = np.arange(len(returns_hist), dtype=np.int64)
            pred = model.predict(returns_hist, target_idx)
        else:
            X_scaled = bundle["scaler"].transform(valid_df[feature_cols].to_numpy(dtype=np.float64))
            pred = model.predict(X_scaled)

        # Align bar t prediction (for t+1) with bar t+1 realized return
        n_bars = len(valid_df)
        if n_bars < 3:
            raise InsufficientHistoryError(f"Insufficient bars for series alignment on {resolved_symbol}.")

        start_pos = max(0, (n_bars - 1) - limit)
        points: list[SeriesPoint] = []
        var95_all = compute_parametric_var(pred.mu, pred.sigma, alpha=0.95)

        for idx in range(start_pos, n_bars - 1):
            next_ret = float(valid_df["log_return"].iloc[idx + 1])
            close_t = float(valid_df["close"].iloc[idx])
            mu_t = float(pred.mu[idx])
            sig_t = float(pred.sigma[idx])
            var95_t = float(var95_all[idx])

            points.append(
                SeriesPoint(
                    timestamp=valid_df["timestamp"].iloc[idx + 1].to_pydatetime(),
                    open=round(float(valid_df["open"].iloc[idx + 1]), 2),
                    high=round(float(valid_df["high"].iloc[idx + 1]), 2),
                    low=round(float(valid_df["low"].iloc[idx + 1]), 2),
                    close=round(float(valid_df["close"].iloc[idx + 1]), 2),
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
