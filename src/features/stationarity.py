"""Stationarity transformations, range-based volatility estimators, and ADF verification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


@dataclass(frozen=True)
class StationarityResult:
    """Summary of an Augmented Dickey-Fuller stationarity test."""

    adf_statistic: float
    p_value: float
    used_lag: int
    n_obs: int
    critical_values: dict[str, float]
    is_stationary: bool


def compute_log_returns(close: pd.Series) -> pd.Series:
    """Compute causal single-period log-returns ``ln(P_t / P_{t-1})``.

    Input shape: ``(T,)`` price series.
    Output shape: ``(T,)`` float64 series with ``NaN`` at index 0.
    """
    prices = close.astype("float64").where(close > 0.0)
    return np.log(prices / prices.shift(1))


def compute_parkinson_volatility(
    high: pd.Series,
    low: pd.Series,
    window: int = 21,
) -> pd.Series:
    """Compute causal Parkinson range-based volatility over a rolling window.

    Input shape: ``(T,)`` high and low price series.
    Output shape: ``(T,)`` float64 rolling volatility series (``NaN`` for first ``window - 1`` bars).
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    ratio = (high.astype("float64") / low.astype("float64")).where(low > 0.0)
    log_hl_sq = np.log(ratio) ** 2
    factor = 1.0 / (4.0 * np.log(2.0))
    rolling_var = factor * log_hl_sq.rolling(window=window, min_periods=window).mean()
    return np.sqrt(rolling_var.clip(lower=0.0))


def compute_garman_klass_volatility(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 21,
) -> pd.Series:
    """Compute causal Garman-Klass OHLC volatility over a rolling window.

    Input shape: ``(T,)`` open, high, low, and close price series.
    Output shape: ``(T,)`` float64 rolling volatility series (``NaN`` for first ``window - 1`` bars).
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    log_hl = np.log((high.astype("float64") / low.astype("float64")).where(low > 0.0))
    log_co = np.log((close.astype("float64") / open_.astype("float64")).where(open_ > 0.0))
    gk_daily_var = 0.5 * (log_hl**2) - (2.0 * np.log(2.0) - 1.0) * (log_co**2)
    rolling_var = gk_daily_var.rolling(window=window, min_periods=window).mean()
    return np.sqrt(rolling_var.clip(lower=0.0))


def run_adf_test(
    series: pd.Series,
    significance: float = 0.05,
) -> StationarityResult:
    """Run an Augmented Dickey-Fuller unit-root test on a 1D series.

    Input shape: ``(T,)`` numeric series (``NaN``/``inf`` dropped prior to testing).
    Output shape: ``StationarityResult`` dataclass.
    """
    clean = series.replace([np.inf, -np.inf], np.nan).dropna().astype("float64")
    if len(clean) < 20:
        raise ValueError(f"ADF test requires at least 20 observations, got {len(clean)}.")

    adf_stat, p_value, used_lag, n_obs, crit_vals, _ = adfuller(
        clean.to_numpy(dtype=float),
        autolag="AIC",
        result_object=False,
    )
    return StationarityResult(
        adf_statistic=float(adf_stat),
        p_value=float(p_value),
        used_lag=int(used_lag),
        n_obs=int(n_obs),
        critical_values={str(k): float(v) for k, v in crit_vals.items()},
        is_stationary=bool(p_value < significance),
    )
