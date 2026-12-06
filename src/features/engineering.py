"""Causal, leakage-free technical and volatility feature engineering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.stationarity import (
    compute_garman_klass_volatility,
    compute_log_returns,
    compute_parkinson_volatility,
)
from src.ingestion.base import OHLCV_COLUMNS

_EPS = 1e-8


@dataclass(frozen=True)
class FeatureConfig:
    """Hyperparameters controlling causal feature generation."""

    return_lags: tuple[int, ...] = (1, 2, 3, 5, 10)
    vol_windows: tuple[int, ...] = (5, 10, 21, 63)
    ewma_lambda: float = 0.94
    ema_period: int = 20
    rsi_period: int = 14
    atr_period: int = 14
    bb_window: int = 20
    volume_z_window: int = 21
    drawdown_window: int = 63
    ffill_limit: int = 3


def _compute_rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / (avg_loss + _EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_atr_pct(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int,
) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr / (close + _EPS)


def build_features(
    df: pd.DataFrame,
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Build strictly causal volatility, momentum, and calendar features from OHLCV bars.

    Input shape: ``(T, 7)`` canonical OHLCV DataFrame sorted or unsorted by ``timestamp``.
    Output shape: ``(T, 7 + F)`` DataFrame where every feature at index ``t`` depends only
    on observations at or before ``t`` (no ``bfill``, ``interpolate``, or centered windows).
    """
    cfg = config or FeatureConfig()
    if df.empty:
        return df.copy()

    out = df.sort_values("timestamp", ascending=True).reset_index(drop=True).copy()
    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        out[col] = out[col].astype("float64").ffill(limit=cfg.ffill_limit)

    close = out["close"]
    high = out["high"]
    low = out["low"]
    open_ = out["open"]

    log_ret = compute_log_returns(close)
    out["log_return"] = log_ret
    out["abs_return"] = log_ret.abs()
    out["sq_return"] = log_ret**2

    for lag in cfg.return_lags:
        out[f"ret_lag_{lag}"] = log_ret.shift(lag)

    for win in cfg.vol_windows:
        out[f"rv_{win}"] = log_ret.rolling(window=win, min_periods=win).std(ddof=1)

    for intraday_win in (4, 16):
        if intraday_win not in cfg.vol_windows:
            out[f"rv_{intraday_win}"] = log_ret.rolling(window=intraday_win, min_periods=intraday_win).std(ddof=1)

    neg_sq = log_ret.clip(upper=0.0) ** 2
    out["downside_vol_21"] = np.sqrt(neg_sq.rolling(window=21, min_periods=21).mean().clip(lower=0.0))
    short_rv_col = f"rv_{cfg.vol_windows[0]}"
    out["vol_of_vol_21"] = out[short_rv_col].rolling(window=21, min_periods=21).std(ddof=1).fillna(0.0)

    ewma_var = out["sq_return"].ewm(
        alpha=1.0 - cfg.ewma_lambda,
        adjust=False,
        min_periods=5,
    ).mean()
    out["ewma_vol"] = np.sqrt(ewma_var.clip(lower=0.0))

    range_win = cfg.vol_windows[2] if len(cfg.vol_windows) >= 3 else 21
    out[f"parkinson_vol_{range_win}"] = compute_parkinson_volatility(
        high=high,
        low=low,
        window=range_win,
    )
    out[f"garman_klass_vol_{range_win}"] = compute_garman_klass_volatility(
        open_=open_,
        high=high,
        low=low,
        close=close,
        window=range_win,
    )

    out[f"atr_pct_{cfg.atr_period}"] = _compute_atr_pct(
        high=high,
        low=low,
        close=close,
        period=cfg.atr_period,
    )
    out[f"rsi_{cfg.rsi_period}"] = _compute_rsi(close=close, period=cfg.rsi_period)

    ema_line = close.ewm(span=cfg.ema_period, adjust=False, min_periods=cfg.ema_period).mean()
    out[f"ema_{cfg.ema_period}_dist_pct"] = np.log((close + _EPS) / (ema_line + _EPS))

    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_diff_pct"] = (macd - macd_signal) / (close + _EPS)

    bb_mean = close.rolling(window=cfg.bb_window, min_periods=cfg.bb_window).mean()
    bb_std = close.rolling(window=cfg.bb_window, min_periods=cfg.bb_window).std(ddof=1)
    out[f"bb_bandwidth_{cfg.bb_window}"] = (4.0 * bb_std) / (bb_mean + _EPS)

    log_vol = np.log1p(out["volume"].clip(lower=0.0))
    vol_mean = log_vol.rolling(window=cfg.volume_z_window, min_periods=cfg.volume_z_window).mean()
    vol_std = log_vol.rolling(window=cfg.volume_z_window, min_periods=cfg.volume_z_window).std(ddof=1)
    out[f"volume_zscore_{cfg.volume_z_window}"] = (log_vol - vol_mean) / (vol_std + _EPS)

    out["hl_spread"] = (high - low) / (close + _EPS)

    short_col = f"rv_{cfg.vol_windows[0]}"
    med_col = f"rv_{range_win}"
    out["vol_regime_ratio"] = out[short_col] / (out[med_col] + _EPS)

    rolling_peak = close.rolling(window=cfg.drawdown_window, min_periods=1).max()
    out[f"drawdown_{cfg.drawdown_window}"] = (close / (rolling_peak + _EPS)) - 1.0

    ts_utc = pd.to_datetime(out["timestamp"], utc=True)
    hour = ts_utc.dt.hour.astype("float64") + (ts_utc.dt.minute.astype("float64") / 60.0)
    dow = ts_utc.dt.dayofweek.astype("float64")
    month = (ts_utc.dt.month - 1).astype("float64")
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return engineered feature column names excluding raw OHLCV and target columns.

    Input shape: ``(T, C)`` engineered DataFrame.
    Output shape: list of ``F`` feature column names.
    """
    excluded = set(OHLCV_COLUMNS)
    return [
        col
        for col in df.columns
        if col not in excluded and not col.startswith("target_")
    ]
