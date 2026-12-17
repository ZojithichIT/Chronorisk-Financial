"""Strictly causal Market Regime Detector and Markov transition estimator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

REGIME_ORDER: tuple[str, ...] = ("CALM", "NORMAL", "STRESS", "CRISIS")
REGIME_HAIRCUTS: dict[str, float] = {
    "CALM": 1.0,
    "NORMAL": 1.0,
    "STRESS": 0.75,
    "CRISIS": 0.50,
}


@dataclass(frozen=True)
class RegimePoint:
    """Single historical bar annotated with its causal market regime."""

    timestamp: datetime
    regime: str
    rv_21: float
    vol_accel: float
    drawdown_60: float


@dataclass(frozen=True)
class RegimeReport:
    """Causal regime classification, Markov transition matrix, and recent regime trail."""

    symbol: str
    timeframe: str
    current_regime: str
    regime_haircut: float
    transition_probs: dict[str, float]
    transition_matrix: list[list[float]]
    regime_order: list[str]
    regime_counts: dict[str, int]
    history: list[RegimePoint]


def detect_causal_regimes(
    symbol: str,
    timeframe: str,
    feat_df: pd.DataFrame,
    tail_points: int = 120,
    lookback: int = 252,
) -> RegimeReport:
    """Classify bars into CALM/NORMAL/STRESS/CRISIS using strictly past quantiles."""
    required = {"timestamp", "rv_21", "close"}
    missing = required - set(feat_df.columns)
    if missing:
        raise ValueError(f"Feature DataFrame missing required columns for regime detection: {sorted(missing)}")
    if feat_df.empty:
        raise ValueError("Feature DataFrame is empty.")

    timestamps = pd.to_datetime(feat_df["timestamp"], utc=True).tolist()
    rv_21 = feat_df["rv_21"].to_numpy(dtype=np.float64)
    if "vol_regime_ratio" in feat_df.columns:
        vol_accel = feat_df["vol_regime_ratio"].to_numpy(dtype=np.float64)
    elif "rv_5" in feat_df.columns:
        vol_accel = feat_df["rv_5"].to_numpy(dtype=np.float64) / np.maximum(rv_21, 1e-8)
    else:
        vol_accel = np.ones(len(feat_df), dtype=np.float64)

    close_s = feat_df["close"].astype(float)
    rolling_peak = close_s.rolling(window=60, min_periods=1).max()
    dd_60 = ((close_s / np.maximum(rolling_peak, 1e-12)) - 1.0).to_numpy(dtype=np.float64)

    n_obs = len(feat_df)
    crisis_dd = -0.10 if "/" in symbol else -0.05
    regimes: list[str] = []

    for t in range(n_obs):
        if t < 20 or not np.isfinite(rv_21[t]):
            regimes.append("NORMAL")
            continue

        start = max(0, t - lookback)
        hist_rv = rv_21[start : t + 1]
        hist_rv = hist_rv[np.isfinite(hist_rv)]
        if len(hist_rv) < 10:
            regimes.append("NORMAL")
            continue

        q30 = float(np.quantile(hist_rv, 0.30))
        q75 = float(np.quantile(hist_rv, 0.75))
        q92 = float(np.quantile(hist_rv, 0.92))
        dd_val = float(dd_60[t]) if np.isfinite(dd_60[t]) else 0.0
        accel_val = float(vol_accel[t]) if np.isfinite(vol_accel[t]) else 1.0

        if rv_21[t] >= q92 or dd_val <= crisis_dd:
            regimes.append("CRISIS")
        elif rv_21[t] >= q75 or accel_val >= 1.35:
            regimes.append("STRESS")
        elif rv_21[t] <= q30 and dd_val > crisis_dd * 0.4:
            regimes.append("CALM")
        else:
            regimes.append("NORMAL")

    idx_map = {name: idx for idx, name in enumerate(REGIME_ORDER)}
    counts_mat = np.full((len(REGIME_ORDER), len(REGIME_ORDER)), 0.5, dtype=np.float64)
    for t in range(n_obs - 1):
        i = idx_map[regimes[t]]
        j = idx_map[regimes[t + 1]]
        counts_mat[i, j] += 1.0

    row_sums = counts_mat.sum(axis=1, keepdims=True)
    trans_mat = counts_mat / np.maximum(row_sums, 1e-8)

    current_regime = regimes[-1]
    cur_idx = idx_map[current_regime]
    trans_probs = {
        name: round(float(trans_mat[cur_idx, j]), 4)
        for j, name in enumerate(REGIME_ORDER)
    }

    regime_counts = {name: int(sum(1 for r in regimes if r == name)) for name in REGIME_ORDER}
    start_tail = max(0, n_obs - max(int(tail_points), 1))
    history = [
        RegimePoint(
            timestamp=timestamps[t].to_pydatetime() if hasattr(timestamps[t], "to_pydatetime") else timestamps[t],
            regime=regimes[t],
            rv_21=round(float(rv_21[t]) if np.isfinite(rv_21[t]) else 0.0, 6),
            vol_accel=round(float(vol_accel[t]) if np.isfinite(vol_accel[t]) else 1.0, 4),
            drawdown_60=round(float(dd_60[t]) if np.isfinite(dd_60[t]) else 0.0, 6),
        )
        for t in range(start_tail, n_obs)
    ]

    return RegimeReport(
        symbol=symbol,
        timeframe=timeframe,
        current_regime=current_regime,
        regime_haircut=REGIME_HAIRCUTS[current_regime],
        transition_probs=trans_probs,
        transition_matrix=[[round(float(val), 4) for val in row] for row in trans_mat],
        regime_order=list(REGIME_ORDER),
        regime_counts=regime_counts,
        history=history,
    )
