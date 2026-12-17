"""Causal Multi-Horizon Volatility Term Structure & Risk Cone engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t

from src.evaluation.risk_metrics import estimate_student_t_df


@dataclass(frozen=True)
class HorizonRiskPoint:
    """Risk projection at a specific multi-bar horizon."""

    horizon_bars: int
    label: str
    mean_reverting_vol_pct: float
    naive_sqrt_vol_pct: float
    var_95_pct: float
    var_99_pct: float
    cvar_95_pct: float
    lower_95_price: float
    upper_95_price: float


@dataclass(frozen=True)
class VolatilityTermStructure:
    """Mean-reverting multi-horizon volatility term structure anchored to 1-step forecast."""

    symbol: str
    timeframe: str
    model: str
    current_price: float
    long_run_bar_vol_pct: float
    persistence: float
    term_shape: str
    estimated_df: float
    points: list[HorizonRiskPoint]


def _default_horizons(timeframe: str) -> list[tuple[int, str]]:
    if timeframe == "15m":
        return [(1, "+15m"), (4, "+1h"), (16, "+4h"), (96, "+24h")]
    return [(1, "+1d"), (5, "+1w"), (21, "+1m")]


def _estimate_causal_persistence(returns: np.ndarray) -> float:
    """Estimate lag-1 squared-return autocorrelation as causal variance persistence."""
    if len(returns) < 25:
        return 0.88
    sq = returns ** 2
    sq_centered = sq - float(np.mean(sq))
    denom = float(np.dot(sq_centered[:-1], sq_centered[:-1]))
    if denom <= 1e-18:
        return 0.88
    numer = float(np.dot(sq_centered[1:], sq_centered[:-1]))
    acf1 = numer / denom
    if not np.isfinite(acf1):
        return 0.88
    return float(np.clip(0.65 + 0.30 * max(acf1, 0.0), 0.50, 0.96))


def compute_volatility_term_structure(
    symbol: str,
    timeframe: str,
    model: str,
    current_price: float,
    sigma_1step: float,
    realized_log_returns: np.ndarray,
    estimated_df: float | None = None,
    horizons: list[tuple[int, str]] | None = None,
) -> VolatilityTermStructure:
    """Compute causal mean-reverting GARCH-style term structure and Student-t risk cone."""
    rets = np.asarray(realized_log_returns, dtype=np.float64)
    rets = rets[np.isfinite(rets)]
    if len(rets) < 10:
        raise ValueError("Need at least 10 finite realized log returns for term structure.")

    tail_rets = rets[-252:]
    long_run_var = max(float(np.var(tail_rets, ddof=1)), 1e-10)
    long_run_sigma = float(np.sqrt(long_run_var))
    sig1 = max(float(sigma_1step), 1e-6)
    sig1_var = sig1 ** 2
    phi = _estimate_causal_persistence(tail_rets)

    df_val = float(estimated_df) if estimated_df is not None else estimate_student_t_df(tail_rets)
    df_val = float(np.clip(df_val, 3.1, 50.0))
    t_scale = float(np.sqrt((df_val - 2.0) / df_val))
    t_95 = float(student_t.ppf(0.95, df=df_val))
    t_99 = float(student_t.ppf(0.99, df=df_val))
    q95 = t_95 * t_scale
    q99 = t_99 * t_scale
    cvar_mult = (
        (float(student_t.pdf(t_95, df=df_val)) / 0.05)
        * ((df_val + t_95 ** 2) / (df_val - 1.0))
        * t_scale
    )

    if sig1 < 0.90 * long_run_sigma:
        term_shape = "CONTANGO"
    elif sig1 > 1.15 * long_run_sigma:
        term_shape = "BACKWARDATION"
    else:
        term_shape = "FLAT"

    horizon_specs = horizons if horizons is not None else _default_horizons(timeframe)
    points: list[HorizonRiskPoint] = []
    px = max(float(current_price), 1e-8)

    for h_bars, label in horizon_specs:
        h_int = max(int(h_bars), 1)
        cum_var = 0.0
        for k in range(1, h_int + 1):
            var_k = long_run_var + (phi ** (k - 1)) * (sig1_var - long_run_var)
            cum_var += max(var_k, 1e-12)

        sigma_mr = float(np.sqrt(cum_var))
        sigma_naive = sig1 * float(np.sqrt(h_int))
        var95 = q95 * sigma_mr * 100.0
        var99 = q99 * sigma_mr * 100.0
        cvar95 = cvar_mult * sigma_mr * 100.0

        points.append(
            HorizonRiskPoint(
                horizon_bars=h_int,
                label=label,
                mean_reverting_vol_pct=round(sigma_mr * 100.0, 3),
                naive_sqrt_vol_pct=round(sigma_naive * 100.0, 3),
                var_95_pct=round(var95, 3),
                var_99_pct=round(var99, 3),
                cvar_95_pct=round(cvar95, 3),
                lower_95_price=round(px * float(np.exp(-q95 * sigma_mr)), 4),
                upper_95_price=round(px * float(np.exp(q95 * sigma_mr)), 4),
            )
        )

    return VolatilityTermStructure(
        symbol=symbol,
        timeframe=timeframe,
        model=model,
        current_price=round(px, 4),
        long_run_bar_vol_pct=round(long_run_sigma * 100.0, 3),
        persistence=round(phi, 4),
        term_shape=term_shape,
        estimated_df=round(df_val, 2),
        points=points,
    )
