"""Model drift and regime-shift monitoring across volatility, Kupiec, and Christoffersen tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.api.schemas.risk import ModelValidationItem


@dataclass(frozen=True)
class DriftAssessment:
    """Health and calibration drift summary for a single asset-timeframe-model."""

    symbol: str
    timeframe: str
    model: str
    status: str
    vol_shift_ratio: float
    kupiec_p_value: float
    christoffersen_p_value: float
    qlike_vol: float
    alerts: list[str]
    recommendation: str


def assess_model_drift(
    symbol: str,
    timeframe: str,
    model_item: ModelValidationItem,
    recent_returns: np.ndarray,
) -> DriftAssessment:
    """Assess calibration and volatility-regime drift from recent realized returns and validation stats."""
    rets = np.asarray(recent_returns, dtype=np.float64)
    rets = rets[np.isfinite(rets)]

    if len(rets) >= 40:
        vol_30 = float(np.std(rets[-30:], ddof=1))
        vol_base = float(np.std(rets, ddof=1))
        vol_shift_ratio = float(vol_30 / max(vol_base, 1e-8))
    else:
        vol_shift_ratio = 1.0

    alerts: list[str] = []
    if not model_item.kupiec_passed:
        alerts.append(f"Kupiec POF failed (p={model_item.kupiec_p_value:.4f} < 0.05)")
    if model_item.christoffersen_p_value < 0.05:
        alerts.append(f"Breach clustering detected (Christoffersen p={model_item.christoffersen_p_value:.4f} < 0.05)")
    if vol_shift_ratio >= 1.8 or vol_shift_ratio <= 0.55:
        alerts.append(f"Volatility regime shift (30-bar/240-bar vol ratio = {vol_shift_ratio:.2f}x)")

    if len(alerts) >= 2:
        status = "RETRAIN_RECOMMENDED"
        recommendation = (
            f"Multiple drift signals triggered for {symbol} ({timeframe}, {model_item.model.upper()}). "
            f"Run walk-forward retraining (`python -m src.evaluation.run_walk_forward --symbol {symbol} --timeframe {timeframe} --model {model_item.model}`)."
        )
    elif len(alerts) == 1:
        status = "WATCH"
        recommendation = (
            f"Single drift warning detected ({alerts[0]}). Monitor next 10-20 bars or switch to a better-calibrated model."
        )
    else:
        status = "HEALTHY"
        recommendation = (
            f"Model {model_item.model.upper()} is well-calibrated (Kupiec p={model_item.kupiec_p_value:.3f}, "
            f"Christoffersen p={model_item.christoffersen_p_value:.3f}, vol ratio={vol_shift_ratio:.2f}x)."
        )

    return DriftAssessment(
        symbol=symbol,
        timeframe=timeframe,
        model=model_item.model,
        status=status,
        vol_shift_ratio=round(vol_shift_ratio, 3),
        kupiec_p_value=model_item.kupiec_p_value,
        christoffersen_p_value=model_item.christoffersen_p_value,
        qlike_vol=model_item.qlike_vol,
        alerts=alerts,
        recommendation=recommendation,
    )
