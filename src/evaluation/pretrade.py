"""Pre-Trade Risk Guardrails: Liquidation vs. Tail VaR, Stop-Loss Probability & Regime Haircut."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t


@dataclass(frozen=True)
class PreTradeRiskReport:
    """Risk guardrail evaluation for a proposed leveraged/stop-loss position."""

    symbol: str
    timeframe: str
    side: str
    notional_usd: float
    leverage: float
    stop_loss_pct: float
    current_price: float
    stop_loss_price: float
    liquidation_price: float
    liquidation_distance_pct: float
    var_95_1bar_pct: float
    var_99_1bar_pct: float
    var_99_4bar_pct: float
    sl_hit_prob_1bar_pct: float
    sl_hit_prob_4bar_pct: float
    regime: str
    regime_haircut: float
    max_safe_leverage: float
    status: str
    warnings: list[str]
    recommendation: str


def evaluate_pretrade_risk(
    symbol: str,
    timeframe: str,
    side: str,
    notional_usd: float,
    leverage: float,
    stop_loss_pct: float,
    current_price: float,
    sigma_1step: float,
    var_95_1bar_pct: float,
    var_99_1bar_pct: float,
    var_99_4bar_pct: float,
    estimated_df: float = 5.0,
    regime: str = "NORMAL",
    regime_haircut: float = 1.0,
    maintenance_margin: float = 0.005,
) -> PreTradeRiskReport:
    """Evaluate stop-loss noise risk and liquidation tail overlap against Student-t VaR."""
    side_norm = side.strip().upper()
    if side_norm not in {"LONG", "SHORT"}:
        raise ValueError(f"Unsupported side {side!r}; expected 'LONG' or 'SHORT'.")

    lev = max(float(leverage), 0.1)
    sl_pct = max(float(stop_loss_pct), 0.05)
    px = max(float(current_price), 1e-8)
    sig1 = max(float(sigma_1step), 1e-6)
    df_val = float(np.clip(estimated_df, 3.1, 50.0))

    liq_dist_pct = max((1.0 / lev) * (1.0 - maintenance_margin) * 100.0, 0.1)
    if side_norm == "LONG":
        sl_price = px * (1.0 - sl_pct / 100.0)
        liq_price = px * max(1.0 - liq_dist_pct / 100.0, 0.0)
    else:
        sl_price = px * (1.0 + sl_pct / 100.0)
        liq_price = px * (1.0 + liq_dist_pct / 100.0)

    t_scale = float(np.sqrt((df_val - 2.0) / df_val))
    scale_1 = max(sig1 * t_scale, 1e-8)
    z_1 = (sl_pct / 100.0) / scale_1
    sl_prob_1 = float(np.clip(2.0 * float(student_t.sf(z_1, df=df_val)) * 100.0, 0.0, 100.0))

    ratio_4 = max(float(var_99_4bar_pct) / max(float(var_99_1bar_pct), 1e-6), 1.0)
    scale_4 = scale_1 * ratio_4
    z_4 = (sl_pct / 100.0) / scale_4
    sl_prob_4 = float(np.clip(2.0 * float(student_t.sf(z_4, df=df_val)) * 100.0, 0.0, 100.0))

    raw_safe_lev = (1.0 - maintenance_margin) / max(float(var_99_4bar_pct) / 100.0, 1e-4)
    max_safe_lev = round(float(np.clip(raw_safe_lev * float(regime_haircut), 1.0, 20.0)), 2)

    warnings: list[str] = []
    status = "SAFE"

    if liq_dist_pct <= float(var_99_1bar_pct):
        warnings.append("LIQUIDATION_IN_1BAR_VAR99")
        status = "DANGER"
    elif liq_dist_pct <= float(var_99_4bar_pct):
        warnings.append("LIQUIDATION_IN_4BAR_VAR99")
        status = "DANGER"

    if lev > max_safe_lev:
        warnings.append("LEVERAGE_EXCEEDS_SAFE_CAP")
        if status != "DANGER":
            status = "WARNING"

    if sl_prob_1 >= 35.0:
        warnings.append("TIGHT_STOP_LOSS_NOISE")
        if status == "SAFE":
            status = "WARNING"

    if status == "DANGER":
        recommendation = (
            f"Reduce leverage <= {max_safe_lev:.2f}x ({regime} regime haircut {regime_haircut:.2f}x) "
            f"so liquidation distance ({liq_dist_pct:.2f}%) clears 4-bar VaR 99% ({var_99_4bar_pct:.2f}%)."
        )
    elif status == "WARNING":
        recommendation = (
            f"Caution: consider widening Stop-Loss or capping leverage at <= {max_safe_lev:.2f}x "
            f"under {regime} regime."
        )
    else:
        recommendation = (
            f"Trade passes pre-trade tail checks ({regime} regime, liquidation outside 4-bar VaR 99%)."
        )

    return PreTradeRiskReport(
        symbol=symbol,
        timeframe=timeframe,
        side=side_norm,
        notional_usd=round(float(notional_usd), 2),
        leverage=round(lev, 2),
        stop_loss_pct=round(sl_pct, 2),
        current_price=round(px, 4),
        stop_loss_price=round(sl_price, 4),
        liquidation_price=round(liq_price, 4),
        liquidation_distance_pct=round(liq_dist_pct, 2),
        var_95_1bar_pct=round(float(var_95_1bar_pct), 2),
        var_99_1bar_pct=round(float(var_99_1bar_pct), 2),
        var_99_4bar_pct=round(float(var_99_4bar_pct), 2),
        sl_hit_prob_1bar_pct=round(sl_prob_1, 2),
        sl_hit_prob_4bar_pct=round(sl_prob_4, 2),
        regime=regime,
        regime_haircut=round(float(regime_haircut), 2),
        max_safe_leverage=max_safe_lev,
        status=status,
        warnings=warnings,
        recommendation=recommendation,
    )
