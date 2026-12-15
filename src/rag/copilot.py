"""Risk Copilot combining live quant metrics, historical analogs (Part A), and news RAG (Part B)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.api.schemas.risk import RiskReportResponse, ValidationReportResponse
from src.rag.news_store import NewsDocument
from src.rag.pattern_retriever import HistoricalAnalog


@dataclass(frozen=True)
class RAGBriefing:
    """Structured risk intelligence briefing grounded in quant + historical + news evidence."""

    risk_level: str
    headline_sentiment: float
    macro_event_risk: float
    analog_consensus_pct: float
    event_haircut_pct: float
    summary: str
    drivers: list[str]
    actionable_guidance: str
    analogs: list[HistoricalAnalog]
    news_items: list[NewsDocument]


class RiskCopilot:
    """Synthesizes grounded natural-language risk explanations from RAG evidence."""

    def synthesize(
        self,
        symbol: str,
        timeframe: str,
        model: str,
        capital_usd: float,
        risk: RiskReportResponse,
        validation: ValidationReportResponse,
        analogs: list[HistoricalAnalog],
        news_items: list[NewsDocument],
    ) -> RAGBriefing:
        """Build a deterministic, evidence-backed risk briefing without hallucinated figures."""
        avg_sent = float(np.mean([n.sentiment_score for n in news_items])) if news_items else 0.0
        avg_event_risk = float(np.mean([n.event_risk_score for n in news_items])) if news_items else 0.2
        analog_avg_vol = float(np.mean([a.next_vol_pct for a in analogs])) if analogs else risk.sigma_pred * 100.0
        analog_worst_ret = float(min((a.next_return_pct for a in analogs), default=0.0))
        sigma_pct = risk.sigma_pred * 100.0
        analog_consensus_pct = (
            float(np.mean([1.0 if a.next_vol_pct >= sigma_pct else 0.0 for a in analogs]) * 100.0)
            if analogs
            else 0.0
        )

        breach_95 = bool(risk.intraday_var_95_breach)
        breach_99 = bool(risk.intraday_var_99_breach)
        ann_vol_pct = risk.annualized_volatility * 100.0

        if breach_99:
            risk_level = "CRITICAL"
        elif breach_95 or ann_vol_pct >= 75.0 or avg_event_risk >= 0.65:
            risk_level = "ELEVATED"
        elif ann_vol_pct >= 35.0 or avg_event_risk >= 0.40:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"

        if risk_level == "CRITICAL" or (avg_event_risk >= 0.65 and analog_consensus_pct >= 60.0):
            event_haircut_pct = 20.0
        elif avg_event_risk >= 0.50 or analog_consensus_pct >= 66.0:
            event_haircut_pct = 10.0
        else:
            event_haircut_pct = 0.0

        model_val = next((m for m in validation.models if m.model == model), None)
        kupiec_note = (
            f"Kupiec p={model_val.kupiec_p_value:.3f} (Grade {model_val.reliability_grade})"
            if model_val is not None
            else "calibrated walk-forward"
        )

        var95_usd = capital_usd * risk.var_95
        adj_weight = risk.target_weight * (1.0 - event_haircut_pct / 100.0)
        rec_pos_usd = capital_usd * adj_weight

        summary = (
            f"{symbol} ({timeframe}) via {model.upper()}: forecasted next-bar volatility is "
            f"{risk.sigma_pred * 100.0:.2f}% ({ann_vol_pct:.1f}% annualized, {kupiec_note}). "
            f"95% price envelope spans ${risk.expected_low_95:,.2f} - ${risk.expected_high_95:,.2f}; "
            f"Top-{len(analogs)} historical analogs averaged {analog_avg_vol:.2f}% next-bar volatility "
            f"({analog_consensus_pct:.0f}% elevated-vol consensus)."
        )

        drivers = [
            f"Technical state: Price vs EMA20 is {'below' if risk.last_close < validation.latest_ema_20 else 'above'} (${validation.latest_ema_20:,.2f}), RSI(14)={validation.latest_rsi_14:.1f} ({validation.rsi_regime}).",
            f"Historical memory (Part A): {len(analogs)} similar past regimes showed worst next-bar move of {analog_worst_ret:+.2f}% and mean vol {analog_avg_vol:.2f}%.",
            f"News & macro context (Part B): avg headline sentiment {avg_sent:+.2f}, macro event-risk {avg_event_risk:.2f} across {len(news_items)} retrieved articles.",
        ]
        if breach_95:
            drivers.insert(0, "LIVE ALERT: Current price action breached the 95% VaR threshold.")

        haircut_note = f" (includes -{event_haircut_pct:.0f}% RAG event haircut)" if event_haircut_pct > 0 else ""
        if risk_level in {"CRITICAL", "ELEVATED"}:
            actionable = (
                f"Trim or cap exposure near ${rec_pos_usd:,.0f} ({adj_weight * 100.0:.1f}% of ${capital_usd:,.0f}){haircut_note}; "
                f"keep 95% VaR loss budget at ${var95_usd:,.0f} per bar."
            )
        else:
            actionable = (
                f"Volatility regime is contained ({risk_level}). Target position ${rec_pos_usd:,.0f} "
                f"({adj_weight * 100.0:.1f}% weight){haircut_note} with ${var95_usd:,.0f} 95% VaR budget."
            )

        return RAGBriefing(
            risk_level=risk_level,
            headline_sentiment=round(avg_sent, 3),
            macro_event_risk=round(avg_event_risk, 3),
            analog_consensus_pct=round(analog_consensus_pct, 1),
            event_haircut_pct=round(event_haircut_pct, 1),
            summary=summary,
            drivers=drivers,
            actionable_guidance=actionable,
            analogs=analogs,
            news_items=news_items,
        )
