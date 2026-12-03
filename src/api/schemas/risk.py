"""Pydantic v2 response schemas for ChronoRisk FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service health and loaded model registry status."""

    status: str = Field(..., examples=["ok"])
    loaded_models: list[str] = Field(default_factory=list)


class ForecastResponse(BaseModel):
    """Next-horizon volatility and return forecast for a symbol."""

    symbol: str
    timeframe: str
    model: str
    as_of_timestamp: datetime
    mu_pred: float
    sigma_pred: float
    annualized_volatility: float


class RiskReportResponse(BaseModel):
    """Comprehensive risk metrics, position sizing, and intraday breach status."""

    symbol: str
    timeframe: str
    model: str
    as_of_timestamp: datetime
    sigma_pred: float
    annualized_volatility: float
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    target_weight: float
    intraday_return: float | None = None
    intraday_var_95_breach: bool | None = None
    intraday_var_99_breach: bool | None = None
