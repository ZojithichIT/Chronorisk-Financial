"""HTTP routers for ChronoRisk volatility and risk endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from src.api.schemas.risk import ForecastResponse, HealthResponse, RiskReportResponse
from src.api.services.risk_service import (
    InsufficientHistoryError,
    RiskService,
    SymbolNotFoundError,
)

router = APIRouter()


def _get_service(request: Request) -> RiskService:
    return request.app.state.risk_service


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> HealthResponse:
    """Report API readiness and loaded model artifacts."""
    service = _get_service(request)
    return HealthResponse(status="ok", loaded_models=sorted(service.artifacts.keys()))


@router.get("/api/v1/forecast/{symbol}", response_model=ForecastResponse, tags=["risk"])
def get_forecast(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="1d"),
    model: str = Query(default="lightgbm"),
) -> ForecastResponse:
    """Return latest volatility and expected return forecast for ``symbol``."""
    service = _get_service(request)
    try:
        return service.get_forecast(symbol=symbol, timeframe=timeframe, model=model)
    except SymbolNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/api/v1/risk/{symbol}", response_model=RiskReportResponse, tags=["risk"])
def get_risk_report(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="1d"),
    model: str = Query(default="lightgbm"),
    current_price: float | None = Query(default=None, gt=0.0),
    target_annual_vol: float = Query(default=0.15, gt=0.0, le=2.0),
    max_leverage: float = Query(default=1.5, gt=0.0, le=5.0),
) -> RiskReportResponse:
    """Return VaR/CVaR, volatility-target weight, and optional intraday breach status."""
    service = _get_service(request)
    try:
        return service.get_risk_report(
            symbol=symbol,
            timeframe=timeframe,
            model=model,
            current_price=current_price,
            target_annual_vol=target_annual_vol,
            max_leverage=max_leverage,
        )
    except SymbolNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
