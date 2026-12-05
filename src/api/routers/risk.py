"""HTTP routers for ChronoRisk volatility, risk endpoints, and web dashboard."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse

from src.api.schemas.risk import (
    AllModelsForecastResponse,
    ForecastResponse,
    HealthResponse,
    PredictionSeriesResponse,
    RiskReportResponse,
)
from src.api.services.risk_service import (
    InsufficientHistoryError,
    RiskService,
    SymbolNotFoundError,
)

router = APIRouter()

_DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "templates" / "dashboard.html"


def _get_service(request: Request) -> RiskService:
    return request.app.state.risk_service


@router.get("/", response_class=HTMLResponse, tags=["ui"])
def dashboard() -> HTMLResponse:
    """Serve the interactive ChronoRisk Web Dashboard."""
    html = _DASHBOARD_PATH.read_text(encoding="utf-8")
    return HTMLResponse(content=html)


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


@router.get("/api/v1/compare/{symbol}", response_model=AllModelsForecastResponse, tags=["risk"])
def compare_models(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="1d"),
    capital_usd: float = Query(default=10_000.0, gt=0.0),
) -> AllModelsForecastResponse:
    """Return side-by-side next-bar forecasts and USD risk figures across all loaded models."""
    service = _get_service(request)
    try:
        return service.get_all_models_risk(
            symbol=symbol,
            timeframe=timeframe,
            capital_usd=capital_usd,
        )
    except SymbolNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/api/v1/series/{symbol}", response_model=PredictionSeriesResponse, tags=["risk"])
def get_prediction_series(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="1d"),
    model: str = Query(default="garch"),
    limit: int = Query(default=120, ge=10, le=500),
) -> PredictionSeriesResponse:
    """Return recent causal forecast vs. realized return/volatility series for charting."""
    service = _get_service(request)
    try:
        return service.get_recent_series(
            symbol=symbol,
            timeframe=timeframe,
            model_name=model,
            limit=limit,
        )
    except SymbolNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
