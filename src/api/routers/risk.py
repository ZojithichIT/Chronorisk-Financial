"""HTTP routers for ChronoRisk volatility, risk endpoints, live streaming, and web dashboard."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from src.api.schemas.risk import (
    AllModelsForecastResponse,
    ForecastResponse,
    HealthResponse,
    LiveTickResponse,
    PredictionSeriesResponse,
    RiskReportResponse,
    ValidationReportResponse,
)
from src.api.services.live_feed import LiveMarketFeed
from src.api.services.risk_service import (
    InsufficientHistoryError,
    RiskService,
    SymbolNotFoundError,
    _normalize_api_symbol,
)

router = APIRouter()

_DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "templates" / "dashboard.html"


def _get_service(request: Request) -> RiskService:
    return request.app.state.risk_service


def _get_live_feed(request: Request) -> LiveMarketFeed:
    feed = getattr(request.app.state, "live_feed", None)
    if feed is None:
        feed = LiveMarketFeed(raw_dir=_get_service(request).raw_dir)
        request.app.state.live_feed = feed
    return feed


def _build_live_tick(
    service: RiskService,
    feed: LiveMarketFeed,
    symbol: str,
    timeframe: str,
    model: str,
    capital_usd: float,
) -> LiveTickResponse:
    resolved_symbol = _normalize_api_symbol(symbol)
    snap = feed.poll_latest(resolved_symbol, timeframe=timeframe, raw_dir=service.raw_dir)
    rk = service.get_risk_report(
        symbol=resolved_symbol,
        timeframe=timeframe,
        model=model,
        current_price=snap.live_price,
    )
    live_ret_pct = float(np.log(snap.live_price / rk.last_close) * 100.0) if rk.last_close > 0 else 0.0
    return LiveTickResponse(
        symbol=resolved_symbol,
        timeframe=timeframe,
        model=model,
        feed_status=snap.feed_status,
        server_time_utc=snap.server_time_utc.to_pydatetime(),
        bar_open_time=snap.bar_open_time.to_pydatetime(),
        next_bar_close_time=snap.next_bar_close_time.to_pydatetime(),
        seconds_to_bar_close=snap.seconds_to_bar_close,
        last_closed_price=round(rk.last_close, 2),
        live_price=round(snap.live_price, 2),
        live_bar_return_pct=round(live_ret_pct, 3),
        pred_vol_pct=round(rk.sigma_pred * 100.0, 2),
        annualized_volatility_pct=round(rk.annualized_volatility * 100.0, 1),
        expected_low_95=round(rk.expected_low_95, 2),
        expected_high_95=round(rk.expected_high_95, 2),
        var_95_pct=round(rk.var_95 * 100.0, 2),
        var_95_usd=round(capital_usd * rk.var_95, 2),
        var_99_pct=round(rk.var_99 * 100.0, 2),
        var_99_usd=round(capital_usd * rk.var_99, 2),
        target_weight_pct=round(rk.target_weight * 100.0, 1),
        recommended_position_usd=round(capital_usd * rk.target_weight, 2),
        live_var_95_breach=bool(rk.intraday_var_95_breach),
        live_var_99_breach=bool(rk.intraday_var_99_breach),
    )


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


@router.get("/api/v1/live/{symbol}", response_model=LiveTickResponse, tags=["live"])
def get_live_tick(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="15m"),
    model: str = Query(default="garch"),
    capital_usd: float = Query(default=10_000.0, gt=0.0),
) -> LiveTickResponse:
    """Poll latest exchange bar, persist closed candles, and return live forecast snapshot."""
    service = _get_service(request)
    feed = _get_live_feed(request)
    try:
        return _build_live_tick(
            service=service,
            feed=feed,
            symbol=symbol,
            timeframe=timeframe,
            model=model,
            capital_usd=capital_usd,
        )
    except (SymbolNotFoundError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/api/v1/stream/{symbol}", tags=["live"])
async def stream_live_ticks(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="15m"),
    model: str = Query(default="garch"),
    capital_usd: float = Query(default=10_000.0, gt=0.0),
    interval_sec: int = Query(default=5, ge=2, le=60),
) -> StreamingResponse:
    """Continuously stream live exchange price, 15m forecast, and VaR breach status via SSE."""
    service = _get_service(request)
    feed = _get_live_feed(request)

    async def event_generator() -> AsyncIterator[str]:
        while not await request.is_disconnected():
            try:
                tick = await asyncio.to_thread(
                    _build_live_tick,
                    service,
                    feed,
                    symbol,
                    timeframe,
                    model,
                    capital_usd,
                )
                yield f"data: {tick.model_dump_json()}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {str(exc)}\n\n"
            await asyncio.sleep(interval_sec)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/api/v1/validation/{symbol}", response_model=ValidationReportResponse, tags=["risk"])
def get_validation_report(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="1d"),
    limit: int = Query(default=240, ge=30, le=1000),
) -> ValidationReportResponse:
    """Return ADF stationarity, EMA20/RSI(14) state, and out-of-sample reliability metrics."""
    service = _get_service(request)
    try:
        return service.get_validation_report(symbol=symbol, timeframe=timeframe, limit=limit)
    except SymbolNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
