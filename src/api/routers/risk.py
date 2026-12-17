"""HTTP routers for ChronoRisk volatility, risk endpoints, live streaming, and web dashboard."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse

from src.api.schemas.risk import (
    AllModelsForecastResponse,
    BacktestReportResponse,
    BetaShockAssetItem,
    DriftReportResponse,
    ForecastResponse,
    HealthResponse,
    HistoricalAnalogItem,
    HorizonRiskPointSchema,
    LiveTickResponse,
    NewsItem,
    PortfolioAssetContribution,
    PortfolioOptimizeResponse,
    PortfolioRiskRequest,
    PortfolioRiskResponse,
    PortfolioShockRequest,
    PortfolioShockResponse,
    PredictionSeriesResponse,
    PreTradeRequest,
    PreTradeResponse,
    RAGAnalogsResponse,
    RAGExplainResponse,
    RegimePointSchema,
    RegimeResponse,
    RetrainJobItem,
    RetrainStatusResponse,
    RiskReportResponse,
    StressScenarioItem,
    TermStructureResponse,
    ValidationReportResponse,
)
from src.api.services.alerting import RiskAlertService
from src.api.services.live_feed import LiveMarketFeed
from src.api.services.retrain_service import RetrainManager
from src.api.services.risk_service import (
    InsufficientHistoryError,
    RiskService,
    SymbolNotFoundError,
    _normalize_api_symbol,
)
from src.config import get_settings
from src.evaluation.drift_monitor import assess_model_drift
from src.evaluation.portfolio_risk import (
    PORTFOLIO_PRESETS,
    PortfolioRiskSummary,
    compute_portfolio_risk,
    optimize_portfolio_weights,
    simulate_beta_shock,
)
from src.evaluation.pretrade import evaluate_pretrade_risk
from src.evaluation.regime_detector import detect_causal_regimes
from src.features.engineering import build_features
from src.ingestion.storage import load_from_parquet
from src.models.term_structure import compute_volatility_term_structure
from src.rag.copilot import RiskCopilot
from src.rag.news_store import NewsRAGStore
from src.rag.pattern_retriever import find_top_historical_analogs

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


def _get_news_store(request: Request) -> NewsRAGStore:
    store = getattr(request.app.state, "news_store", None)
    if store is None:
        cache_path = get_settings().raw_data_dir / "news_cache.json"
        store = NewsRAGStore(cache_path=cache_path)
        request.app.state.news_store = store
    return store


def _get_alert_service(request: Request) -> RiskAlertService:
    svc = getattr(request.app.state, "alert_service", None)
    if svc is None:
        settings = get_settings()
        svc = RiskAlertService(
            webhook_url=settings.alert_webhook_url,
            cooldown_seconds=settings.alert_cooldown_seconds,
        )
        request.app.state.alert_service = svc
    return svc


def _get_retrain_manager(request: Request) -> RetrainManager:
    mgr = getattr(request.app.state, "retrain_manager", None)
    if mgr is None:
        mgr = RetrainManager()
        request.app.state.retrain_manager = mgr
    return mgr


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


def _to_portfolio_response(summary: PortfolioRiskSummary) -> PortfolioRiskResponse:
    return PortfolioRiskResponse(
        capital_usd=summary.capital_usd,
        n_obs=summary.n_obs,
        estimated_df=summary.estimated_df,
        portfolio_daily_vol_pct=summary.portfolio_daily_vol_pct,
        portfolio_annual_vol_pct=summary.portfolio_annual_vol_pct,
        gaussian_var_95_pct=summary.gaussian_var_95_pct,
        gaussian_var_95_usd=summary.gaussian_var_95_usd,
        student_t_var_95_pct=summary.student_t_var_95_pct,
        student_t_var_95_usd=summary.student_t_var_95_usd,
        standalone_var_sum_usd=summary.standalone_var_sum_usd,
        diversification_benefit_usd=summary.diversification_benefit_usd,
        diversification_benefit_pct=summary.diversification_benefit_pct,
        symbols=summary.symbols,
        correlation_matrix=summary.correlation_matrix,
        contributions=[
            PortfolioAssetContribution(
                symbol=c.symbol,
                weight_pct=c.weight_pct,
                daily_vol_pct=c.daily_vol_pct,
                standalone_var_95_usd=c.standalone_var_95_usd,
                risk_contribution_pct=c.risk_contribution_pct,
            )
            for c in summary.contributions
        ],
        stress_tests=[
            StressScenarioItem(name=s.name, loss_pct=s.loss_pct, loss_usd=s.loss_usd)
            for s in summary.stress_tests
        ],
        short_term_avg_corr=summary.short_term_avg_corr,
        baseline_avg_corr=summary.baseline_avg_corr,
        contagion_status=summary.contagion_status,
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


@router.get("/api/v1/backtest/{symbol}", response_model=BacktestReportResponse, tags=["risk"])
def get_backtest_report(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="1d"),
    model: str = Query(default="ensemble"),
    limit: int = Query(default=240, ge=30, le=1000),
    target_annual_vol: float = Query(default=0.15, gt=0.01, le=2.0),
    max_leverage: float = Query(default=1.5, gt=0.1, le=5.0),
    fee_bps: float | None = Query(default=None, ge=0.0, le=100.0),
    rebalance_threshold: float = Query(default=0.10, ge=0.0, le=0.50),
) -> BacktestReportResponse:
    """Simulate volatility-targeted position sizing vs. Buy & Hold with transaction costs."""
    service = _get_service(request)
    try:
        return service.get_backtest_report(
            symbol=symbol,
            timeframe=timeframe,
            model=model,
            limit=limit,
            target_annual_vol=target_annual_vol,
            max_leverage=max_leverage,
            fee_bps=fee_bps,
            rebalance_threshold=rebalance_threshold,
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
    alert_service = _get_alert_service(request)
    try:
        tick = _build_live_tick(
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

    if tick.live_var_99_breach or tick.live_var_95_breach:
        level = "99%" if tick.live_var_99_breach else "95%"
        alert_service.notify(
            symbol=tick.symbol,
            alert_type="var_breach",
            severity="critical" if tick.live_var_99_breach else "warning",
            title=f"Live VaR {level} Breach",
            message=f"Return {tick.live_bar_return_pct:.2f}% breached {level} VaR ({timeframe}, {model}).",
            metadata={"live_price": tick.live_price, "var_95_pct": tick.var_95_pct, "var_99_pct": tick.var_99_pct},
        )
    return tick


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


@router.get("/api/v1/rag/analogs/{symbol}", response_model=RAGAnalogsResponse, tags=["rag"])
def get_rag_analogs(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="15m"),
    top_k: int = Query(default=3, ge=1, le=10),
) -> RAGAnalogsResponse:
    """Retrieve Top-K strictly past market regime analogs matching the latest closed bar."""
    service = _get_service(request)
    resolved_symbol = _normalize_api_symbol(symbol)
    raw_df = load_from_parquet(resolved_symbol, timeframe, raw_dir=service.raw_dir)
    if raw_df.empty:
        raise HTTPException(status_code=404, detail=f"No raw data found for {resolved_symbol} ({timeframe}).")
    feat_df = build_features(raw_df).dropna().reset_index(drop=True)
    if len(feat_df) < 65:
        raise HTTPException(status_code=422, detail=f"Insufficient bars for RAG analogs on {resolved_symbol}.")
    analogs = find_top_historical_analogs(feat_df, horizon=1, top_k=top_k, cache_key=(resolved_symbol, timeframe))
    return RAGAnalogsResponse(
        symbol=resolved_symbol,
        timeframe=timeframe,
        as_of_timestamp=feat_df["timestamp"].iloc[-1].to_pydatetime(),
        analogs=[
            HistoricalAnalogItem(
                timestamp=a.timestamp.to_pydatetime(),
                similarity=a.similarity,
                next_return_pct=a.next_return_pct,
                next_vol_pct=a.next_vol_pct,
                regime_label=a.regime_label,
            )
            for a in analogs
        ],
    )


@router.get("/api/v1/rag/explain/{symbol}", response_model=RAGExplainResponse, tags=["rag"])
def get_rag_explain(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="15m"),
    model: str = Query(default="garch"),
    capital_usd: float = Query(default=10_000.0, gt=0.0),
    top_k: int = Query(default=3, ge=1, le=10),
) -> RAGExplainResponse:
    """Synthesize a grounded Risk Copilot briefing from quant metrics, historical analogs, and news RAG."""
    service = _get_service(request)
    resolved_symbol = _normalize_api_symbol(symbol)
    try:
        risk_report = service.get_risk_report(symbol=resolved_symbol, timeframe=timeframe, model=model)
        val_report = service.get_validation_report(symbol=resolved_symbol, timeframe=timeframe, limit=240)
    except SymbolNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    raw_df = load_from_parquet(resolved_symbol, timeframe, raw_dir=service.raw_dir)
    feat_df = build_features(raw_df).dropna().reset_index(drop=True)
    analogs = find_top_historical_analogs(feat_df, horizon=1, top_k=top_k, cache_key=(resolved_symbol, timeframe))

    store = _get_news_store(request)
    query = f"volatility risk {val_report.rsi_regime} macro inflation"
    news_docs = store.retrieve(query=query, symbol=resolved_symbol, top_k=top_k)

    briefing = RiskCopilot().synthesize(
        symbol=resolved_symbol,
        timeframe=timeframe,
        model=model,
        capital_usd=capital_usd,
        risk=risk_report,
        validation=val_report,
        analogs=analogs,
        news_items=news_docs,
    )
    return RAGExplainResponse(
        symbol=resolved_symbol,
        timeframe=timeframe,
        model=model,
        capital_usd=capital_usd,
        risk_level=briefing.risk_level,
        headline_sentiment=briefing.headline_sentiment,
        macro_event_risk=briefing.macro_event_risk,
        analog_consensus_pct=briefing.analog_consensus_pct,
        event_haircut_pct=briefing.event_haircut_pct,
        summary=briefing.summary,
        drivers=briefing.drivers,
        actionable_guidance=briefing.actionable_guidance,
        analogs=[
            HistoricalAnalogItem(
                timestamp=a.timestamp.to_pydatetime(),
                similarity=a.similarity,
                next_return_pct=a.next_return_pct,
                next_vol_pct=a.next_vol_pct,
                regime_label=a.regime_label,
            )
            for a in briefing.analogs
        ],
        news_items=[
            NewsItem(
                title=n.title,
                source=n.source,
                url=n.url,
                published_utc=n.published_utc.to_pydatetime(),
                sentiment_score=n.sentiment_score,
                event_risk_score=n.event_risk_score,
                relevance_score=n.relevance_score,
            )
            for n in briefing.news_items
        ],
    )


@router.get("/api/v1/portfolio/risk", response_model=PortfolioRiskResponse, tags=["portfolio"])
def get_portfolio_risk_preset(
    request: Request,
    preset: str = Query(default="all_weather"),
    capital_usd: float = Query(default=10_000.0, gt=0.0),
) -> PortfolioRiskResponse:
    """Compute multi-asset EWMA portfolio VaR, correlation matrix, and stress tests for a preset."""
    weights = PORTFOLIO_PRESETS.get(preset)
    if weights is None:
        raise HTTPException(status_code=400, detail=f"Unknown portfolio preset: {preset!r}")
    service = _get_service(request)
    try:
        summary = compute_portfolio_risk(weights=weights, capital_usd=capital_usd, raw_dir=service.raw_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _to_portfolio_response(summary)


@router.post("/api/v1/portfolio/risk", response_model=PortfolioRiskResponse, tags=["portfolio"])
def post_portfolio_risk_custom(
    payload: PortfolioRiskRequest,
    request: Request,
) -> PortfolioRiskResponse:
    """Compute multi-asset EWMA portfolio VaR, correlation matrix, and stress tests for custom weights."""
    service = _get_service(request)
    try:
        summary = compute_portfolio_risk(
            weights=payload.weights,
            capital_usd=payload.capital_usd,
            raw_dir=service.raw_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _to_portfolio_response(summary)


@router.get("/api/v1/portfolio/optimize", response_model=PortfolioOptimizeResponse, tags=["portfolio"])
def get_portfolio_optimize(
    request: Request,
    method: str = Query(default="risk_parity"),
    symbols: str | None = Query(default=None),
    capital_usd: float = Query(default=10_000.0, gt=0.0),
) -> PortfolioOptimizeResponse:
    """Optimize portfolio weights via causal EWMA Risk Parity or Minimum Variance."""
    service = _get_service(request)
    if symbols:
        sym_list = [_normalize_api_symbol(s) for s in symbols.split(",") if s.strip()]
    else:
        sym_list = list(PORTFOLIO_PRESETS["all_weather"].keys())
    try:
        opt_weights = optimize_portfolio_weights(
            symbols=sym_list,
            method=method,
            raw_dir=service.raw_dir,
        )
        summary = compute_portfolio_risk(
            weights=opt_weights,
            capital_usd=capital_usd,
            raw_dir=service.raw_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PortfolioOptimizeResponse(
        method=method,
        weights=opt_weights,
        summary=_to_portfolio_response(summary),
    )


@router.get("/api/v1/monitoring/drift/{symbol}", response_model=DriftReportResponse, tags=["monitoring"])
def get_model_drift(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="15m"),
    model: str = Query(default="garch"),
    limit: int = Query(default=240, ge=40, le=1000),
) -> DriftReportResponse:
    """Evaluate Kupiec/Christoffersen calibration drift and 30-bar vs 240-bar volatility shift."""
    service = _get_service(request)
    resolved_symbol = _normalize_api_symbol(symbol)
    try:
        val_report = service.get_validation_report(symbol=resolved_symbol, timeframe=timeframe, limit=limit)
        series = service.get_recent_series(symbol=resolved_symbol, timeframe=timeframe, model_name=model, limit=limit)
    except SymbolNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    target_item = next((m for m in val_report.models if m.model == model), None)
    if target_item is None:
        raise HTTPException(status_code=404, detail=f"Model {model!r} not found for {resolved_symbol} ({timeframe}).")

    recent_rets = np.array([p.realized_return_pct / 100.0 for p in series.points], dtype=np.float64)
    assessment = assess_model_drift(
        symbol=resolved_symbol,
        timeframe=timeframe,
        model_item=target_item,
        recent_returns=recent_rets,
    )
    if assessment.status == "RETRAIN_RECOMMENDED":
        _get_alert_service(request).notify(
            symbol=assessment.symbol,
            alert_type="model_drift",
            severity="warning",
            title="Model Drift Retrain Recommended",
            message=assessment.recommendation,
            metadata={"vol_shift_ratio": assessment.vol_shift_ratio, "model": assessment.model},
        )
    return DriftReportResponse(
        symbol=assessment.symbol,
        timeframe=assessment.timeframe,
        model=assessment.model,
        status=assessment.status,
        vol_shift_ratio=assessment.vol_shift_ratio,
        kupiec_p_value=assessment.kupiec_p_value,
        christoffersen_p_value=assessment.christoffersen_p_value,
        qlike_vol=assessment.qlike_vol,
        alerts=assessment.alerts,
        recommendation=assessment.recommendation,
    )


@router.post("/api/v1/monitoring/retrain/{symbol}", response_model=RetrainJobItem, tags=["monitoring"])
def trigger_model_retrain(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="15m"),
    model: str = Query(default="all"),
) -> RetrainJobItem:
    """Trigger background walk-forward retraining and hot-reload artifacts on completion."""
    service = _get_service(request)
    manager = _get_retrain_manager(request)
    resolved_symbol = _normalize_api_symbol(symbol)
    raw_df = load_from_parquet(resolved_symbol, timeframe, raw_dir=service.raw_dir)
    if raw_df.empty:
        raise HTTPException(status_code=404, detail=f"No raw data found for {resolved_symbol} ({timeframe}).")

    rec, started = manager.trigger(
        symbol=resolved_symbol,
        timeframe=timeframe,
        model=model,
        service=service,
    )
    return RetrainJobItem(
        job_id=rec.job_id,
        symbol=rec.symbol,
        timeframe=rec.timeframe,
        model=rec.model,
        status=rec.status,
        started_at=rec.started_at,
        finished_at=rec.finished_at,
        message=rec.message,
        started=started,
    )


@router.get("/api/v1/monitoring/retrain/status", response_model=RetrainStatusResponse, tags=["monitoring"])
def get_retrain_status(request: Request) -> RetrainStatusResponse:
    """Return status of recent background retraining jobs."""
    manager = _get_retrain_manager(request)
    return RetrainStatusResponse(
        jobs=[
            RetrainJobItem(
                job_id=j.job_id,
                symbol=j.symbol,
                timeframe=j.timeframe,
                model=j.model,
                status=j.status,
                started_at=j.started_at,
                finished_at=j.finished_at,
                message=j.message,
                started=j.status == "running",
            )
            for j in manager.list_jobs()
        ]
    )


@router.get("/api/v1/term-structure/{symbol}", response_model=TermStructureResponse, tags=["risk"])
def get_volatility_term_structure(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="15m"),
    model: str = Query(default="ensemble"),
) -> TermStructureResponse:
    """Compute causal multi-horizon volatility term structure and risk cone."""
    service = _get_service(request)
    resolved_symbol = _normalize_api_symbol(symbol)
    try:
        rk = service.get_risk_report(symbol=resolved_symbol, timeframe=timeframe, model=model)
    except SymbolNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    raw_df = load_from_parquet(resolved_symbol, timeframe, raw_dir=service.raw_dir)
    if len(raw_df) < 15:
        raise HTTPException(status_code=422, detail=f"Insufficient raw bars for {resolved_symbol} ({timeframe}).")

    closes = raw_df["close"].astype(float)
    log_rets = np.log(closes / closes.shift(1)).dropna().to_numpy(dtype=np.float64)
    ts = compute_volatility_term_structure(
        symbol=resolved_symbol,
        timeframe=timeframe,
        model=model,
        current_price=rk.last_close,
        sigma_1step=rk.sigma_pred,
        realized_log_returns=log_rets,
    )
    return TermStructureResponse(
        symbol=ts.symbol,
        timeframe=ts.timeframe,
        model=ts.model,
        current_price=ts.current_price,
        long_run_bar_vol_pct=ts.long_run_bar_vol_pct,
        persistence=ts.persistence,
        term_shape=ts.term_shape,
        estimated_df=ts.estimated_df,
        points=[
            HorizonRiskPointSchema(
                horizon_bars=p.horizon_bars,
                label=p.label,
                mean_reverting_vol_pct=p.mean_reverting_vol_pct,
                naive_sqrt_vol_pct=p.naive_sqrt_vol_pct,
                var_95_pct=p.var_95_pct,
                var_99_pct=p.var_99_pct,
                cvar_95_pct=p.cvar_95_pct,
                lower_95_price=p.lower_95_price,
                upper_95_price=p.upper_95_price,
            )
            for p in ts.points
        ],
    )


@router.get("/api/v1/regime/{symbol}", response_model=RegimeResponse, tags=["risk"])
def get_market_regime(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="15m"),
    tail: int = Query(default=120, ge=20, le=500),
) -> RegimeResponse:
    """Detect strictly causal market regimes and Markov transition probabilities."""
    service = _get_service(request)
    resolved_symbol = _normalize_api_symbol(symbol)
    raw_df = load_from_parquet(resolved_symbol, timeframe, raw_dir=service.raw_dir)
    if len(raw_df) < 30:
        raise HTTPException(status_code=404, detail=f"Insufficient market data for {resolved_symbol} ({timeframe}).")

    feat_df = build_features(raw_df).dropna().reset_index(drop=True)
    if feat_df.empty:
        raise HTTPException(status_code=422, detail=f"Feature engineering produced empty table for {resolved_symbol}.")

    rep = detect_causal_regimes(
        symbol=resolved_symbol,
        timeframe=timeframe,
        feat_df=feat_df,
        tail_points=tail,
    )
    return RegimeResponse(
        symbol=rep.symbol,
        timeframe=rep.timeframe,
        current_regime=rep.current_regime,
        regime_haircut=rep.regime_haircut,
        transition_probs=rep.transition_probs,
        transition_matrix=rep.transition_matrix,
        regime_order=rep.regime_order,
        regime_counts=rep.regime_counts,
        history=[
            RegimePointSchema(
                timestamp=pt.timestamp,
                regime=pt.regime,
                rv_21=pt.rv_21,
                vol_accel=pt.vol_accel,
                drawdown_60=pt.drawdown_60,
            )
            for pt in rep.history
        ],
    )


@router.post("/api/v1/portfolio/shock", response_model=PortfolioShockResponse, tags=["portfolio"])
def post_portfolio_beta_shock(
    payload: PortfolioShockRequest,
    request: Request,
) -> PortfolioShockResponse:
    """Simulate beta-propagated portfolio loss when a driver asset suffers a hypothetical shock."""
    service = _get_service(request)
    driver = _normalize_api_symbol(payload.driver_symbol)
    norm_weights = {_normalize_api_symbol(k): v for k, v in payload.weights.items()}
    try:
        res = simulate_beta_shock(
            weights=norm_weights,
            driver_symbol=driver,
            shock_pct=payload.shock_pct,
            capital_usd=payload.capital_usd,
            raw_dir=service.raw_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return PortfolioShockResponse(
        driver_symbol=res.driver_symbol,
        driver_shock_pct=res.driver_shock_pct,
        capital_usd=res.capital_usd,
        portfolio_loss_pct=res.portfolio_loss_pct,
        portfolio_loss_usd=res.portfolio_loss_usd,
        assets=[
            BetaShockAssetItem(
                symbol=a.symbol,
                weight_pct=a.weight_pct,
                conditional_beta=a.conditional_beta,
                implied_shock_pct=a.implied_shock_pct,
                impact_usd=a.impact_usd,
            )
            for a in res.assets
        ],
    )


@router.post("/api/v1/risk/pretrade", response_model=PreTradeResponse, tags=["risk"])
def post_pretrade_guardrail(
    payload: PreTradeRequest,
    request: Request,
) -> PreTradeResponse:
    """Evaluate stop-loss hit probability and liquidation vs. VaR 99% under current market regime."""
    service = _get_service(request)
    resolved_symbol = _normalize_api_symbol(payload.symbol)
    try:
        rk = service.get_risk_report(symbol=resolved_symbol, timeframe=payload.timeframe, model=payload.model)
    except SymbolNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    raw_df = load_from_parquet(resolved_symbol, payload.timeframe, raw_dir=service.raw_dir)
    if len(raw_df) < 30:
        raise HTTPException(status_code=422, detail=f"Insufficient market data for {resolved_symbol} ({payload.timeframe}).")

    closes = raw_df["close"].astype(float)
    log_rets = np.log(closes / closes.shift(1)).dropna().to_numpy(dtype=np.float64)
    ts = compute_volatility_term_structure(
        symbol=resolved_symbol,
        timeframe=payload.timeframe,
        model=payload.model,
        current_price=rk.last_close,
        sigma_1step=rk.sigma_pred,
        realized_log_returns=log_rets,
        horizons=[(1, "+1bar"), (4, "+4bar")],
    )
    feat_df = build_features(raw_df).dropna().reset_index(drop=True)
    reg = detect_causal_regimes(symbol=resolved_symbol, timeframe=payload.timeframe, feat_df=feat_df, tail_points=30)

    var_99_1bar = rk.var_99 * 100.0
    var_99_4bar = ts.points[-1].var_99_pct if ts.points else var_99_1bar * 2.0
    pt = evaluate_pretrade_risk(
        symbol=resolved_symbol,
        timeframe=payload.timeframe,
        side=payload.side,
        notional_usd=payload.notional_usd,
        leverage=payload.leverage,
        stop_loss_pct=payload.stop_loss_pct,
        current_price=rk.last_close,
        sigma_1step=rk.sigma_pred,
        var_95_1bar_pct=rk.var_95 * 100.0,
        var_99_1bar_pct=var_99_1bar,
        var_99_4bar_pct=var_99_4bar,
        estimated_df=ts.estimated_df,
        regime=reg.current_regime,
        regime_haircut=reg.regime_haircut,
    )
    return PreTradeResponse(
        symbol=pt.symbol,
        timeframe=pt.timeframe,
        side=pt.side,
        notional_usd=pt.notional_usd,
        leverage=pt.leverage,
        stop_loss_pct=pt.stop_loss_pct,
        current_price=pt.current_price,
        stop_loss_price=pt.stop_loss_price,
        liquidation_price=pt.liquidation_price,
        liquidation_distance_pct=pt.liquidation_distance_pct,
        var_95_1bar_pct=pt.var_95_1bar_pct,
        var_99_1bar_pct=pt.var_99_1bar_pct,
        var_99_4bar_pct=pt.var_99_4bar_pct,
        sl_hit_prob_1bar_pct=pt.sl_hit_prob_1bar_pct,
        sl_hit_prob_4bar_pct=pt.sl_hit_prob_4bar_pct,
        regime=pt.regime,
        regime_haircut=pt.regime_haircut,
        max_safe_leverage=pt.max_safe_leverage,
        status=pt.status,
        warnings=pt.warnings,
        recommendation=pt.recommendation,
    )


@router.get("/api/v1/report/export/{symbol}", tags=["risk"])
def export_risk_brief_markdown(
    symbol: str,
    request: Request,
    timeframe: str = Query(default="15m"),
    model: str = Query(default="ensemble"),
) -> PlainTextResponse:
    """Export an institutional Markdown Risk Brief combining Forecast, Term Structure, Regime & RAG."""
    service = _get_service(request)
    resolved_symbol = _normalize_api_symbol(symbol)
    try:
        rk = service.get_risk_report(symbol=resolved_symbol, timeframe=timeframe, model=model)
    except SymbolNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InsufficientHistoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    raw_df = load_from_parquet(resolved_symbol, timeframe, raw_dir=service.raw_dir)
    if len(raw_df) < 30:
        raise HTTPException(status_code=422, detail=f"Insufficient market data for {resolved_symbol} ({timeframe}).")

    closes = raw_df["close"].astype(float)
    log_rets = np.log(closes / closes.shift(1)).dropna().to_numpy(dtype=np.float64)
    ts = compute_volatility_term_structure(
        symbol=resolved_symbol,
        timeframe=timeframe,
        model=model,
        current_price=rk.last_close,
        sigma_1step=rk.sigma_pred,
        realized_log_returns=log_rets,
    )
    feat_df = build_features(raw_df).dropna().reset_index(drop=True)
    reg = detect_causal_regimes(symbol=resolved_symbol, timeframe=timeframe, feat_df=feat_df, tail_points=60)

    rag_summary = "Unavailable"
    try:
        analogs = find_top_historical_analogs(feat_df=feat_df, top_k=5)
        news_items = _get_news_store(request).retrieve_relevant_news(symbol=resolved_symbol, top_k=4)
        brief = RiskCopilot().explain_risk(
            symbol=resolved_symbol,
            timeframe=timeframe,
            model=model,
            sigma_pred_pct=rk.sigma_pred * 100.0,
            var_95_pct=rk.var_95 * 100.0,
            analogs=analogs,
            news_items=news_items,
        )
        rag_summary = f"{brief.risk_level} — {brief.summary} ({brief.actionable_guidance})"
    except Exception:
        pass

    lines = [
        f"# ChronoRisk Institutional Risk Brief — {resolved_symbol} ({timeframe})",
        "",
        f"- **Generated:** {rk.as_of_timestamp.isoformat()}",
        f"- **Model:** `{model}` | **Last Close:** `{rk.last_close:,.4f}`",
        f"- **1-Step Vol:** `{rk.sigma_pred * 100.0:.3f}%` (Annualized: `{rk.annualized_volatility * 100.0:.1f}%`)",
        f"- **VaR 95% / VaR 99%:** `{rk.var_95 * 100.0:.2f}%` / `{rk.var_99 * 100.0:.2f}%`",
        f"- **95% Price Envelope:** `[{rk.expected_low_95:,.4f}, {rk.expected_high_95:,.4f}]`",
        f"- **Market Regime:** `{reg.current_regime}` (Leverage Haircut: `{reg.regime_haircut:.2f}x` | P(Stress)={reg.transition_probs.get('STRESS', 0.0) * 100:.1f}%, P(Crisis)={reg.transition_probs.get('CRISIS', 0.0) * 100:.1f}%)",
        "",
        f"## Volatility Term Structure ({ts.term_shape}, phi={ts.persistence:.3f}, Student-t df={ts.estimated_df:.1f})",
        "",
        "| Horizon | Mean-Rev Vol | Naive sqrt(h) | VaR 95% | VaR 99% | 95% Price Band |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for p in ts.points:
        lines.append(
            f"| {p.label} | {p.mean_reverting_vol_pct:.2f}% | {p.naive_sqrt_vol_pct:.2f}% | "
            f"{p.var_95_pct:.2f}% | {p.var_99_pct:.2f}% | [{p.lower_95_price:,.2f}, {p.upper_95_price:,.2f}] |"
        )
    lines.extend([
        "",
        "## RAG Risk Copilot Synthesis",
        "",
        rag_summary,
        "",
    ])

    safe_sym = resolved_symbol.replace("/", "_")
    return PlainTextResponse(
        content="\n".join(lines),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="chronorisk_brief_{safe_sym}_{timeframe}.md"'},
    )
