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
    last_close: float
    mu_pred: float
    sigma_pred: float
    annualized_volatility: float
    expected_low_95: float
    expected_high_95: float


class RiskReportResponse(BaseModel):
    """Comprehensive risk metrics, position sizing, and intraday breach status."""

    symbol: str
    timeframe: str
    model: str
    as_of_timestamp: datetime
    last_close: float
    sigma_pred: float
    annualized_volatility: float
    expected_low_95: float
    expected_high_95: float
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    target_weight: float
    intraday_return: float | None = None
    intraday_var_95_breach: bool | None = None
    intraday_var_99_breach: bool | None = None


class SeriesPoint(BaseModel):
    """Single historical bar with OHLC prices, causal model forecast, and breach flag."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    ema_20: float
    rsi_14: float
    realized_return_pct: float
    realized_vol_pct: float
    pred_vol_pct: float
    var_95_pct: float
    expected_low_95: float
    expected_high_95: float
    var_95_breach: bool


class PredictionSeriesResponse(BaseModel):
    """Recent causal prediction series for charting."""

    symbol: str
    timeframe: str
    model: str
    points: list[SeriesPoint]


class ModelComparisonItem(BaseModel):
    """Single model row in the multi-model comparison response."""

    model: str
    as_of_timestamp: datetime
    last_close: float
    pred_vol_daily_pct: float
    pred_vol_annual_pct: float
    expected_low_95: float
    expected_high_95: float
    var_95_pct: float
    var_95_usd: float
    var_99_pct: float
    var_99_usd: float
    target_weight_pct: float
    recommended_position_usd: float


class AllModelsForecastResponse(BaseModel):
    """Side-by-side next-horizon forecast across all loaded models for a symbol."""

    symbol: str
    timeframe: str
    capital_usd: float
    models: list[ModelComparisonItem]


class LiveTickResponse(BaseModel):
    """Real-time live bar snapshot with next-horizon forecast and breach status."""

    symbol: str
    timeframe: str
    model: str
    feed_status: str
    server_time_utc: datetime
    bar_open_time: datetime
    next_bar_close_time: datetime
    seconds_to_bar_close: int
    last_closed_price: float
    live_price: float
    live_bar_return_pct: float
    pred_vol_pct: float
    annualized_volatility_pct: float
    expected_low_95: float
    expected_high_95: float
    var_95_pct: float
    var_95_usd: float
    var_99_pct: float
    var_99_usd: float
    target_weight_pct: float
    recommended_position_usd: float
    live_var_95_breach: bool
    live_var_99_breach: bool


class ModelValidationItem(BaseModel):
    """Out-of-sample reliability and backtest scorecard for a single model."""

    model: str
    n_obs: int
    rmse_vol: float
    mae_vol: float
    qlike_vol: float
    band_95_hit_rate_pct: float
    var_95_breach_pct: float
    var_95_breaches: int
    kupiec_lr: float
    kupiec_p_value: float
    kupiec_passed: bool
    christoffersen_p_value: float = 1.0
    student_t_var_95_pct: float = 0.0
    es_z2_stat: float = 0.0
    es_ratio: float = 0.0
    es_passed: bool = True
    reliability_grade: str
    strategy_mdd_pct: float
    benchmark_mdd_pct: float


class ValidationReportResponse(BaseModel):
    """Stationarity, technical indicator state, and model reliability validation report."""

    symbol: str
    timeframe: str
    adf_p_value: float
    is_stationary: bool
    latest_ema_20: float
    latest_rsi_14: float
    rsi_regime: str
    models: list[ModelValidationItem]


class HistoricalAnalogItem(BaseModel):
    """Single historical market regime analog retrieved by Time-Series RAG."""

    timestamp: datetime
    similarity: float
    next_return_pct: float
    next_vol_pct: float
    regime_label: str


class RAGAnalogsResponse(BaseModel):
    """Top-K historical market analogs matching the latest closed bar."""

    symbol: str
    timeframe: str
    as_of_timestamp: datetime
    analogs: list[HistoricalAnalogItem]


class NewsItem(BaseModel):
    """Timestamped financial news headline retrieved by News RAG."""

    title: str
    source: str
    url: str
    published_utc: datetime
    sentiment_score: float
    event_risk_score: float
    relevance_score: float


class RAGExplainResponse(BaseModel):
    """Grounded Risk Copilot briefing combining quant, historical analog, and news RAG."""

    symbol: str
    timeframe: str
    model: str
    capital_usd: float
    risk_level: str
    headline_sentiment: float
    macro_event_risk: float
    analog_consensus_pct: float = 0.0
    event_haircut_pct: float = 0.0
    summary: str
    drivers: list[str]
    actionable_guidance: str
    analogs: list[HistoricalAnalogItem]
    news_items: list[NewsItem]


class PortfolioRiskRequest(BaseModel):
    """Custom portfolio weights and capital for multi-asset risk calculation."""

    weights: dict[str, float]
    capital_usd: float = Field(default=10_000.0, gt=0.0)


class PortfolioAssetContribution(BaseModel):
    """Per-asset allocation and marginal risk contribution."""

    symbol: str
    weight_pct: float
    daily_vol_pct: float
    standalone_var_95_usd: float
    risk_contribution_pct: float


class StressScenarioItem(BaseModel):
    """Simulated portfolio loss under a shock scenario."""

    name: str
    loss_pct: float
    loss_usd: float


class PortfolioRiskResponse(BaseModel):
    """Complete multi-asset portfolio VaR, correlation matrix, and stress-test report."""

    capital_usd: float
    n_obs: int
    estimated_df: float
    portfolio_daily_vol_pct: float
    portfolio_annual_vol_pct: float
    gaussian_var_95_pct: float
    gaussian_var_95_usd: float
    student_t_var_95_pct: float
    student_t_var_95_usd: float
    standalone_var_sum_usd: float
    diversification_benefit_usd: float
    diversification_benefit_pct: float
    symbols: list[str]
    correlation_matrix: list[list[float]]
    contributions: list[PortfolioAssetContribution]
    stress_tests: list[StressScenarioItem]
    short_term_avg_corr: float = 0.0
    baseline_avg_corr: float = 0.0
    contagion_status: str = "NORMAL"


class DriftReportResponse(BaseModel):
    """Model calibration and volatility-regime drift monitoring response."""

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


class BacktestPoint(BaseModel):
    """Single bar of volatility-targeted strategy vs. Buy & Hold equity and drawdown."""

    timestamp: datetime
    strategy_equity: float
    benchmark_equity: float
    position_weight_pct: float
    strategy_drawdown_pct: float
    benchmark_drawdown_pct: float


class CrashWindowItem(BaseModel):
    """Detected historical drawdown crash episode for replay zooming."""

    label: str
    start_idx: int
    trough_idx: int
    end_idx: int
    start_time: datetime
    end_time: datetime
    benchmark_mdd_pct: float
    strategy_mdd_pct: float
    mdd_saved_pct: float


class BacktestReportResponse(BaseModel):
    """Volatility-targeted position sizing backtest report and equity curve."""

    symbol: str
    timeframe: str
    model: str
    n_obs: int
    target_annual_vol_pct: float
    max_leverage: float
    fee_bps: float
    strategy_sharpe: float
    benchmark_sharpe: float
    strategy_sortino: float
    strategy_mdd_pct: float
    benchmark_mdd_pct: float
    mdd_reduction_pct: float
    strategy_total_return_pct: float
    benchmark_total_return_pct: float
    annualized_turnover_pct: float
    rebalance_threshold_pct: float = 10.0
    aci_multiplier: float | None = None
    ensemble_weights: dict[str, float] | None = None
    crash_windows: list[CrashWindowItem] = Field(default_factory=list)
    points: list[BacktestPoint]


class RetrainJobItem(BaseModel):
    """Status of a background walk-forward model retraining job."""

    job_id: str
    symbol: str
    timeframe: str
    model: str
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    message: str
    started: bool = True


class RetrainStatusResponse(BaseModel):
    """Recent background retraining jobs."""

    jobs: list[RetrainJobItem]


class PortfolioOptimizeResponse(BaseModel):
    """Optimized multi-asset portfolio weights and resulting risk summary."""

    method: str
    weights: dict[str, float]
    summary: PortfolioRiskResponse


class HorizonRiskPointSchema(BaseModel):
    """Multi-horizon risk projection point."""

    horizon_bars: int
    label: str
    mean_reverting_vol_pct: float
    naive_sqrt_vol_pct: float
    var_95_pct: float
    var_99_pct: float
    cvar_95_pct: float
    lower_95_price: float
    upper_95_price: float


class TermStructureResponse(BaseModel):
    """Mean-reverting volatility term structure and risk cone."""

    symbol: str
    timeframe: str
    model: str
    current_price: float
    long_run_bar_vol_pct: float
    persistence: float
    term_shape: str
    estimated_df: float
    points: list[HorizonRiskPointSchema]


class RegimePointSchema(BaseModel):
    """Single historical bar annotated with causal market regime."""

    timestamp: datetime
    regime: str
    rv_21: float
    vol_accel: float
    drawdown_60: float


class RegimeResponse(BaseModel):
    """Causal market regime classification and Markov transition matrix."""

    symbol: str
    timeframe: str
    current_regime: str
    regime_haircut: float
    transition_probs: dict[str, float]
    transition_matrix: list[list[float]]
    regime_order: list[str]
    regime_counts: dict[str, int]
    history: list[RegimePointSchema]


class PortfolioShockRequest(BaseModel):
    """What-if conditional beta shock simulation request."""

    weights: dict[str, float] = Field(..., description="Asset symbol to weight mapping")
    driver_symbol: str = Field(default="BTC/USDT", description="Asset receiving the initial shock")
    shock_pct: float = Field(default=-15.0, ge=-95.0, le=200.0, description="Driver shock in percent")
    capital_usd: float = Field(default=10_000.0, gt=0.0)


class BetaShockAssetItem(BaseModel):
    """Conditional beta shock impact for a single asset."""

    symbol: str
    weight_pct: float
    conditional_beta: float
    implied_shock_pct: float
    impact_usd: float


class PortfolioShockResponse(BaseModel):
    """Beta-propagated portfolio stress test response."""

    driver_symbol: str
    driver_shock_pct: float
    capital_usd: float
    portfolio_loss_pct: float
    portfolio_loss_usd: float
    assets: list[BetaShockAssetItem]


class PreTradeRequest(BaseModel):
    """Pre-trade risk guardrail request for a proposed position."""

    symbol: str
    timeframe: str = Field(default="15m")
    model: str = Field(default="ensemble")
    side: str = Field(default="LONG")
    notional_usd: float = Field(default=1_000.0, gt=0.0)
    leverage: float = Field(default=3.0, ge=0.1, le=100.0)
    stop_loss_pct: float = Field(default=2.0, ge=0.05, le=95.0)


class PreTradeResponse(BaseModel):
    """Pre-trade risk guardrail evaluation response."""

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
