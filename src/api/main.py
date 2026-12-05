"""FastAPI application entrypoint with lifespan model loading and live feed setup."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routers.risk import router as risk_router
from src.api.services.live_feed import LiveMarketFeed
from src.api.services.risk_service import RiskService


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load trained risk model artifacts and initialize live market feed once on startup."""
    service = RiskService()
    service.load_artifacts()
    app.state.risk_service = service
    app.state.live_feed = LiveMarketFeed(raw_dir=service.raw_dir)
    yield


app = FastAPI(
    title="ChronoRisk API",
    version="0.1.0",
    description="Multi-asset volatility forecasting, VaR/CVaR, and live 15m breach monitoring.",
    lifespan=lifespan,
)
app.include_router(risk_router)
