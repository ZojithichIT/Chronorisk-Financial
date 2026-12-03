"""FastAPI application entrypoint with lifespan model loading."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routers.risk import router as risk_router
from src.api.services.risk_service import RiskService


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load trained risk model artifacts once on startup."""
    service = RiskService()
    service.load_artifacts()
    app.state.risk_service = service
    yield


app = FastAPI(
    title="ChronoRisk API",
    version="0.1.0",
    description="Multi-asset volatility forecasting, VaR/CVaR, and intraday breach monitoring.",
    lifespan=lifespan,
)
app.include_router(risk_router)
