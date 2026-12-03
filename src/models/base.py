"""Base prediction container and abstract interface for volatility models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelPrediction:
    """Container for 1D mean return and positive volatility forecasts."""

    mu: np.ndarray
    sigma: np.ndarray


class VolatilityModel(ABC):
    """Abstract base class for ChronoRisk volatility forecasting models."""

    name: str = "base"

    @abstractmethod
    def predict(self, *args: object, **kwargs: object) -> ModelPrediction:
        """Return ``ModelPrediction(mu, sigma)`` with strictly positive ``sigma``."""
