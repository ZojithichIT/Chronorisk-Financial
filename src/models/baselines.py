"""Statistical naive baselines (Rolling Historical Volatility and RiskMetrics EWMA)."""

from __future__ import annotations

import numpy as np

from src.models.base import ModelPrediction, VolatilityModel

_MIN_SIGMA = 1e-6


class RollingVolatilityBaseline(VolatilityModel):
    """Causal rolling historical volatility baseline with zero-mean return forecast."""

    def __init__(self, window: int = 21) -> None:
        """Initialize rolling baseline with lookback window ``window``."""
        if window < 2:
            raise ValueError("window must be >= 2")
        self.window = window
        self.name = f"rolling_{window}"
        self._fallback_sigma = _MIN_SIGMA

    def fit(self, returns_train: np.ndarray) -> RollingVolatilityBaseline:
        """Estimate fallback volatility from training returns."""
        clean = np.asarray(returns_train, dtype=np.float64)
        self._fallback_sigma = max(float(np.std(clean, ddof=1)), _MIN_SIGMA)
        return self

    def predict(self, returns_history: np.ndarray, target_indices: np.ndarray) -> ModelPrediction:
        """Forecast volatility at ``target_indices`` using causal rolling std of ``returns_history``.

        Input shape: ``returns_history (T,)``, ``target_indices (N_test,)``.
        Output shape: ``ModelPrediction(mu=(N_test,), sigma=(N_test,))``.
        """
        rets = np.asarray(returns_history, dtype=np.float64)
        sigmas = np.empty(len(target_indices), dtype=np.float64)
        for i, idx in enumerate(target_indices):
            start = max(0, int(idx) - self.window + 1)
            slice_r = rets[start : int(idx) + 1]
            if len(slice_r) >= 2:
                sigmas[i] = max(float(np.std(slice_r, ddof=1)), _MIN_SIGMA)
            else:
                sigmas[i] = self._fallback_sigma
        return ModelPrediction(mu=np.zeros(len(target_indices), dtype=np.float64), sigma=sigmas)


class EWMAVolatilityBaseline(VolatilityModel):
    """RiskMetrics causal EWMA volatility baseline (default ``lambda = 0.94``)."""

    def __init__(self, lam: float = 0.94) -> None:
        """Initialize EWMA baseline with decay factor ``lam`` in ``(0, 1)``."""
        if not (0.0 < lam < 1.0):
            raise ValueError("lam must be in (0, 1)")
        self.lam = lam
        self.name = f"ewma_{lam:.2f}"
        self._init_var = _MIN_SIGMA**2

    def fit(self, returns_train: np.ndarray) -> EWMAVolatilityBaseline:
        """Initialize baseline variance from training returns."""
        clean = np.asarray(returns_train, dtype=np.float64)
        self._init_var = max(float(np.var(clean, ddof=1)), _MIN_SIGMA**2)
        return self

    def predict(self, returns_history: np.ndarray, target_indices: np.ndarray) -> ModelPrediction:
        """Forecast volatility at ``target_indices`` via causal EWMA variance recursion.

        Input shape: ``returns_history (T,)``, ``target_indices (N_test,)``.
        Output shape: ``ModelPrediction(mu=(N_test,), sigma=(N_test,))``.
        """
        rets = np.asarray(returns_history, dtype=np.float64)
        ewma_sigma = np.empty(len(rets), dtype=np.float64)
        var_t = self._init_var
        for t, r_t in enumerate(rets):
            var_t = self.lam * var_t + (1.0 - self.lam) * (float(r_t) ** 2)
            ewma_sigma[t] = max(float(np.sqrt(max(var_t, 0.0))), _MIN_SIGMA)

        sigmas = ewma_sigma[np.asarray(target_indices, dtype=np.int64)]
        return ModelPrediction(mu=np.zeros(len(target_indices), dtype=np.float64), sigma=sigmas)
