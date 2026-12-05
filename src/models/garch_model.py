"""GJR-GARCH(1,1) conditional volatility model using arch."""

from __future__ import annotations

import numpy as np
from arch import arch_model

from src.models.base import ModelPrediction, VolatilityModel

_MIN_SIGMA = 1e-6


class GARCHVolatilityModel(VolatilityModel):
    """GJR-GARCH(1,1) with Student-t innovations and causal out-of-sample filtering."""

    def __init__(self, p: int = 1, o: int = 1, q: int = 1, dist: str = "t") -> None:
        """Initialize GARCH model orders and innovation distribution."""
        self.p = p
        self.o = o
        self.q = q
        self.dist = dist
        self.name = "garch"
        self._scale = 100.0
        self._mu_scaled = 0.0
        self._omega = 0.05
        self._alpha = 0.05
        self._gamma = 0.05
        self._beta = 0.85
        self._init_var_scaled = 1.0

    def fit(self, returns_train: np.ndarray) -> GARCHVolatilityModel:
        """Fit GJR-GARCH parameters strictly on training log-returns."""
        raw_r = np.asarray(returns_train, dtype=np.float64)
        train_std = max(float(np.std(raw_r, ddof=1)), 1e-6)
        self._scale = float(np.clip(10.0 / train_std, 10.0, 10000.0))

        scaled_r = raw_r * self._scale
        am = arch_model(
            scaled_r,
            mean="Constant",
            vol="GARCH",
            p=self.p,
            o=self.o,
            q=self.q,
            dist=self.dist,
            rescale=False,
        )
        res = am.fit(disp="off", show_warning=False)
        params = res.params

        self._mu_scaled = float(params.get("mu", 0.0))
        self._omega = max(float(params.get("omega", 0.05)), 1e-8)
        self._alpha = max(float(params.get("alpha[1]", 0.05)), 0.0)
        self._gamma = float(params.get("gamma[1]", 0.0))
        self._beta = max(float(params.get("beta[1]", 0.85)), 0.0)
        self._init_var_scaled = max(float(np.var(scaled_r, ddof=1)), 1e-4)
        return self

    def predict(self, returns_history: np.ndarray, target_indices: np.ndarray) -> ModelPrediction:
        """Filter conditional variance causally along ``returns_history`` using frozen train params.

        Input shape: ``returns_history (T,)``, ``target_indices (N_test,)``.
        Output shape: ``ModelPrediction(mu=(N_test,), sigma=(N_test,))``.
        """
        scaled_r = np.asarray(returns_history, dtype=np.float64) * self._scale
        n_bars = len(scaled_r)
        cond_vol_scaled = np.empty(n_bars, dtype=np.float64)

        var_t = self._init_var_scaled
        for t in range(n_bars):
            eps_t = float(scaled_r[t]) - self._mu_scaled
            asym = self._gamma if eps_t < 0.0 else 0.0
            next_var = (
                self._omega
                + (self._alpha + asym) * (eps_t**2)
                + self._beta * var_t
            )
            var_t = max(next_var, 1e-6)
            cond_vol_scaled[t] = np.sqrt(var_t)

        idx = np.asarray(target_indices, dtype=np.int64)
        mu_pred = np.full(len(idx), self._mu_scaled / self._scale, dtype=np.float64)
        sigma_pred = np.maximum(cond_vol_scaled[idx] / self._scale, _MIN_SIGMA)
        return ModelPrediction(mu=mu_pred, sigma=sigma_pred)
