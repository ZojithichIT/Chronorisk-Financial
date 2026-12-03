"""LightGBM volatility and return forecasting model."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from src.models.base import ModelPrediction, VolatilityModel

_MIN_SIGMA = 1e-6


class LightGBMVolatilityModel(VolatilityModel):
    """Gradient boosted trees predicting log-volatility and expected log-return."""

    def __init__(
        self,
        seed: int = 42,
        n_estimators: int = 400,
        learning_rate: float = 0.03,
        num_leaves: int = 31,
        min_child_samples: int = 20,
    ) -> None:
        """Initialize LightGBM hyperparameters."""
        self.seed = seed
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.name = "lightgbm"
        self.vol_model: lgb.LGBMRegressor | None = None
        self.ret_model: lgb.LGBMRegressor | None = None

    def _build_regressor(self) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.seed,
            n_jobs=1,
            verbosity=-1,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_ret_train: np.ndarray,
        y_vol_train: np.ndarray,
        X_val: np.ndarray,
        y_ret_val: np.ndarray,
        y_vol_val: np.ndarray,
    ) -> LightGBMVolatilityModel:
        """Fit LightGBM regressors with early stopping strictly on the validation fold."""
        log_vol_train = np.log(np.maximum(np.asarray(y_vol_train, dtype=np.float64), _MIN_SIGMA))
        log_vol_val = np.log(np.maximum(np.asarray(y_vol_val, dtype=np.float64), _MIN_SIGMA))

        self.vol_model = self._build_regressor()
        self.vol_model.fit(
            X_train,
            log_vol_train,
            eval_set=[(X_val, log_vol_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )

        self.ret_model = self._build_regressor()
        self.ret_model.fit(
            X_train,
            np.asarray(y_ret_train, dtype=np.float64),
            eval_set=[(X_val, np.asarray(y_ret_val, dtype=np.float64))],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        return self

    def predict(self, X_test: np.ndarray) -> ModelPrediction:
        """Predict mean return and positive volatility on scaled feature matrix ``X_test``.

        Input shape: ``X_test (N_test, F)``.
        Output shape: ``ModelPrediction(mu=(N_test,), sigma=(N_test,))``.
        """
        if self.vol_model is None or self.ret_model is None:
            raise RuntimeError("LightGBMVolatilityModel must be fitted before calling predict().")

        X = np.asarray(X_test, dtype=np.float64)
        log_sigma = self.vol_model.predict(X)
        sigma = np.maximum(np.exp(log_sigma), _MIN_SIGMA)
        mu = self.ret_model.predict(X)
        return ModelPrediction(mu=np.asarray(mu, dtype=np.float64), sigma=np.asarray(sigma, dtype=np.float64))
