"""LightGBM volatility and return forecasting model with validation variance calibration."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from src.models.base import ModelPrediction, VolatilityModel

_MIN_SIGMA = 1e-6


class LightGBMVolatilityModel(VolatilityModel):
    """Gradient boosted trees predicting calibrated volatility and bounded log-return."""

    def __init__(
        self,
        seed: int = 42,
        n_estimators: int = 500,
        learning_rate: float = 0.025,
        num_leaves: int = 15,
        min_child_samples: int = 40,
        max_depth: int = 5,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
    ) -> None:
        """Initialize LightGBM hyperparameters."""
        self.seed = seed
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.max_depth = max_depth
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.name = "lightgbm"
        self.vol_model: lgb.LGBMRegressor | None = None
        self.ret_model: lgb.LGBMRegressor | None = None
        self._vol_scale: float = 1.0
        self._train_sigma: float = 0.01

    def _build_regressor(self, objective: str = "regression") -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            objective=objective,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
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
        """Fit LightGBM regressors with early stopping and variance calibration strictly on validation."""
        y_ret_tr = np.asarray(y_ret_train, dtype=np.float64)
        y_ret_va = np.asarray(y_ret_val, dtype=np.float64)
        self._train_sigma = max(float(np.std(y_ret_tr, ddof=1)), _MIN_SIGMA)

        log_vol_train = np.log(np.maximum(np.asarray(y_vol_train, dtype=np.float64), _MIN_SIGMA))
        log_vol_val = np.log(np.maximum(np.asarray(y_vol_val, dtype=np.float64), _MIN_SIGMA))

        self.vol_model = self._build_regressor(objective="huber")
        self.vol_model.fit(
            X_train,
            log_vol_train,
            eval_X=X_val,
            eval_y=log_vol_val,
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )

        # Calibrate Jensen's inequality bias (E[log|r|] < log(sigma)) strictly on validation fold
        raw_sigma_val = np.maximum(np.exp(self.vol_model.predict(X_val)), _MIN_SIGMA)
        ratio_sq = (y_ret_va**2) / (raw_sigma_val**2)
        raw_scale = float(np.sqrt(np.mean(ratio_sq)))
        if not np.isfinite(raw_scale):
            raw_scale = float(np.std(y_ret_va, ddof=1) / max(float(np.mean(raw_sigma_val)), _MIN_SIGMA))
        self._vol_scale = float(np.clip(raw_scale, 0.5, 6.0))

        self.ret_model = self._build_regressor(objective="regression")
        self.ret_model.fit(
            X_train,
            y_ret_tr,
            eval_X=X_val,
            eval_y=y_ret_va,
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        return self

    def predict(self, X_test: np.ndarray) -> ModelPrediction:
        """Predict bounded mean return and calibrated volatility on scaled ``X_test``.

        Input shape: ``X_test (N_test, F)``.
        Output shape: ``ModelPrediction(mu=(N_test,), sigma=(N_test,))``.
        """
        if self.vol_model is None or self.ret_model is None:
            raise RuntimeError("LightGBMVolatilityModel must be fitted before calling predict().")

        X = np.asarray(X_test, dtype=np.float64)
        log_sigma = self.vol_model.predict(X)
        sigma = np.maximum(np.exp(log_sigma) * self._vol_scale, _MIN_SIGMA)
        raw_mu = np.asarray(self.ret_model.predict(X), dtype=np.float64)
        mu = np.clip(raw_mu, -0.5 * self._train_sigma, 0.5 * self._train_sigma)
        return ModelPrediction(mu=mu, sigma=np.asarray(sigma, dtype=np.float64))
