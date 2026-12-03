"""Purged walk-forward time series splitting and train-only feature scaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.preprocessing import RobustScaler, StandardScaler


@dataclass(frozen=True)
class FoldSplit:
    """Index arrays for a single purged walk-forward fold."""

    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


class PurgedWalkForwardSplit:
    """Chronological walk-forward splitter with purge gaps between train, val, and test."""

    def __init__(
        self,
        n_splits: int = 5,
        horizon: int = 1,
        gap: int | None = None,
        max_train_size: int | None = None,
        test_size: int | None = None,
        val_ratio: float = 0.15,
    ) -> None:
        """Initialize the purged walk-forward splitter.

        Args:
            n_splits: Number of chronological folds.
            horizon: Prediction horizon in bars (must be >= 1).
            gap: Purge gap in bars between splits; defaults to ``horizon`` and must satisfy
                ``gap >= horizon``.
            max_train_size: Optional rolling window cap on training fold length.
            test_size: Optional fixed test fold length.
            val_ratio: Fraction of pre-test history allocated to validation.
        """
        if n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        resolved_gap = horizon if gap is None else gap
        if resolved_gap < horizon:
            raise ValueError(f"gap ({resolved_gap}) must be >= horizon ({horizon}) to prevent leakage.")
        if not (0.0 < val_ratio < 0.5):
            raise ValueError("val_ratio must be strictly between 0 and 0.5")

        self.n_splits = n_splits
        self.horizon = horizon
        self.gap = resolved_gap
        self.max_train_size = max_train_size
        self.test_size = test_size
        self.val_ratio = val_ratio

    def split(self, n_samples: int) -> list[FoldSplit]:
        """Generate chronologically ordered ``FoldSplit`` objects for ``n_samples`` rows.

        Input shape: ``n_samples`` integer length of supervised dataset.
        Output shape: list of ``n_splits`` ``FoldSplit`` instances.
        """
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")

        resolved_test_size = (
            self.test_size
            if self.test_size is not None
            else max(1, n_samples // (self.n_splits + 2))
        )
        if resolved_test_size < 1:
            raise ValueError("test_size must be >= 1")

        folds: list[FoldSplit] = []
        for fold_idx in range(self.n_splits):
            test_end = n_samples - (self.n_splits - 1 - fold_idx) * resolved_test_size
            test_start = test_end - resolved_test_size
            val_end = test_start - self.gap

            if val_end <= self.gap + 2:
                raise ValueError(
                    f"Insufficient samples ({n_samples}) for fold {fold_idx} with "
                    f"n_splits={self.n_splits}, test_size={resolved_test_size}, gap={self.gap}."
                )

            ref_window = (
                min(val_end, self.max_train_size)
                if self.max_train_size is not None
                else val_end
            )
            val_size = max(1, int(round(ref_window * self.val_ratio)))
            val_start = val_end - val_size
            train_end = val_start - self.gap
            train_start = (
                max(0, train_end - self.max_train_size)
                if self.max_train_size is not None
                else 0
            )

            if train_end - train_start < 1:
                raise ValueError(
                    f"Empty training set on fold {fold_idx} (n_samples={n_samples}, gap={self.gap})."
                )

            folds.append(
                FoldSplit(
                    fold=fold_idx,
                    train_idx=np.arange(train_start, train_end, dtype=np.int64),
                    val_idx=np.arange(val_start, val_end, dtype=np.int64),
                    test_idx=np.arange(test_start, test_end, dtype=np.int64),
                )
            )

        return folds


def scale_fold(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    scaler_type: Literal["standard", "robust"] = "standard",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler | RobustScaler]:
    """Fit a feature scaler strictly on ``X_train`` and transform train, val, and test folds.

    Input shape: ``X_train (N_tr, F)``, ``X_val (N_val, F)``, ``X_test (N_te, F)``.
    Output shape: ``(X_train_scaled, X_val_scaled, X_test_scaled, fitted_scaler)``.
    """
    if scaler_type == "standard":
        scaler: StandardScaler | RobustScaler = StandardScaler()
    elif scaler_type == "robust":
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unsupported scaler_type: {scaler_type!r}")

    X_train_s = scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
    X_val_s = scaler.transform(np.asarray(X_val, dtype=np.float64))
    X_test_s = scaler.transform(np.asarray(X_test, dtype=np.float64))
    return X_train_s, X_val_s, X_test_s, scaler
