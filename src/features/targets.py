"""Forward horizon target construction and supervised dataset assembly."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features.engineering import FeatureConfig, build_features, get_feature_columns
from src.features.stationarity import compute_log_returns
from src.utils.logging import get_logger

logger = get_logger(__name__)

_MIN_VOL_FLOOR = 1e-6


def build_targets(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Attach forward return and realized volatility targets for a forecast horizon ``h``.

    Input shape: ``(T, C)`` DataFrame containing ``close`` (and optionally ``log_return``).
    Output shape: ``(T, C + 2)`` DataFrame with ``target_return`` and ``target_volatility``
    (``NaN`` on the final ``horizon`` rows).
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    out = df.copy()
    log_ret = (
        out["log_return"].astype("float64")
        if "log_return" in out.columns
        else compute_log_returns(out["close"])
    )

    forward_returns = [log_ret.shift(-step) for step in range(1, horizon + 1)]
    fwd_df = pd.concat(forward_returns, axis=1)

    out["target_return"] = fwd_df.sum(axis=1, skipna=False)
    mean_sq_ret = (fwd_df**2).mean(axis=1, skipna=False)
    out["target_volatility"] = np.sqrt(mean_sq_ret).clip(lower=_MIN_VOL_FLOOR)
    return out


def build_supervised_dataset(
    df: pd.DataFrame,
    horizon: int = 1,
    config: FeatureConfig | None = None,
    save_path: Path | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Create a clean, leakage-free supervised dataset ready for walk-forward splitting.

    Input shape: ``(T, 7)`` canonical OHLCV DataFrame.
    Output shape: ``((T', 7 + F + 2), feature_cols)`` tuple with warmup NaNs and the final
    ``horizon`` rows removed.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    featured = build_features(df, config=config)
    with_targets = build_targets(featured, horizon=horizon)
    feature_cols = get_feature_columns(with_targets)

    # Explicitly drop the final `horizon` rows where future targets do not exist.
    trimmed = with_targets.iloc[:-horizon].copy() if len(with_targets) > horizon else with_targets.iloc[0:0].copy()

    required_cols = feature_cols + ["target_return", "target_volatility"]
    trimmed = trimmed.replace([np.inf, -np.inf], np.nan)
    clean_df = trimmed.dropna(subset=required_cols).reset_index(drop=True)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = save_path.with_suffix(".parquet.tmp")
        clean_df.to_parquet(tmp_path, index=False)
        tmp_path.replace(save_path)
        logger.info("Saved %d supervised rows (%d features) to %s.", len(clean_df), len(feature_cols), save_path)

    return clean_df, feature_cols
