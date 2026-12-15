"""Causal time-series pattern retriever (Time-Series RAG) for volatility regime analogs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

_EPS = 1e-8

RAG_FEATURE_NAMES: tuple[str, ...] = (
    "rag_mean_future_vol",
    "rag_p95_downside",
    "rag_max_vol",
    "rag_similarity_score",
)

STATE_COLS: tuple[str, ...] = (
    "log_return",
    "rv_4",
    "rv_16",
    "rv_21",
    "ewma_vol",
    "ema_20_dist_pct",
    "rsi_14",
    "volume_zscore_21",
    "drawdown_63",
    "downside_vol_21",
)


@dataclass(frozen=True)
class HistoricalAnalog:
    """Single historical market regime analog retrieved via cosine similarity."""

    timestamp: pd.Timestamp
    similarity: float
    next_return_pct: float
    next_vol_pct: float
    regime_label: str


def extract_state_matrix(
    df: pd.DataFrame,
    state_cols: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Extract numeric market-state matrix using available causal feature columns."""
    candidates = tuple(state_cols) if state_cols is not None else STATE_COLS
    cols = [col for col in candidates if col in df.columns]
    if not cols:
        raise ValueError("None of the requested RAG state columns exist in DataFrame.")
    mat = df[cols].to_numpy(dtype=np.float64)
    return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0), cols


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.maximum(norms, _EPS)).astype(np.float32)


_ANALOG_CACHE: dict[tuple[str, str, int, int], list[HistoricalAnalog]] = {}


def _aggregate_neighbors(
    sims: np.ndarray,
    bank_vol: np.ndarray,
    bank_ret: np.ndarray,
    top_k: int,
) -> np.ndarray:
    """Compute [mean_future_vol, p95_downside, max_vol, similarity_score] for a 1D similarity vector."""
    n_avail = len(sims)
    k = min(top_k, n_avail)
    if k <= 0:
        return np.zeros(4, dtype=np.float64)

    top_idx = np.argpartition(sims, -k)[-k:]
    top_sims = np.clip(sims[top_idx], 0.0, 1.0)
    weights = top_sims + _EPS
    weights /= weights.sum()

    vols = bank_vol[top_idx]
    rets = bank_ret[top_idx]
    mean_vol = float(np.sum(weights * vols))
    p95_downside = float(np.percentile(np.maximum(-rets, 0.0), 95))
    max_vol = float(np.max(vols))
    mean_sim = float(np.mean(top_sims))
    return np.array([mean_vol, p95_downside, max_vol, mean_sim], dtype=np.float64)


class CausalPatternRetriever:
    """Retrieves Top-K strictly past market states to engineer causal volatility features."""

    def __init__(
        self,
        top_k: int = 20,
        horizon: int = 1,
        min_history: int = 40,
        max_bank_size: int = 3000,
    ) -> None:
        self.top_k = top_k
        self.horizon = horizon
        self.min_history = min_history
        self.max_bank_size = max_bank_size
        self._scaler = StandardScaler()
        self._bank_norm: np.ndarray | None = None
        self._bank_vol: np.ndarray | None = None
        self._bank_ret: np.ndarray | None = None
        self._fallback_vec: np.ndarray = np.zeros(4, dtype=np.float64)

    def fit(
        self,
        X_train_state: np.ndarray,
        y_vol_train: np.ndarray,
        y_ret_train: np.ndarray,
    ) -> CausalPatternRetriever:
        """Fit state scaler and capped float32 memory bank strictly on training data."""
        X_tr = np.nan_to_num(np.asarray(X_train_state, dtype=np.float64), nan=0.0)
        y_v = np.asarray(y_vol_train, dtype=np.float64)
        y_r = np.asarray(y_ret_train, dtype=np.float64)

        X_scaled = self._scaler.fit_transform(X_tr)
        if len(X_scaled) > self.max_bank_size:
            X_scaled = X_scaled[-self.max_bank_size :]
            y_v = y_v[-self.max_bank_size :]
            y_r = y_r[-self.max_bank_size :]

        self._bank_norm = _l2_normalize_rows(X_scaled)
        self._bank_vol = y_v.astype(np.float32)
        self._bank_ret = y_r.astype(np.float32)

        p95_down = float(np.percentile(np.maximum(-y_r, 0.0), 95)) if len(y_r) > 0 else 0.0
        self._fallback_vec = np.array(
            [
                float(np.mean(y_v)) if len(y_v) > 0 else 0.0,
                p95_down,
                float(np.max(y_v)) if len(y_v) > 0 else 0.0,
                0.5,
            ],
            dtype=np.float64,
        )
        return self

    def transform_train_causal(self, X_train_state: np.ndarray) -> np.ndarray:
        """Compute strictly causal RAG features within training fold (only indices <= t - horizon)."""
        if self._bank_norm is None or self._bank_vol is None or self._bank_ret is None:
            raise RuntimeError("CausalPatternRetriever must be fitted before transform_train_causal().")

        n_rows = len(X_train_state)
        out = np.zeros((n_rows, len(RAG_FEATURE_NAMES)), dtype=np.float64)

        X_scaled = self._scaler.transform(np.nan_to_num(np.asarray(X_train_state, dtype=np.float64), nan=0.0))
        q_norm = _l2_normalize_rows(X_scaled)
        offset = max(0, n_rows - len(self._bank_norm))

        for t in range(n_rows):
            bank_cutoff = (t - offset) - self.horizon + 1
            if bank_cutoff < self.min_history:
                out[t] = self._fallback_vec if t == 0 else np.array(
                    [
                        float(self._fallback_vec[0]),
                        float(self._fallback_vec[1]),
                        float(self._fallback_vec[2]),
                        0.5,
                    ],
                    dtype=np.float64,
                )
                continue

            sims = q_norm[t] @ self._bank_norm[:bank_cutoff].T
            out[t] = _aggregate_neighbors(
                sims=sims,
                bank_vol=self._bank_vol[:bank_cutoff],
                bank_ret=self._bank_ret[:bank_cutoff],
                top_k=self.top_k,
            )

        return out

    def transform(self, X_eval_state: np.ndarray) -> np.ndarray:
        """Retrieve Top-K training analogs for evaluation or live inference rows."""
        if self._bank_norm is None or self._bank_vol is None or self._bank_ret is None:
            raise RuntimeError("CausalPatternRetriever must be fitted before transform().")
        if len(X_eval_state) == 0:
            return np.empty((0, len(RAG_FEATURE_NAMES)), dtype=np.float64)

        X_scaled = self._scaler.transform(np.nan_to_num(np.asarray(X_eval_state, dtype=np.float64), nan=0.0))
        q_norm = _l2_normalize_rows(X_scaled)
        sim_matrix = q_norm @ self._bank_norm.T

        out = np.empty((len(X_eval_state), len(RAG_FEATURE_NAMES)), dtype=np.float64)
        for i in range(len(X_eval_state)):
            out[i] = _aggregate_neighbors(
                sims=sim_matrix[i],
                bank_vol=self._bank_vol,
                bank_ret=self._bank_ret,
                top_k=self.top_k,
            )
        return out


def find_top_historical_analogs(
    df_feat: pd.DataFrame,
    horizon: int = 1,
    top_k: int = 3,
    min_history: int = 60,
    max_bank_size: int = 3000,
    cache_key: tuple[str, str] | None = None,
) -> list[HistoricalAnalog]:
    """Return Top-K strictly past market analogs matching the latest closed bar state."""
    if len(df_feat) <= min_history + horizon:
        return []

    latest_ts_ns = int(pd.Timestamp(df_feat["timestamp"].iloc[-1]).value)
    if cache_key is not None:
        full_key = (cache_key[0], cache_key[1], latest_ts_ns, top_k)
        cached = _ANALOG_CACHE.get(full_key)
        if cached is not None:
            return cached

    mat, _ = extract_state_matrix(df_feat)
    if "rv_4" in df_feat.columns and "rv_21" in df_feat.columns:
        rv4 = df_feat["rv_4"].to_numpy(dtype=np.float64)
        rv21 = np.maximum(df_feat["rv_21"].to_numpy(dtype=np.float64), 1e-6)
        vol_accel = np.clip(np.nan_to_num(rv4 / rv21, nan=1.0), 0.2, 5.0)[:, None]
        mat = np.hstack([mat, vol_accel])

    n_total = len(df_feat)
    bank_end = n_total - horizon - 1
    if bank_end < min_history:
        return []

    bank_start = max(0, bank_end - max_bank_size)
    scaler = StandardScaler()
    bank_scaled = scaler.fit_transform(mat[bank_start:bank_end])
    query_scaled = scaler.transform(mat[-1:])

    bank_norm = _l2_normalize_rows(bank_scaled)
    query_norm = _l2_normalize_rows(query_scaled)[0]
    raw_sims = bank_norm @ query_norm
    age_bars = np.arange(len(raw_sims) - 1, -1, -1, dtype=np.float64)
    recency_boost = 0.08 * np.exp(-age_bars / 500.0)
    sims = np.clip(raw_sims + recency_boost, 0.0, 1.0)

    k = min(top_k, len(sims))
    top_local = np.argsort(sims)[::-1][:k]

    log_ret = df_feat["log_return"].to_numpy(dtype=np.float64)
    med_vol = float(np.nanmedian(np.abs(log_ret[bank_start:bank_end])))

    analogs: list[HistoricalAnalog] = []
    for local_idx in top_local:
        idx = bank_start + int(local_idx)
        fwd_rets = log_ret[idx + 1 : idx + 1 + horizon]
        next_ret = float(np.sum(fwd_rets))
        next_vol = float(np.sqrt(np.mean(fwd_rets**2)))
        if next_vol > 1.5 * med_vol:
            regime = "High Volatility"
        elif next_ret < -med_vol:
            regime = "Downside Shock"
        elif next_ret > med_vol:
            regime = "Upside Expansion"
        else:
            regime = "Range / Calm"

        analogs.append(
            HistoricalAnalog(
                timestamp=pd.Timestamp(df_feat["timestamp"].iloc[idx]),
                similarity=round(float(np.clip(sims[local_idx], 0.0, 1.0)), 4),
                next_return_pct=round(next_ret * 100.0, 3),
                next_vol_pct=round(next_vol * 100.0, 3),
                regime_label=regime,
            )
        )

    if cache_key is not None:
        if len(_ANALOG_CACHE) > 256:
            _ANALOG_CACHE.clear()
        _ANALOG_CACHE[(cache_key[0], cache_key[1], latest_ts_ns, top_k)] = analogs
    return analogs
