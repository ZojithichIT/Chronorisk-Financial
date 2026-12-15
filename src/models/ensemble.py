"""Causal inverse-QLIKE volatility ensemble with adaptive VaR breach feedback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EnsembleConfig:
    """Configuration for causal volatility ensemble and adaptive VaR scaling."""

    window: int = 60
    temperature: float = 2.0
    min_weight: float = 0.05
    qlike_half_life: float = 15.0
    aci_eta: float = 0.15
    target_breach_rate: float = 0.05
    shock_z_threshold: float = 2.5
    shock_boost: float = 0.08
    max_multiplier: float = 2.20
    min_multiplier: float = 0.55
    var_z: float = 1.6448536269514722


@dataclass(frozen=True)
class EnsembleOutput:
    """Combined causal volatility forecast, dynamic weights, and adaptive multipliers."""

    mu: np.ndarray
    sigma: np.ndarray
    weights_history: dict[str, np.ndarray]
    latest_weights: dict[str, float]
    adaptive_multipliers: np.ndarray


def combine_causal_volatility_ensemble(
    realized_log_returns: np.ndarray,
    model_mu: dict[str, np.ndarray],
    model_sigma: dict[str, np.ndarray],
    config: EnsembleConfig | None = None,
) -> EnsembleOutput:
    """Combine member forecasts using strictly causal rolling QLIKE weights and adaptive VaR scaling.

    At index ``t`` (which forecasts bar ``t + 1``), weights depend only on realized returns
    ``r[1 : t + 1]`` paired with past predictions ``sigma[0 : t]``, and the adaptive multiplier
    updates only from whether bar ``t`` breached bar ``t - 1``'s ensemble 95% VaR.
    """
    if not model_mu or not model_sigma or set(model_mu.keys()) != set(model_sigma.keys()):
        raise ValueError("model_mu and model_sigma must be non-empty dicts with matching model keys.")

    cfg = config or EnsembleConfig()
    returns = np.asarray(realized_log_returns, dtype=np.float64)
    n_obs = len(returns)
    if n_obs == 0:
        raise ValueError("realized_log_returns must not be empty.")

    names = list(model_mu.keys())
    n_models = len(names)
    mu_mat = np.vstack([np.asarray(model_mu[m], dtype=np.float64) for m in names])
    sig_mat = np.vstack([np.maximum(np.asarray(model_sigma[m], dtype=np.float64), 1e-8) for m in names])

    if mu_mat.shape != (n_models, n_obs) or sig_mat.shape != (n_models, n_obs):
        raise ValueError("All member mu and sigma arrays must match realized_log_returns length.")

    mu_ens = np.zeros(n_obs, dtype=np.float64)
    sigma_ens = np.zeros(n_obs, dtype=np.float64)
    weights_mat = np.zeros((n_models, n_obs), dtype=np.float64)
    multipliers = np.ones(n_obs, dtype=np.float64)

    uniform_w = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    eff_min_w = min(cfg.min_weight, 1.0 / n_models)
    mult = 1.0

    for t in range(n_obs):
        if t < 10:
            w = uniform_w.copy()
        else:
            start = max(0, t - cfg.window)
            realized_var = np.maximum(returns[start + 1 : t + 1] ** 2, 1e-12)
            pred_var = np.maximum(sig_mat[:, start:t] ** 2, 1e-12)
            ratio = realized_var[None, :] / pred_var
            win_len = len(realized_var)
            ages = np.arange(win_len - 1, -1, -1, dtype=np.float64)
            decay_w = np.exp(-np.log(2.0) * ages / max(cfg.qlike_half_life, 1.0))
            decay_w /= float(np.sum(decay_w))
            ql = np.sum((ratio - np.log(ratio) - 1.0) * decay_w[None, :], axis=1)
            ql = np.nan_to_num(ql, nan=1e6, posinf=1e6, neginf=1e6)
            min_ql = float(np.min(ql))
            raw_w = np.exp(-cfg.temperature * (ql - min_ql))
            w_sum = float(np.sum(raw_w))
            w = raw_w / w_sum if w_sum > 0.0 else uniform_w.copy()
            if eff_min_w > 0.0:
                w = np.maximum(w, eff_min_w)
                w = w / float(np.sum(w))

        if t >= 1:
            prev_var95 = -mu_ens[t - 1] + cfg.var_z * sigma_ens[t - 1]
            breached = 1.0 if returns[t] < -prev_var95 else 0.0
            shock = abs(returns[t] - mu_ens[t - 1]) > cfg.shock_z_threshold * sigma_ens[t - 1]
            step_adj = cfg.aci_eta * (breached - cfg.target_breach_rate)
            if shock and breached == 0.0:
                step_adj += cfg.shock_boost
            mult = float(
                np.clip(
                    mult * np.exp(step_adj),
                    cfg.min_multiplier,
                    cfg.max_multiplier,
                )
            )

        weights_mat[:, t] = w
        multipliers[t] = mult
        mu_ens[t] = float(np.dot(w, mu_mat[:, t]))
        sigma_ens[t] = max(mult * float(np.dot(w, sig_mat[:, t])), 1e-6)

    weights_history = {name: weights_mat[idx] for idx, name in enumerate(names)}
    latest_weights = {name: round(float(weights_mat[idx, -1]), 4) for idx, name in enumerate(names)}

    return EnsembleOutput(
        mu=mu_ens,
        sigma=sigma_ens,
        weights_history=weights_history,
        latest_weights=latest_weights,
        adaptive_multipliers=multipliers,
    )
