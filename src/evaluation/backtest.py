"""Volatility-targeted position sizing and transaction-cost-aware backtest engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.evaluation.risk_metrics import (
    compute_max_drawdown,
    compute_sharpe_ratio,
    compute_sortino_ratio,
)


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for volatility-adjusted position sizing backtest."""

    target_annual_vol: float = 0.15
    max_leverage: float = 1.5
    fee_rate: float = 0.001
    annualization_factor: float = 365.0
    rebalance_threshold: float = 0.0


@dataclass(frozen=True)
class BacktestResult:
    """Outputs and risk-adjusted performance metrics of a backtest simulation."""

    weights: np.ndarray
    strategy_net_returns: np.ndarray
    benchmark_returns: np.ndarray
    strategy_equity: np.ndarray
    benchmark_equity: np.ndarray
    strategy_sharpe: float
    benchmark_sharpe: float
    strategy_sortino: float
    strategy_mdd: float
    benchmark_mdd: float
    annualized_turnover: float


def compute_vol_target_weights(
    predicted_sigma: np.ndarray,
    target_annual_vol: float = 0.15,
    max_leverage: float = 1.5,
    annualization_factor: float = 365.0,
) -> np.ndarray:
    """Compute volatility-targeted position weights clipped to ``[0, max_leverage]``.

    Input shape: ``(T,)`` per-bar volatility forecasts ``predicted_sigma``.
    Output shape: ``(T,)`` position weights.
    """
    sigma_bar_target = target_annual_vol / np.sqrt(annualization_factor)
    sigma = np.maximum(np.asarray(predicted_sigma, dtype=np.float64), 1e-8)
    raw_weights = sigma_bar_target / sigma
    return np.clip(raw_weights, 0.0, max_leverage)


def run_volatility_target_backtest(
    realized_log_returns: np.ndarray,
    predicted_sigma: np.ndarray,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Simulate a volatility-targeted strategy with turnover transaction costs vs. Buy & Hold.

    Input shape: ``(T,)`` realized forward log-returns and ``(T,)`` volatility forecasts.
    Output shape: ``BacktestResult`` dataclass.
    """
    cfg = config or BacktestConfig()
    log_rets = np.asarray(realized_log_returns, dtype=np.float64)
    sigma_pred = np.asarray(predicted_sigma, dtype=np.float64)
    if len(log_rets) != len(sigma_pred):
        raise ValueError("realized_log_returns and predicted_sigma must have equal length.")
    if len(log_rets) == 0:
        raise ValueError("Cannot backtest an empty series.")

    target_weights = compute_vol_target_weights(
        predicted_sigma=sigma_pred,
        target_annual_vol=cfg.target_annual_vol,
        max_leverage=cfg.max_leverage,
        annualization_factor=cfg.annualization_factor,
    )

    if cfg.rebalance_threshold > 0.0:
        held = np.empty_like(target_weights)
        held[0] = target_weights[0]
        for idx in range(1, len(target_weights)):
            if abs(target_weights[idx] - held[idx - 1]) >= cfg.rebalance_threshold:
                held[idx] = target_weights[idx]
            else:
                held[idx] = held[idx - 1]
        weights = held
    else:
        weights = target_weights

    simple_asset_returns = np.expm1(log_rets)
    prev_weights = np.concatenate(([0.0], weights[:-1]))
    turnover = np.abs(weights - prev_weights)
    tx_costs = cfg.fee_rate * turnover

    strategy_net = weights * simple_asset_returns - tx_costs
    strategy_equity = np.cumprod(1.0 + strategy_net)
    benchmark_equity = np.cumprod(1.0 + simple_asset_returns)

    return BacktestResult(
        weights=weights,
        strategy_net_returns=strategy_net,
        benchmark_returns=simple_asset_returns,
        strategy_equity=strategy_equity,
        benchmark_equity=benchmark_equity,
        strategy_sharpe=compute_sharpe_ratio(strategy_net, annualization_factor=cfg.annualization_factor),
        benchmark_sharpe=compute_sharpe_ratio(simple_asset_returns, annualization_factor=cfg.annualization_factor),
        strategy_sortino=compute_sortino_ratio(strategy_net, annualization_factor=cfg.annualization_factor),
        strategy_mdd=compute_max_drawdown(strategy_net),
        benchmark_mdd=compute_max_drawdown(simple_asset_returns),
        annualized_turnover=float(np.mean(turnover) * cfg.annualization_factor),
    )
