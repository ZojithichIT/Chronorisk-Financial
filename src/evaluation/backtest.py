"""Volatility-targeted position sizing and transaction-cost-aware backtest engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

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


@dataclass(frozen=True)
class CrashWindow:
    """Detected peak-to-trough historical crash episode for interactive replay."""

    label: str
    start_idx: int
    trough_idx: int
    end_idx: int
    benchmark_mdd_pct: float
    strategy_mdd_pct: float
    mdd_saved_pct: float


def _window_mdd_pct(equity_slice: np.ndarray) -> float:
    if len(equity_slice) < 2:
        return 0.0
    peaks = np.maximum.accumulate(equity_slice)
    dd = (equity_slice / np.maximum(peaks, 1e-12)) - 1.0
    return float(abs(np.min(dd)) * 100.0)


def detect_top_crash_windows(
    benchmark_equity: np.ndarray,
    strategy_equity: np.ndarray,
    timestamps: Sequence[datetime],
    top_k: int = 3,
    pad_bars: int = 10,
) -> list[CrashWindow]:
    """Identify up to ``top_k`` non-overlapping worst benchmark drawdown episodes."""
    bench = np.asarray(benchmark_equity, dtype=np.float64)
    strat = np.asarray(strategy_equity, dtype=np.float64)
    n_obs = len(bench)
    if n_obs < 10 or len(strat) != n_obs or len(timestamps) != n_obs:
        return []

    peaks = np.maximum.accumulate(bench)
    dd = (bench / np.maximum(peaks, 1e-12)) - 1.0
    used = np.zeros(n_obs, dtype=bool)
    windows: list[CrashWindow] = []

    for rank in range(1, max(int(top_k), 1) + 1):
        masked_dd = np.where(used, 0.0, dd)
        trough_idx = int(np.argmin(masked_dd))
        if masked_dd[trough_idx] > -0.01:
            break

        peak_idx = trough_idx
        while peak_idx > 0 and dd[peak_idx] < -1e-6 and not used[peak_idx - 1]:
            peak_idx -= 1

        end_idx = trough_idx
        while end_idx < n_obs - 1 and dd[end_idx] < -1e-6 and not used[end_idx + 1] and (end_idx - trough_idx) < pad_bars * 2:
            end_idx += 1

        start_pad = max(0, peak_idx - min(4, pad_bars))
        end_pad = min(n_obs - 1, max(end_idx, trough_idx + min(6, pad_bars)))
        while start_pad < trough_idx and used[start_pad]:
            start_pad += 1
        while end_pad > trough_idx and used[end_pad]:
            end_pad -= 1

        used[start_pad : end_pad + 1] = True
        b_mdd = _window_mdd_pct(bench[start_pad : end_pad + 1])
        s_mdd = _window_mdd_pct(strat[start_pad : end_pad + 1])
        ts_trough = timestamps[trough_idx]
        ts_str = ts_trough.strftime("%m-%d") if hasattr(ts_trough, "strftime") else str(ts_trough)[:10]

        windows.append(
            CrashWindow(
                label=f"Crash #{rank} ({ts_str} · -{b_mdd:.1f}%)",
                start_idx=start_pad,
                trough_idx=trough_idx,
                end_idx=end_pad,
                benchmark_mdd_pct=round(b_mdd, 2),
                strategy_mdd_pct=round(s_mdd, 2),
                mdd_saved_pct=round(b_mdd - s_mdd, 2),
            )
        )

    return windows
