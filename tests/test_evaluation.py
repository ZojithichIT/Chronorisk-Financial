"""Unit tests for Phase 3 purged splitting, VaR/CVaR/Kupiec metrics, and backtesting."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.backtest import BacktestConfig, run_volatility_target_backtest
from src.evaluation.risk_metrics import (
    compute_cvar,
    compute_max_drawdown,
    compute_parametric_var,
    compute_sharpe_ratio,
    kupiec_pof_test,
    qlike,
)
from src.evaluation.splitter import PurgedWalkForwardSplit, scale_fold


def test_purged_walk_forward_enforces_gap_and_rolling_window() -> None:
    with pytest.raises(ValueError):
        PurgedWalkForwardSplit(n_splits=3, horizon=5, gap=2)

    splitter = PurgedWalkForwardSplit(n_splits=4, horizon=2, gap=3, max_train_size=50, test_size=20)
    folds = splitter.split(n_samples=200)

    assert len(folds) == 4
    for fold in folds:
        assert len(fold.train_idx) <= 50
        assert int(fold.val_idx[0] - fold.train_idx[-1]) == 4
        assert int(fold.test_idx[0] - fold.val_idx[-1]) == 4
        assert fold.train_idx[-1] < fold.val_idx[0] < fold.test_idx[0]


def test_scale_fold_fits_only_on_train() -> None:
    rng = np.random.default_rng(7)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(100, 4))
    X_val = rng.normal(loc=50.0, scale=10.0, size=(20, 4))
    X_test = rng.normal(loc=100.0, scale=20.0, size=(20, 4))

    X_tr_s, X_va_s, X_te_s, _ = scale_fold(X_train, X_val, X_test, scaler_type="standard")

    assert np.allclose(X_tr_s.mean(axis=0), 0.0, atol=1e-12)
    assert np.all(X_te_s.mean(axis=0) > 50.0)
    assert np.all(X_va_s.mean(axis=0) > 20.0)


def test_var_cvar_and_kupiec_pof() -> None:
    mu = np.zeros(100)
    sigma = np.full(100, 0.02)
    var_95 = compute_parametric_var(mu, sigma, alpha=0.95)
    assert np.allclose(var_95, 1.6448536 * 0.02, atol=1e-5)

    # Exact 5% breach rate -> LR_POF == 0, p_value == 1.0 -> passed=True
    returns_exact = np.full(100, 0.005)
    returns_exact[:5] = -0.05
    res_pass = kupiec_pof_test(returns_exact, var_95, alpha=0.95)
    assert res_pass.n_breaches == 5
    assert res_pass.lr_pof == pytest.approx(0.0, abs=1e-9)
    assert res_pass.passed

    cvar_val = compute_cvar(returns_exact, var_95, mu_pred=mu, sigma_pred=sigma, alpha=0.95)
    assert cvar_val == pytest.approx(0.05)

    # 40% breaches on 95% VaR -> strongly rejected
    returns_bad = returns_exact.copy()
    returns_bad[:40] = -0.05
    res_fail = kupiec_pof_test(returns_bad, var_95, alpha=0.95)
    assert not res_fail.passed


def test_mdd_sharpe_qlike_and_backtest_fees() -> None:
    rets = np.array([0.10, -0.20, 0.05, 0.05])
    # Equity curve: 1.0 -> 1.1 -> 0.88 -> 0.924 -> 0.9702 => MDD = (1.1 - 0.88)/1.1 = 0.2
    assert compute_max_drawdown(rets) == pytest.approx(0.20)
    assert compute_sharpe_ratio(rets, annualization_factor=252.0) == pytest.approx(0.0, abs=1e-12)
    assert compute_sharpe_ratio(np.array([0.02, 0.01, 0.03, 0.02]), annualization_factor=252.0) > 0.0
    assert qlike(np.array([0.02, 0.03]), np.array([0.02, 0.03])) == pytest.approx(0.0)

    log_rets = np.zeros(10)
    sigma_pred = np.full(10, 0.01)
    cfg = BacktestConfig(target_annual_vol=0.15, max_leverage=1.0, fee_rate=0.001, annualization_factor=365.0)
    bt = run_volatility_target_backtest(log_rets, sigma_pred, config=cfg)

    # First bar incurs entry fee; subsequent bars with constant weight incur zero fee
    assert bt.strategy_net_returns[0] < 0.0
    assert np.allclose(bt.strategy_net_returns[1:], 0.0)
