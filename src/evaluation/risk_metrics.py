"""Statistical forecast errors, VaR/CVaR tail-risk metrics, Kupiec POF test, and portfolio ratios."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, kurtosis, norm, t as student_t

_EPS = 1e-12


@dataclass(frozen=True)
class KupiecResult:
    """Result of Kupiec Proportion of Failures (POF) VaR backtest."""

    confidence_level: float
    expected_rate: float
    empirical_rate: float
    n_obs: int
    n_breaches: int
    lr_pof: float
    p_value: float
    passed: bool


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error between 1D arrays.

    Input shape: ``(T,)`` true and predicted arrays. Output shape: scalar float.
    """
    err = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(err**2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error between 1D arrays.

    Input shape: ``(T,)`` true and predicted arrays. Output shape: scalar float.
    """
    err = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(err)))


def qlike(realized_vol: np.ndarray, predicted_vol: np.ndarray) -> float:
    """Compute Quasi-Likelihood (QLIKE) loss for volatility forecasts.

    Input shape: ``(T,)`` positive realized and predicted volatility arrays.
    Output shape: scalar float (lower is better).
    """
    rv2 = np.maximum(np.asarray(realized_vol, dtype=np.float64), 1e-8) ** 2
    pv2 = np.maximum(np.asarray(predicted_vol, dtype=np.float64), 1e-8) ** 2
    ratio = rv2 / pv2
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute fraction of observations with matching return sign.

    Input shape: ``(T,)`` true and predicted return arrays. Output shape: scalar float in ``[0, 1]``.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.sign(yt) == np.sign(yp)))


def compute_parametric_var(
    mu_pred: np.ndarray,
    sigma_pred: np.ndarray,
    alpha: float = 0.95,
) -> np.ndarray:
    """Compute positive-loss parametric Normal VaR at confidence level ``alpha``.

    Input shape: ``(T,)`` mean and volatility forecast arrays.
    Output shape: ``(T,)`` positive loss VaR array.
    """
    if not (0.5 < alpha < 1.0):
        raise ValueError("alpha must be in (0.5, 1.0)")
    z_left = float(norm.ppf(1.0 - alpha))
    mu = np.asarray(mu_pred, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma_pred, dtype=np.float64), _EPS)
    return -(mu + z_left * sigma)


def compute_filtered_historical_var(
    std_residuals_train: np.ndarray,
    mu_pred: np.ndarray,
    sigma_pred: np.ndarray,
    alpha: float = 0.95,
) -> np.ndarray:
    """Compute positive-loss Filtered Historical Simulation VaR using train standardized residuals.

    Input shape: ``std_residuals_train (N_tr,)``, ``mu_pred (T,)``, ``sigma_pred (T,)``.
    Output shape: ``(T,)`` positive loss VaR array.
    """
    if not (0.5 < alpha < 1.0):
        raise ValueError("alpha must be in (0.5, 1.0)")
    q_left = float(np.quantile(np.asarray(std_residuals_train, dtype=np.float64), 1.0 - alpha))
    mu = np.asarray(mu_pred, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma_pred, dtype=np.float64), _EPS)
    return -(mu + q_left * sigma)


def compute_cvar(
    realized_returns: np.ndarray,
    var_forecast: np.ndarray,
    mu_pred: np.ndarray | None = None,
    sigma_pred: np.ndarray | None = None,
    alpha: float = 0.95,
) -> float:
    """Compute empirical Conditional VaR (Expected Shortfall) over VaR breaches.

    Input shape: ``(T,)`` realized returns and positive-loss VaR forecasts.
    Output shape: scalar positive expected tail loss.
    """
    ret = np.asarray(realized_returns, dtype=np.float64)
    var = np.asarray(var_forecast, dtype=np.float64)
    breaches = ret < -var
    if np.any(breaches):
        return float(-np.mean(ret[breaches]))

    if mu_pred is not None and sigma_pred is not None:
        z_left = float(norm.ppf(1.0 - alpha))
        tail_factor = float(norm.pdf(z_left) / (1.0 - alpha))
        mu = np.asarray(mu_pred, dtype=np.float64)
        sigma = np.maximum(np.asarray(sigma_pred, dtype=np.float64), _EPS)
        return float(np.mean(-mu + sigma * tail_factor))

    return float(np.mean(var))


def kupiec_pof_test(
    realized_returns: np.ndarray,
    var_forecast: np.ndarray,
    alpha: float = 0.95,
    significance: float = 0.05,
) -> KupiecResult:
    """Run Kupiec Proportion of Failures (POF) likelihood-ratio test on VaR breaches.

    Input shape: ``(T,)`` realized returns and positive-loss VaR forecasts.
    Output shape: ``KupiecResult`` dataclass.
    """
    ret = np.asarray(realized_returns, dtype=np.float64)
    var = np.asarray(var_forecast, dtype=np.float64)
    n_obs = len(ret)
    if n_obs == 0:
        raise ValueError("realized_returns cannot be empty")

    n_breaches = int(np.sum(ret < -var))
    expected_rate = 1.0 - alpha
    empirical_rate = n_breaches / n_obs

    log_l0 = (n_obs - n_breaches) * np.log(1.0 - expected_rate) + n_breaches * np.log(expected_rate)
    if n_breaches == 0:
        log_l1 = n_obs * np.log(1.0)
    elif n_breaches == n_obs:
        log_l1 = n_obs * np.log(1.0)
    else:
        log_l1 = (n_obs - n_breaches) * np.log(1.0 - empirical_rate) + n_breaches * np.log(empirical_rate)

    lr_pof = float(max(0.0, -2.0 * (log_l0 - log_l1)))
    p_value = float(1.0 - chi2.cdf(lr_pof, df=1))
    return KupiecResult(
        confidence_level=alpha,
        expected_rate=expected_rate,
        empirical_rate=empirical_rate,
        n_obs=n_obs,
        n_breaches=n_breaches,
        lr_pof=lr_pof,
        p_value=p_value,
        passed=bool(p_value >= significance),
    )


def compute_max_drawdown(simple_returns: np.ndarray) -> float:
    """Compute Maximum Drawdown (positive fraction in ``[0, 1]``) from simple returns.

    Input shape: ``(T,)`` simple period returns. Output shape: scalar float.
    """
    rets = np.asarray(simple_returns, dtype=np.float64)
    if len(rets) == 0:
        return 0.0
    equity = np.cumprod(1.0 + rets)
    equity_with_init = np.concatenate(([1.0], equity))
    running_peak = np.maximum.accumulate(equity_with_init)
    drawdowns = (running_peak - equity_with_init) / np.maximum(running_peak, _EPS)
    return float(np.max(drawdowns))


def compute_sharpe_ratio(
    simple_returns: np.ndarray,
    annualization_factor: float = 252.0,
    risk_free_rate_annual: float = 0.0,
) -> float:
    """Compute annualized Sharpe Ratio from simple period returns.

    Input shape: ``(T,)`` simple period returns. Output shape: scalar float.
    """
    rets = np.asarray(simple_returns, dtype=np.float64)
    if len(rets) < 2:
        return 0.0
    rf_bar = risk_free_rate_annual / annualization_factor
    excess = rets - rf_bar
    std = float(np.std(excess, ddof=1))
    if std <= _EPS:
        return 0.0
    return float((np.mean(excess) / std) * np.sqrt(annualization_factor))


def compute_sortino_ratio(
    simple_returns: np.ndarray,
    annualization_factor: float = 252.0,
    risk_free_rate_annual: float = 0.0,
) -> float:
    """Compute annualized Sortino Ratio from simple period returns.

    Input shape: ``(T,)`` simple period returns. Output shape: scalar float.
    """
    rets = np.asarray(simple_returns, dtype=np.float64)
    if len(rets) < 2:
        return 0.0
    rf_bar = risk_free_rate_annual / annualization_factor
    excess = rets - rf_bar
    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    if downside_dev <= _EPS:
        return 0.0
    return float((np.mean(excess) / downside_dev) * np.sqrt(annualization_factor))


@dataclass(frozen=True)
class ChristoffersenResult:
    """Result of Christoffersen Independence Test for clustered VaR breaches."""

    n00: int
    n01: int
    n10: int
    n11: int
    lr_ind: float
    p_value: float
    passed: bool


def estimate_student_t_df(
    returns: np.ndarray,
    min_df: float = 3.5,
    max_df: float = 30.0,
) -> float:
    """Estimate Student-t degrees of freedom from excess kurtosis (fat-tail calibration)."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) < 10:
        return max_df
    ex_kurt = float(kurtosis(r, fisher=True, bias=False))
    if not np.isfinite(ex_kurt):
        return max_df
    df = 4.0 + 6.0 / max(ex_kurt, 0.2)
    return float(np.clip(df, min_df, max_df))


def compute_student_t_var(
    mu_pred: np.ndarray,
    sigma_pred: np.ndarray,
    df: float = 5.0,
    alpha: float = 0.95,
) -> np.ndarray:
    """Compute variance-normalized Student-t VaR (positive loss fraction)."""
    mu = np.asarray(mu_pred, dtype=np.float64)
    sigma = np.asarray(sigma_pred, dtype=np.float64)
    eff_df = max(float(df), 2.5)
    scale_norm = float(np.sqrt((eff_df - 2.0) / eff_df))
    z_t = abs(float(student_t.ppf(1.0 - alpha, df=eff_df))) * scale_norm
    return np.maximum(-(mu - z_t * sigma), _EPS)


def christoffersen_independence_test(
    realized_returns: np.ndarray,
    var_forecast: np.ndarray,
    significance: float = 0.05,
) -> ChristoffersenResult:
    """Test whether VaR breaches occur independently over time (no volatility clustering)."""
    ret = np.asarray(realized_returns, dtype=np.float64)
    var = np.asarray(var_forecast, dtype=np.float64)
    if len(ret) < 2:
        return ChristoffersenResult(0, 0, 0, 0, 0.0, 1.0, True)

    hits = (ret < -var).astype(np.int64)
    prev_h, curr_h = hits[:-1], hits[1:]
    n00 = int(np.sum((prev_h == 0) & (curr_h == 0)))
    n01 = int(np.sum((prev_h == 0) & (curr_h == 1)))
    n10 = int(np.sum((prev_h == 1) & (curr_h == 0)))
    n11 = int(np.sum((prev_h == 1) & (curr_h == 1)))

    total = n00 + n01 + n10 + n11
    if total == 0 or (n01 + n11) == 0 or (n00 + n10) == 0:
        return ChristoffersenResult(n00, n01, n10, n11, 0.0, 1.0, True)

    def _safe_ll(k: int, n: int, p: float) -> float:
        if n <= 0:
            return 0.0
        ll = 0.0
        if k > 0:
            ll += k * float(np.log(max(p, _EPS)))
        if n - k > 0:
            ll += (n - k) * float(np.log(max(1.0 - p, _EPS)))
        return ll

    pi_all = (n01 + n11) / total
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)

    log_l0 = _safe_ll(n01 + n11, total, pi_all)
    log_l1 = _safe_ll(n01, n00 + n01, pi0) + _safe_ll(n11, n10 + n11, pi1)

    lr_ind = float(max(0.0, -2.0 * (log_l0 - log_l1)))
    p_val = float(1.0 - chi2.cdf(lr_ind, df=1))
    return ChristoffersenResult(
        n00=n00,
        n01=n01,
        n10=n10,
        n11=n11,
        lr_ind=lr_ind,
        p_value=p_val,
        passed=bool(p_val >= significance),
    )


@dataclass(frozen=True)
class ESBacktestResult:
    """Acerbi-Szekely unconditional Z2 Expected Shortfall (CVaR) backtest result."""

    z2_statistic: float
    realized_to_pred_es_ratio: float
    n_breaches: int
    passed: bool
    status: str


def acerbi_szekely_es_test(
    realized_returns: np.ndarray,
    var_series: np.ndarray,
    es_series: np.ndarray,
    alpha: float = 0.95,
    critical_z2: float = -0.70,
) -> ESBacktestResult:
    """Evaluate Expected Shortfall calibration via Acerbi-Szekely (2014) unconditional Z2 test."""
    ret = np.asarray(realized_returns, dtype=np.float64)
    var = np.maximum(np.asarray(var_series, dtype=np.float64), _EPS)
    es = np.maximum(np.asarray(es_series, dtype=np.float64), _EPS)
    if len(ret) == 0 or len(ret) != len(var) or len(ret) != len(es):
        raise ValueError("realized_returns, var_series, and es_series must be non-empty and equal length.")

    p_tail = max(1.0 - float(alpha), _EPS)
    hits = ret < -var
    n_breaches = int(np.sum(hits))
    if n_breaches == 0:
        return ESBacktestResult(
            z2_statistic=1.0,
            realized_to_pred_es_ratio=0.0,
            n_breaches=0,
            passed=True,
            status="PASS",
        )

    z2 = float(np.sum(ret[hits] / es[hits]) / (len(ret) * p_tail) + 1.0)
    ratio = float(np.mean(-ret[hits] / es[hits]))
    passed = bool(z2 >= critical_z2)
    return ESBacktestResult(
        z2_statistic=round(z2, 4),
        realized_to_pred_es_ratio=round(ratio, 3),
        n_breaches=n_breaches,
        passed=passed,
        status="PASS" if passed else "WARN",
    )
