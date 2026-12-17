"""Multi-asset Portfolio Risk Engine: EWMA covariance, Student-t VaR, and Stress Testing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, t as student_t

from src.evaluation.risk_metrics import estimate_student_t_df
from src.ingestion.storage import load_from_parquet

PORTFOLIO_PRESETS: dict[str, dict[str, float]] = {
    "balanced": {"BTC/USDT": 0.25, "ETH/USDT": 0.15, "SPY": 0.35, "QQQ": 0.25},
    "crypto_heavy": {"BTC/USDT": 0.50, "ETH/USDT": 0.30, "SOL/USDT": 0.20},
    "all_weather": {
        "BTC/USDT": 0.20,
        "ETH/USDT": 0.10,
        "SOL/USDT": 0.10,
        "SPY": 0.25,
        "QQQ": 0.20,
        "FPT": 0.15,
    },
}

STRESS_SCENARIOS: dict[str, dict[str, float]] = {
    "Crypto Flash Crash": {
        "BTC/USDT": -0.15,
        "ETH/USDT": -0.20,
        "SOL/USDT": -0.25,
        "SPY": -0.03,
        "QQQ": -0.04,
        "FPT": -0.02,
    },
    "Fed Rate Shock": {
        "BTC/USDT": -0.12,
        "ETH/USDT": -0.15,
        "SOL/USDT": -0.18,
        "SPY": -0.05,
        "QQQ": -0.08,
        "FPT": -0.04,
    },
    "Global Liquidity Crunch": {
        "BTC/USDT": -0.25,
        "ETH/USDT": -0.30,
        "SOL/USDT": -0.35,
        "SPY": -0.12,
        "QQQ": -0.14,
        "FPT": -0.10,
    },
}


@dataclass(frozen=True)
class AssetRiskBreakdown:
    """Per-asset weight, standalone VaR, and marginal portfolio risk contribution."""

    symbol: str
    weight_pct: float
    daily_vol_pct: float
    standalone_var_95_usd: float
    risk_contribution_pct: float


@dataclass(frozen=True)
class StressScenarioResult:
    """Simulated portfolio loss under a historical or hypothetical shock scenario."""

    name: str
    loss_pct: float
    loss_usd: float


@dataclass(frozen=True)
class PortfolioRiskSummary:
    """Complete multi-asset portfolio risk report."""

    capital_usd: float
    n_obs: int
    estimated_df: float
    portfolio_daily_vol_pct: float
    portfolio_annual_vol_pct: float
    gaussian_var_95_pct: float
    gaussian_var_95_usd: float
    student_t_var_95_pct: float
    student_t_var_95_usd: float
    standalone_var_sum_usd: float
    diversification_benefit_usd: float
    diversification_benefit_pct: float
    symbols: list[str]
    correlation_matrix: list[list[float]]
    contributions: list[AssetRiskBreakdown]
    stress_tests: list[StressScenarioResult]
    short_term_avg_corr: float = 0.0
    baseline_avg_corr: float = 0.0
    contagion_status: str = "NORMAL"


@dataclass(frozen=True)
class BetaShockAssetImpact:
    """Conditional beta-propagated shock impact for a single portfolio asset."""

    symbol: str
    weight_pct: float
    conditional_beta: float
    implied_shock_pct: float
    impact_usd: float


@dataclass(frozen=True)
class BetaShockResult:
    """Portfolio-wide stress outcome under a beta-propagated single-asset shock."""

    driver_symbol: str
    driver_shock_pct: float
    capital_usd: float
    portfolio_loss_pct: float
    portfolio_loss_usd: float
    assets: list[BetaShockAssetImpact]


def _avg_off_diagonal_corr(corr: np.ndarray) -> float:
    """Return mean off-diagonal correlation across assets."""
    n = corr.shape[0]
    if n < 2:
        return 0.0
    mask = ~np.eye(n, dtype=bool)
    return float(np.mean(corr[mask]))


def load_aligned_daily_returns(
    symbols: Sequence[str],
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """Load daily log-returns for each symbol, resampling 15m data when 1d Parquet is absent."""
    series_map: dict[str, pd.Series] = {}
    for sym in symbols:
        df = load_from_parquet(sym, "1d", raw_dir=raw_dir)
        if df.empty:
            df_15m = load_from_parquet(sym, "15m", raw_dir=raw_dir)
            if df_15m.empty:
                raise FileNotFoundError(f"No 1d or 15m market data found for {sym}.")
            daily_close = (
                df_15m.set_index("timestamp")["close"]
                .resample("1D")
                .last()
                .dropna()
            )
        else:
            daily_close = df.set_index("timestamp")["close"].dropna()

        daily_close.index = pd.to_datetime(daily_close.index, utc=True).normalize()
        daily_close = daily_close[~daily_close.index.duplicated(keep="last")].sort_index()
        log_ret = np.log(daily_close / daily_close.shift(1)).dropna()
        series_map[sym] = log_ret.rename(sym)

    aligned = pd.concat(series_map.values(), axis=1, join="inner").dropna()
    if len(aligned) < 15:
        raise ValueError(
            f"Need at least 15 overlapping daily bars across {list(symbols)}, got {len(aligned)}."
        )
    return aligned


def compute_ewma_covariance(
    returns_df: pd.DataFrame,
    lam: float = 0.94,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute RiskMetrics EWMA covariance and correlation matrices."""
    mat = returns_df.to_numpy(dtype=np.float64)
    n_obs, n_assets = mat.shape
    init_n = min(20, n_obs)
    cov = np.cov(mat[:init_n], rowvar=False, ddof=1) if n_assets > 1 else np.array([[np.var(mat[:init_n], ddof=1)]])
    cov = np.atleast_2d(cov).astype(np.float64) + np.eye(n_assets) * 1e-8

    for t in range(n_obs):
        r_t = mat[t]
        cov = lam * cov + (1.0 - lam) * np.outer(r_t, r_t)

    cov = 0.5 * (cov + cov.T)
    vols = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(vols, vols)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return cov, corr


def compute_portfolio_risk(
    weights: dict[str, float],
    capital_usd: float = 10_000.0,
    alpha: float = 0.95,
    lam: float = 0.94,
    raw_dir: Path | None = None,
) -> PortfolioRiskSummary:
    """Compute EWMA portfolio VaR (Gaussian & Student-t), diversification benefit, and stress tests."""
    clean_weights = {k: float(v) for k, v in weights.items() if float(v) > 0.0}
    if not clean_weights:
        raise ValueError("Portfolio weights must contain at least one positive allocation.")

    total_w = sum(clean_weights.values())
    norm_weights = {k: v / total_w for k, v in clean_weights.items()}
    symbols = list(norm_weights.keys())
    w_vec = np.array([norm_weights[s] for s in symbols], dtype=np.float64)

    returns_df = load_aligned_daily_returns(symbols, raw_dir=raw_dir)
    cov, corr = compute_ewma_covariance(returns_df, lam=lam)
    _, short_corr = compute_ewma_covariance(returns_df, lam=0.85)
    _, base_corr = compute_ewma_covariance(returns_df, lam=0.97)
    short_avg_corr = _avg_off_diagonal_corr(short_corr)
    base_avg_corr = _avg_off_diagonal_corr(base_corr)
    corr_delta = short_avg_corr - base_avg_corr
    if corr_delta > 0.15:
        contagion_status = "CONTAGION_SPIKE"
    elif corr_delta < -0.15:
        contagion_status = "DECORRELATED"
    else:
        contagion_status = "NORMAL"

    port_ret_hist = returns_df.to_numpy(dtype=np.float64) @ w_vec
    est_df = estimate_student_t_df(port_ret_hist)
    scale_t = float(np.sqrt((est_df - 2.0) / est_df))
    z_gauss = abs(float(norm.ppf(1.0 - alpha)))
    z_t = abs(float(student_t.ppf(1.0 - alpha, df=est_df))) * scale_t

    port_var = float(w_vec @ cov @ w_vec)
    port_sigma_daily = float(np.sqrt(max(port_var, 1e-12)))

    gauss_var_frac = z_gauss * port_sigma_daily
    t_var_frac = z_t * port_sigma_daily
    t_var_usd = capital_usd * t_var_frac

    asset_vols = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    standalone_vars_usd = capital_usd * w_vec * z_t * asset_vols
    standalone_sum_usd = float(np.sum(standalone_vars_usd))
    div_benefit_usd = max(0.0, standalone_sum_usd - t_var_usd)
    div_benefit_pct = (div_benefit_usd / standalone_sum_usd * 100.0) if standalone_sum_usd > 0 else 0.0

    marginal = (cov @ w_vec) / max(port_sigma_daily, 1e-12)
    comp_pcts = (w_vec * marginal / max(port_sigma_daily, 1e-12)) * 100.0

    contributions = [
        AssetRiskBreakdown(
            symbol=sym,
            weight_pct=round(float(w_vec[i] * 100.0), 2),
            daily_vol_pct=round(float(asset_vols[i] * 100.0), 2),
            standalone_var_95_usd=round(float(standalone_vars_usd[i]), 2),
            risk_contribution_pct=round(float(comp_pcts[i]), 2),
        )
        for i, sym in enumerate(symbols)
    ]

    stress_tests: list[StressScenarioResult] = []
    for sc_name, shocks in STRESS_SCENARIOS.items():
        port_shock = sum(norm_weights[s] * shocks.get(s, -0.05) for s in symbols)
        stress_tests.append(
            StressScenarioResult(
                name=sc_name,
                loss_pct=round(float(port_shock * 100.0), 2),
                loss_usd=round(float(capital_usd * port_shock), 2),
            )
        )

    return PortfolioRiskSummary(
        capital_usd=round(capital_usd, 2),
        n_obs=len(returns_df),
        estimated_df=round(est_df, 2),
        portfolio_daily_vol_pct=round(port_sigma_daily * 100.0, 2),
        portfolio_annual_vol_pct=round(port_sigma_daily * float(np.sqrt(252.0)) * 100.0, 1),
        gaussian_var_95_pct=round(gauss_var_frac * 100.0, 2),
        gaussian_var_95_usd=round(capital_usd * gauss_var_frac, 2),
        student_t_var_95_pct=round(t_var_frac * 100.0, 2),
        student_t_var_95_usd=round(t_var_usd, 2),
        standalone_var_sum_usd=round(standalone_sum_usd, 2),
        diversification_benefit_usd=round(div_benefit_usd, 2),
        diversification_benefit_pct=round(div_benefit_pct, 1),
        symbols=symbols,
        correlation_matrix=[[round(float(val), 3) for val in row] for row in corr],
        contributions=contributions,
        stress_tests=stress_tests,
        short_term_avg_corr=round(short_avg_corr, 3),
        baseline_avg_corr=round(base_avg_corr, 3),
        contagion_status=contagion_status,
    )


def simulate_beta_shock(
    weights: dict[str, float],
    driver_symbol: str,
    shock_pct: float,
    capital_usd: float = 10_000.0,
    lam: float = 0.94,
    raw_dir: Path | None = None,
    returns_df: pd.DataFrame | None = None,
) -> BetaShockResult:
    """Propagate a hypothetical driver shock across portfolio assets via EWMA conditional beta."""
    clean_weights = {k: float(v) for k, v in weights.items() if float(v) > 0.0}
    if not clean_weights:
        raise ValueError("Portfolio weights must contain at least one positive allocation.")

    total_w = sum(clean_weights.values())
    norm_weights = {k: v / total_w for k, v in clean_weights.items()}
    symbols = list(norm_weights.keys())
    if driver_symbol not in symbols:
        symbols.append(driver_symbol)
        norm_weights[driver_symbol] = 0.0

    aligned = returns_df[symbols] if returns_df is not None else load_aligned_daily_returns(symbols, raw_dir=raw_dir)
    cov, _ = compute_ewma_covariance(aligned, lam=lam)

    d_idx = symbols.index(driver_symbol)
    driver_var = max(float(cov[d_idx, d_idx]), 1e-12)

    assets: list[BetaShockAssetImpact] = []
    port_impact_pct = 0.0
    for idx, sym in enumerate(symbols):
        beta = 1.0 if idx == d_idx else float(cov[idx, d_idx] / driver_var)
        implied = float(np.clip(beta * float(shock_pct), -95.0, 200.0))
        w = norm_weights.get(sym, 0.0)
        impact_usd = capital_usd * w * (implied / 100.0)
        port_impact_pct += w * implied
        if w > 0.0 or sym == driver_symbol:
            assets.append(
                BetaShockAssetImpact(
                    symbol=sym,
                    weight_pct=round(w * 100.0, 2),
                    conditional_beta=round(beta, 3),
                    implied_shock_pct=round(implied, 2),
                    impact_usd=round(impact_usd, 2),
                )
            )

    port_loss_pct = -port_impact_pct
    return BetaShockResult(
        driver_symbol=driver_symbol,
        driver_shock_pct=round(float(shock_pct), 2),
        capital_usd=round(float(capital_usd), 2),
        portfolio_loss_pct=round(port_loss_pct, 2),
        portfolio_loss_usd=round(capital_usd * (port_loss_pct / 100.0), 2),
        assets=assets,
    )


def optimize_portfolio_weights(
    symbols: Sequence[str],
    method: str = "risk_parity",
    raw_dir: Path | None = None,
    lam: float = 0.94,
    min_weight: float = 0.02,
    max_weight: float = 0.60,
) -> dict[str, float]:
    """Compute causal EWMA Risk Parity, Minimum Variance, or Inverse-Volatility weights."""
    valid_methods = {"risk_parity", "min_var", "inverse_vol"}
    if method not in valid_methods:
        raise ValueError(f"Unknown optimization method {method!r}. Expected one of {sorted(valid_methods)}.")

    ordered_symbols = list(dict.fromkeys(symbols))
    n_assets = len(ordered_symbols)
    if n_assets < 2:
        raise ValueError("Portfolio optimization requires at least 2 distinct symbols.")

    returns_df = load_aligned_daily_returns(ordered_symbols, raw_dir=raw_dir)
    cov, _ = compute_ewma_covariance(returns_df, lam=lam)

    inv_vol = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-12))
    w0 = inv_vol / float(np.sum(inv_vol))

    lo = min(min_weight, 1.0 / n_assets)
    hi = max(max_weight, 1.0 / n_assets)
    bounds = [(lo, hi)] * n_assets
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]

    if method == "inverse_vol":
        w_opt = np.clip(w0, lo, hi)
        w_opt = w_opt / float(np.sum(w_opt))
    elif method == "min_var":
        res = minimize(
            lambda w: float(w @ cov @ w) * 1e4,
            x0=w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 300},
        )
        w_opt = np.clip(res.x if res.success else w0, lo, hi)
        w_opt = w_opt / float(np.sum(w_opt))
    else:
        target_share = 1.0 / n_assets

        def _risk_parity_obj(w: np.ndarray) -> float:
            port_var = max(float(w @ cov @ w), 1e-12)
            rc_share = (w * (cov @ w)) / port_var
            return float(np.sum((rc_share - target_share) ** 2)) * 1e4

        res = minimize(
            _risk_parity_obj,
            x0=w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 400},
        )
        w_opt = np.clip(res.x if res.success else w0, lo, hi)
        w_opt = w_opt / float(np.sum(w_opt))

    rounded = [round(float(w_opt[i]), 4) for i in range(n_assets)]
    diff = round(1.0 - sum(rounded), 4)
    if diff != 0.0:
        max_idx = int(np.argmax(rounded))
        rounded[max_idx] = round(rounded[max_idx] + diff, 4)

    return {sym: rounded[idx] for idx, sym in enumerate(ordered_symbols)}
