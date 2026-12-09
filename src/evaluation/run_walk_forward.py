"""Walk-forward volatility benchmarking CLI and artifact persistence."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import AssetClass, get_annualization_factor, get_settings
from src.evaluation.backtest import BacktestConfig, run_volatility_target_backtest
from src.evaluation.risk_metrics import (
    compute_cvar,
    compute_parametric_var,
    kupiec_pof_test,
    mae,
    qlike,
    rmse,
)
from src.evaluation.splitter import PurgedWalkForwardSplit, scale_fold
from src.features.stationarity import run_adf_test
from src.features.targets import build_supervised_dataset
from src.ingestion.storage import load_from_parquet, symbol_to_filename
from src.models.baselines import EWMAVolatilityBaseline, RollingVolatilityBaseline
from src.models.garch_model import GARCHVolatilityModel
from src.models.lgbm_model import LightGBMVolatilityModel
from src.models.lstm_model import LSTMVolatilityModel
from src.rag.pattern_retriever import CausalPatternRetriever, extract_state_matrix
from src.utils.logging import get_logger
from src.utils.seeding import seed_everything

logger = get_logger(__name__)

ALL_MODELS = ("rolling", "ewma", "garch", "lightgbm", "lstm")


@dataclass(frozen=True)
class BenchmarkRow:
    """Aggregated out-of-sample evaluation metrics for a single model."""

    model: str
    rmse_vol: float
    mae_vol: float
    qlike_vol: float
    var95_breach_pct: float
    kupiec95_p: float
    cvar95: float
    strategy_sharpe: float
    strategy_mdd: float
    benchmark_sharpe: float
    benchmark_mdd: float


def _infer_asset_class(symbol: str) -> AssetClass:
    upper = symbol.strip().upper()
    if "/" in upper:
        return "crypto"
    if upper in {"VNINDEX", "VN30", "HNXINDEX", "UPCOM"} or upper.endswith(".VN"):
        return "vn_equity"
    return "us_equity"


def _default_max_train_size(timeframe: str) -> int:
    tf = timeframe.strip().lower()
    if tf == "15m":
        return 2400
    if tf == "1h":
        return 1200
    if tf == "4h":
        return 720
    return 504


def _evaluate_model_walk_forward(
    model_name: str,
    df_sup: pd.DataFrame,
    feature_cols: list[str],
    folds: list[Any],
    annualization_factor: float,
    fee_rate: float,
    seed: int,
    horizon: int = 1,
) -> tuple[BenchmarkRow, dict[str, Any]]:
    X_all = df_sup[feature_cols].to_numpy(dtype=np.float64)
    state_all, state_cols = extract_state_matrix(df_sup)
    y_ret_all = df_sup["target_return"].to_numpy(dtype=np.float64)
    y_vol_all = df_sup["target_volatility"].to_numpy(dtype=np.float64)
    returns_hist = df_sup["log_return"].to_numpy(dtype=np.float64)

    oos_mu: list[np.ndarray] = []
    oos_sigma: list[np.ndarray] = []
    oos_ret: list[np.ndarray] = []
    oos_vol: list[np.ndarray] = []

    last_artifact: dict[str, Any] = {}

    for fold in folds:
        y_ret_tr, y_vol_tr = y_ret_all[fold.train_idx], y_vol_all[fold.train_idx]
        y_ret_va, y_vol_va = y_ret_all[fold.val_idx], y_vol_all[fold.val_idx]
        y_ret_te, y_vol_te = y_ret_all[fold.test_idx], y_vol_all[fold.test_idx]

        retriever: CausalPatternRetriever | None = None
        if model_name in {"lightgbm", "lstm"}:
            retriever = CausalPatternRetriever(top_k=20, horizon=horizon).fit(
                state_all[fold.train_idx],
                y_vol_tr,
                y_ret_tr,
            )
            X_tr_raw = np.hstack([X_all[fold.train_idx], retriever.transform_train_causal(state_all[fold.train_idx])])
            X_va_raw = np.hstack([X_all[fold.val_idx], retriever.transform(state_all[fold.val_idx])])
            X_te_raw = np.hstack([X_all[fold.test_idx], retriever.transform(state_all[fold.test_idx])])
        else:
            X_tr_raw = X_all[fold.train_idx]
            X_va_raw = X_all[fold.val_idx]
            X_te_raw = X_all[fold.test_idx]

        X_tr_s, X_va_s, X_te_s, scaler = scale_fold(
            X_tr_raw,
            X_va_raw,
            X_te_raw,
            scaler_type="standard",
        )

        if model_name == "rolling":
            model = RollingVolatilityBaseline(window=21).fit(returns_hist[fold.train_idx])
            pred = model.predict(returns_hist, fold.test_idx)
        elif model_name == "ewma":
            model = EWMAVolatilityBaseline(lam=0.94).fit(returns_hist[fold.train_idx])
            pred = model.predict(returns_hist, fold.test_idx)
        elif model_name == "garch":
            model = GARCHVolatilityModel().fit(returns_hist[fold.train_idx[-504:]])
            pred = model.predict(returns_hist, fold.test_idx)
        elif model_name == "lightgbm":
            model = LightGBMVolatilityModel(seed=seed).fit(
                X_tr_s, y_ret_tr, y_vol_tr, X_va_s, y_ret_va, y_vol_va
            )
            pred = model.predict(X_te_s)
        elif model_name == "lstm":
            model = LSTMVolatilityModel(seed=seed).fit(
                X_tr_s, y_ret_tr, y_vol_tr, X_va_s, y_ret_va, y_vol_va
            )
            pred = model.predict(X_te_s)
        else:
            raise ValueError(f"Unsupported model: {model_name!r}")

        oos_mu.append(pred.mu)
        oos_sigma.append(pred.sigma)
        oos_ret.append(y_ret_te)
        oos_vol.append(y_vol_te)

        last_artifact = {
            "model_name": model_name,
            "model": model,
            "scaler": scaler,
            "feature_cols": feature_cols,
            "rag_retriever": retriever,
            "rag_state_cols": state_cols if retriever is not None else [],
        }

    mu_cat = np.concatenate(oos_mu)
    sigma_cat = np.concatenate(oos_sigma)
    ret_cat = np.concatenate(oos_ret)
    vol_cat = np.concatenate(oos_vol)

    var95 = compute_parametric_var(mu_cat, sigma_cat, alpha=0.95)
    kupiec95 = kupiec_pof_test(ret_cat, var95, alpha=0.95)
    cvar95 = compute_cvar(ret_cat, var95, mu_pred=mu_cat, sigma_pred=sigma_cat, alpha=0.95)

    bt = run_volatility_target_backtest(
        realized_log_returns=ret_cat,
        predicted_sigma=sigma_cat,
        config=BacktestConfig(
            target_annual_vol=0.15,
            max_leverage=1.5,
            fee_rate=fee_rate,
            annualization_factor=annualization_factor,
        ),
    )

    row = BenchmarkRow(
        model=model_name,
        rmse_vol=rmse(vol_cat, sigma_cat),
        mae_vol=mae(vol_cat, sigma_cat),
        qlike_vol=qlike(vol_cat, sigma_cat),
        var95_breach_pct=kupiec95.empirical_rate * 100.0,
        kupiec95_p=kupiec95.p_value,
        cvar95=cvar95,
        strategy_sharpe=bt.strategy_sharpe,
        strategy_mdd=bt.strategy_mdd,
        benchmark_sharpe=bt.benchmark_sharpe,
        benchmark_mdd=bt.benchmark_mdd,
    )
    return row, last_artifact


def _format_markdown_report(
    symbol: str,
    timeframe: str,
    horizon: int,
    n_rows: int,
    adf_p_value: float,
    rows: list[BenchmarkRow],
) -> str:
    lines = [
        f"# Walk-Forward Benchmark — {symbol} ({timeframe}, h={horizon})",
        "",
        f"- **Dataset size:** {n_rows} supervised bars",
        f"- **ADF p-value (log-returns):** {adf_p_value:.3e}",
        "",
        "| Model | RMSE | MAE | QLIKE | VaR95 Breach % | Kupiec p | CVaR95 | Strategy Sharpe | Strategy MDD | Buy&Hold Sharpe | Buy&Hold MDD |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r.model} | {r.rmse_vol:.5f} | {r.mae_vol:.5f} | {r.qlike_vol:.4f} | "
            f"{r.var95_breach_pct:.2f}% | {r.kupiec95_p:.3f} | {r.cvar95:.4f} | "
            f"{r.strategy_sharpe:.2f} | {r.strategy_mdd * 100:.2f}% | "
            f"{r.benchmark_sharpe:.2f} | {r.benchmark_mdd * 100:.2f}% |"
        )
    return "\n".join(lines) + "\n"


def run_walk_forward(
    symbol: str = "BTC/USDT",
    timeframe: str = "1d",
    model_choice: str = "lightgbm",
    horizon: int = 1,
    n_splits: int = 5,
    max_train_size: int | None = None,
    raw_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    report_path: Path | None = None,
) -> list[BenchmarkRow]:
    """Execute end-to-end purged walk-forward benchmark and save trained artifacts."""
    settings = get_settings()
    seed_everything(settings.seed)
    resolved_max_train = max_train_size if max_train_size is not None else _default_max_train_size(timeframe)

    raw_df = load_from_parquet(symbol, timeframe, raw_dir=raw_dir or settings.raw_data_dir)
    if raw_df.empty:
        raise FileNotFoundError(
            f"No raw Parquet data found for {symbol} ({timeframe}). Run `python -m src.ingestion.fetch_data` first."
        )

    df_sup, feature_cols = build_supervised_dataset(raw_df, horizon=horizon)
    adf_res = run_adf_test(df_sup["log_return"])
    logger.info("Stationarity check for %s (%s): ADF p=%.4e (stationary=%s)", symbol, timeframe, adf_res.p_value, adf_res.is_stationary)

    splitter = PurgedWalkForwardSplit(
        n_splits=n_splits,
        horizon=horizon,
        gap=horizon,
        max_train_size=resolved_max_train,
    )
    folds = splitter.split(len(df_sup))

    asset_class = _infer_asset_class(symbol)
    ann_factor = get_annualization_factor(asset_class, timeframe)
    fee_rate = settings.trading_fees[asset_class]

    models_to_run = list(ALL_MODELS) if model_choice == "all" else [model_choice]
    out_artifacts_dir = artifacts_dir or settings.artifacts_dir
    out_artifacts_dir.mkdir(parents=True, exist_ok=True)
    stem = symbol_to_filename(symbol, timeframe).replace(".parquet", "")

    results: list[BenchmarkRow] = []
    for m_name in models_to_run:
        row, artifact = _evaluate_model_walk_forward(
            model_name=m_name,
            df_sup=df_sup,
            feature_cols=feature_cols,
            folds=folds,
            annualization_factor=ann_factor,
            fee_rate=fee_rate,
            seed=settings.seed,
            horizon=horizon,
        )
        results.append(row)
        artifact["symbol"] = symbol
        artifact["timeframe"] = timeframe
        artifact["asset_class"] = asset_class
        artifact["annualization_factor"] = ann_factor
        artifact_path = out_artifacts_dir / f"{stem}_{m_name}.joblib"
        joblib.dump(artifact, artifact_path)
        logger.info("Saved artifact to %s", artifact_path)

    target_report = report_path or (settings.project_root / "docs" / "benchmark_results.md")
    target_report.parent.mkdir(parents=True, exist_ok=True)
    report_md = _format_markdown_report(
        symbol=symbol,
        timeframe=timeframe,
        horizon=horizon,
        n_rows=len(df_sup),
        adf_p_value=adf_res.p_value,
        rows=results,
    )
    target_report.write_text(report_md, encoding="utf-8")
    logger.info("Wrote benchmark report to %s", target_report)
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for walk-forward benchmarking."""
    parser = argparse.ArgumentParser(description="ChronoRisk Purged Walk-Forward Benchmark CLI")
    parser.add_argument("--symbol", default="BTC/USDT", help="Symbol (e.g., BTC/USDT, SPY)")
    parser.add_argument("--timeframe", default="1d", help="Bar interval (1d, 4h, 1h)")
    parser.add_argument(
        "--model",
        default="lightgbm",
        choices=[*ALL_MODELS, "all"],
        help="Model to evaluate (default: lightgbm)",
    )
    parser.add_argument("--horizon", type=int, default=1, help="Forecast horizon in bars")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of walk-forward folds")
    parser.add_argument("--max-train-size", type=int, default=None, help="Rolling train window cap (default: auto by timeframe)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    run_walk_forward(
        symbol=args.symbol,
        timeframe=args.timeframe,
        model_choice=args.model,
        horizon=args.horizon,
        n_splits=args.n_splits,
        max_train_size=args.max_train_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
