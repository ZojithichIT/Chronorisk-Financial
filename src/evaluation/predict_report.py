"""Concrete multi-model forecast reporting and out-of-sample prediction CSV exporter."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.api.services.risk_service import RiskService
from src.config import AssetClass, get_annualization_factor, get_settings
from src.evaluation.backtest import BacktestConfig, run_volatility_target_backtest
from src.evaluation.risk_metrics import compute_parametric_var
from src.evaluation.splitter import PurgedWalkForwardSplit, scale_fold
from src.features.targets import build_supervised_dataset
from src.ingestion.storage import load_from_parquet, symbol_to_filename
from src.models.baselines import EWMAVolatilityBaseline, RollingVolatilityBaseline
from src.models.garch_model import GARCHVolatilityModel
from src.models.lgbm_model import LightGBMVolatilityModel
from src.models.lstm_model import LSTMVolatilityModel
from src.utils.logging import get_logger
from src.utils.seeding import seed_everything

logger = get_logger(__name__)

ALL_MODELS = ("rolling", "ewma", "garch", "lightgbm", "lstm")


def _infer_asset_class(symbol: str) -> AssetClass:
    upper = symbol.strip().upper()
    if "/" in upper:
        return "crypto"
    if upper in {"VNINDEX", "VN30", "HNXINDEX", "UPCOM"} or upper.endswith(".VN"):
        return "vn_equity"
    return "us_equity"


def generate_oos_predictions_dataframe(
    symbol: str,
    timeframe: str = "1d",
    model_name: str = "garch",
    horizon: int = 1,
    n_splits: int = 5,
    max_train_size: int | None = 504,
    capital: float = 10_000.0,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> pd.DataFrame:
    """Generate chronological out-of-sample predictions with price bands, VaR in USD, and equity curve.

    Input shape: ``symbol`` string and raw Parquet OHLCV history.
    Output shape: DataFrame with ``N_oos`` rows of concrete predictions and realized values,
    also saved to ``data/processed/<symbol>_<timeframe>_<model>_predictions.csv`` and ``.parquet``.
    """
    settings = get_settings()
    seed_everything(settings.seed)
    resolved_raw = raw_dir or settings.raw_data_dir
    resolved_proc = processed_dir or settings.processed_data_dir

    raw_df = load_from_parquet(symbol, timeframe, raw_dir=resolved_raw)
    if raw_df.empty:
        raise FileNotFoundError(f"No raw Parquet data found for {symbol} ({timeframe}).")

    df_sup, feature_cols = build_supervised_dataset(raw_df, horizon=horizon)
    splitter = PurgedWalkForwardSplit(
        n_splits=n_splits,
        horizon=horizon,
        gap=horizon,
        max_train_size=max_train_size,
    )
    folds = splitter.split(len(df_sup))

    X_all = df_sup[feature_cols].to_numpy(dtype=np.float64)
    y_ret_all = df_sup["target_return"].to_numpy(dtype=np.float64)
    y_vol_all = df_sup["target_volatility"].to_numpy(dtype=np.float64)
    returns_hist = df_sup["log_return"].to_numpy(dtype=np.float64)

    oos_indices: list[np.ndarray] = []
    oos_mu: list[np.ndarray] = []
    oos_sigma: list[np.ndarray] = []

    for fold in folds:
        X_tr_s, X_va_s, X_te_s, _ = scale_fold(
            X_all[fold.train_idx],
            X_all[fold.val_idx],
            X_all[fold.test_idx],
            scaler_type="standard",
        )
        y_ret_tr, y_vol_tr = y_ret_all[fold.train_idx], y_vol_all[fold.train_idx]
        y_ret_va, y_vol_va = y_ret_all[fold.val_idx], y_vol_all[fold.val_idx]

        if model_name == "rolling":
            pred = RollingVolatilityBaseline(window=21).fit(returns_hist[fold.train_idx]).predict(returns_hist, fold.test_idx)
        elif model_name == "ewma":
            pred = EWMAVolatilityBaseline(lam=0.94).fit(returns_hist[fold.train_idx]).predict(returns_hist, fold.test_idx)
        elif model_name == "garch":
            pred = GARCHVolatilityModel().fit(returns_hist[fold.train_idx]).predict(returns_hist, fold.test_idx)
        elif model_name == "lightgbm":
            pred = LightGBMVolatilityModel(seed=settings.seed).fit(
                X_tr_s, y_ret_tr, y_vol_tr, X_va_s, y_ret_va, y_vol_va
            ).predict(X_te_s)
        elif model_name == "lstm":
            pred = LSTMVolatilityModel(seed=settings.seed).fit(
                X_tr_s, y_ret_tr, y_vol_tr, X_va_s, y_ret_va, y_vol_va
            ).predict(X_te_s)
        else:
            raise ValueError(f"Unsupported model: {model_name!r}")

        oos_indices.append(fold.test_idx)
        oos_mu.append(pred.mu)
        oos_sigma.append(pred.sigma)

    idx_cat = np.concatenate(oos_indices)
    mu_cat = np.concatenate(oos_mu)
    sigma_cat = np.concatenate(oos_sigma)
    ret_cat = y_ret_all[idx_cat]
    vol_cat = y_vol_all[idx_cat]
    close_cat = df_sup["close"].to_numpy(dtype=np.float64)[idx_cat]
    ts_cat = df_sup["timestamp"].iloc[idx_cat].reset_index(drop=True)

    var95 = compute_parametric_var(mu_cat, sigma_cat, alpha=0.95)
    var99 = compute_parametric_var(mu_cat, sigma_cat, alpha=0.99)

    asset_class = _infer_asset_class(symbol)
    ann_factor = get_annualization_factor(asset_class, timeframe)
    bt = run_volatility_target_backtest(
        realized_log_returns=ret_cat,
        predicted_sigma=sigma_cat,
        config=BacktestConfig(
            target_annual_vol=0.15,
            max_leverage=1.5,
            fee_rate=settings.trading_fees[asset_class],
            annualization_factor=ann_factor,
        ),
    )

    out_df = pd.DataFrame(
        {
            "timestamp": ts_cat,
            "close": np.round(close_cat, 4),
            "realized_return_pct": np.round(ret_cat * 100.0, 4),
            "realized_vol_pct": np.round(vol_cat * 100.0, 4),
            "pred_mu_pct": np.round(mu_cat * 100.0, 4),
            "pred_vol_pct": np.round(sigma_cat * 100.0, 4),
            "expected_low_95": np.round(close_cat * np.exp(mu_cat - 1.96 * sigma_cat), 2),
            "expected_high_95": np.round(close_cat * np.exp(mu_cat + 1.96 * sigma_cat), 2),
            "var_95_pct": np.round(var95 * 100.0, 4),
            "var_99_pct": np.round(var99 * 100.0, 4),
            "var_95_usd": np.round(capital * var95, 2),
            "var_99_usd": np.round(capital * var99, 2),
            "var_95_breach": ret_cat < -var95,
            "target_weight": np.round(bt.weights, 4),
            "position_usd": np.round(capital * bt.weights, 2),
            "strategy_equity": np.round(bt.strategy_equity, 4),
            "buy_hold_equity": np.round(bt.benchmark_equity, 4),
        }
    )

    resolved_proc.mkdir(parents=True, exist_ok=True)
    stem = symbol_to_filename(symbol, timeframe).replace(".parquet", "")
    csv_path = resolved_proc / f"{stem}_{model_name}_predictions.csv"
    pq_path = resolved_proc / f"{stem}_{model_name}_predictions.parquet"
    out_df.to_csv(csv_path, index=False)
    out_df.to_parquet(pq_path, index=False)
    logger.info("Exported %d OOS predictions to %s", len(out_df), csv_path)
    return out_df


def generate_latest_multi_model_forecast(
    symbol: str,
    timeframe: str = "1d",
    capital: float = 10_000.0,
    artifacts_dir: Path | None = None,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """Compute concrete next-horizon forecasts across all trained models for ``symbol``.

    Input shape: loaded model artifacts and raw Parquet OHLCV history.
    Output shape: DataFrame with one row per available model and USD risk figures.
    """
    service = RiskService(artifacts_dir=artifacts_dir, raw_dir=raw_dir)
    service.load_artifacts()

    raw_df = load_from_parquet(symbol, timeframe, raw_dir=service.raw_dir)
    if raw_df.empty:
        raise FileNotFoundError(f"No raw Parquet data found for {symbol} ({timeframe}).")
    last_close = float(raw_df.sort_values("timestamp").iloc[-1]["close"])

    rows: list[dict[str, Any]] = []
    for m_name in ALL_MODELS:
        try:
            fc = service.get_forecast(symbol=symbol, timeframe=timeframe, model=m_name)
            rk = service.get_risk_report(symbol=symbol, timeframe=timeframe, model=m_name)
        except Exception:
            continue

        mu = fc.mu_pred
        sig = fc.sigma_pred
        rows.append(
            {
                "model": m_name,
                "as_of_date": fc.as_of_timestamp.strftime("%Y-%m-%d"),
                "last_close": round(last_close, 2),
                "pred_vol_daily_pct": round(sig * 100.0, 2),
                "pred_vol_annual_pct": round(fc.annualized_volatility * 100.0, 2),
                "expected_range_68_low": round(last_close * float(np.exp(mu - sig)), 2),
                "expected_range_68_high": round(last_close * float(np.exp(mu + sig)), 2),
                "expected_range_95_low": round(last_close * float(np.exp(mu - 1.96 * sig)), 2),
                "expected_range_95_high": round(last_close * float(np.exp(mu + 1.96 * sig)), 2),
                "var_95_pct": round(rk.var_95 * 100.0, 2),
                "var_95_usd": round(capital * rk.var_95, 2),
                "var_99_pct": round(rk.var_99 * 100.0, 2),
                "var_99_usd": round(capital * rk.var_99, 2),
                "cvar_95_usd": round(capital * rk.cvar_95, 2),
                "recommended_weight_pct": round(rk.target_weight * 100.0, 1),
                "recommended_position_usd": round(capital * rk.target_weight, 2),
            }
        )

    if not rows:
        raise FileNotFoundError(
            f"No trained artifacts found for {symbol} ({timeframe}). Run run_walk_forward first."
        )
    return pd.DataFrame(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for concrete forecast reporting."""
    parser = argparse.ArgumentParser(description="ChronoRisk Concrete Forecast & Prediction Exporter")
    parser.add_argument("--symbol", default="BTC/USDT", help="Symbol (e.g., BTC/USDT, SPY)")
    parser.add_argument("--timeframe", default="1d", help="Bar interval (1d, 4h, 1h)")
    parser.add_argument("--capital", type=float, default=10_000.0, help="Portfolio capital in USD")
    parser.add_argument("--export-model", default="garch", choices=list(ALL_MODELS), help="Model for OOS CSV export")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    latest_df = generate_latest_multi_model_forecast(
        symbol=args.symbol,
        timeframe=args.timeframe,
        capital=args.capital,
    )
    oos_df = generate_oos_predictions_dataframe(
        symbol=args.symbol,
        timeframe=args.timeframe,
        model_name=args.export_model,
        capital=args.capital,
    )
    sys.stdout.write(f"\n=== NEXT-BAR FORECAST: {args.symbol} ({args.timeframe}) | Capital=${args.capital:,.0f} ===\n")
    sys.stdout.write(latest_df.to_string(index=False) + "\n")
    sys.stdout.write(f"\n=== LAST 5 OOS PREDICTIONS ({args.export_model}) ===\n")
    cols = [
        "timestamp",
        "close",
        "realized_return_pct",
        "pred_vol_pct",
        "expected_low_95",
        "expected_high_95",
        "var_95_usd",
        "var_95_breach",
        "position_usd",
    ]
    sys.stdout.write(oos_df[cols].tail(5).to_string(index=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
