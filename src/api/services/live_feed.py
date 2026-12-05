"""Live exchange polling and incremental closed-bar persistence for real-time risk monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.ingestion.base import normalize_ohlcv, timeframe_to_timedelta, validate_ohlcv
from src.ingestion.storage import load_from_parquet, save_to_parquet
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class LiveBarSnapshot:
    """Latest closed-bar and in-flight live bar state."""

    feed_status: str
    server_time_utc: pd.Timestamp
    bar_open_time: pd.Timestamp
    next_bar_close_time: pd.Timestamp
    seconds_to_bar_close: int
    live_price: float


class LiveMarketFeed:
    """Polls latest exchange candles, persists closed bars, and exposes live spot price."""

    def __init__(
        self,
        exchange_id: str = "binance",
        exchange: Any | None = None,
        raw_dir: Path | None = None,
    ) -> None:
        self.exchange_id = exchange_id
        self._exchange = exchange
        self.raw_dir = raw_dir

    def _get_exchange(self) -> Any:
        if self._exchange is not None:
            return self._exchange

        import ccxt

        exchange_cls = getattr(ccxt, self.exchange_id, None)
        if exchange_cls is None:
            raise ValueError(f"Unknown ccxt exchange: {self.exchange_id!r}")
        self._exchange = exchange_cls({"enableRateLimit": True})
        return self._exchange

    def poll_latest(
        self,
        symbol: str,
        timeframe: str = "15m",
        raw_dir: Path | None = None,
    ) -> LiveBarSnapshot:
        """Fetch latest 5 bars, persist newly closed bars, and return current in-flight bar info."""
        now_utc = pd.Timestamp.now(tz="UTC")
        bar_delta = timeframe_to_timedelta(timeframe)
        target_raw_dir = raw_dir or self.raw_dir

        if "/" in symbol:
            try:
                exchange = self._get_exchange()
                rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=5)
                if rows:
                    raw_df = pd.DataFrame(
                        rows,
                        columns=["timestamp", "open", "high", "low", "close", "volume"],
                    )
                    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"], unit="ms", utc=True)
                    norm = validate_ohlcv(normalize_ohlcv(raw_df, symbol=symbol), timeframe=timeframe)

                    if not norm.empty:
                        closed_mask = (norm["timestamp"] + bar_delta) <= now_utc
                        closed_df = norm.loc[closed_mask].reset_index(drop=True)
                        if not closed_df.empty:
                            save_to_parquet(closed_df, symbol=symbol, timeframe=timeframe, raw_dir=target_raw_dir)

                        latest_row = norm.iloc[-1]
                        bar_open = pd.Timestamp(latest_row["timestamp"])
                        next_close = bar_open + bar_delta
                        secs_left = max(0, int((next_close - now_utc).total_seconds()))
                        return LiveBarSnapshot(
                            feed_status="live",
                            server_time_utc=now_utc,
                            bar_open_time=bar_open,
                            next_bar_close_time=next_close,
                            seconds_to_bar_close=secs_left,
                            live_price=float(latest_row["close"]),
                        )
            except Exception as exc:
                logger.warning("Live feed poll failed for %s (%s): %s. Falling back to cache.", symbol, timeframe, exc)

        cached = load_from_parquet(symbol, timeframe, raw_dir=target_raw_dir)
        if cached.empty:
            raise FileNotFoundError(f"No cached data available for {symbol} ({timeframe}).")

        last_row = cached.iloc[-1]
        bar_open = pd.Timestamp(last_row["timestamp"])
        next_close = bar_open + bar_delta
        return LiveBarSnapshot(
            feed_status="cached",
            server_time_utc=now_utc,
            bar_open_time=bar_open,
            next_bar_close_time=next_close,
            seconds_to_bar_close=0,
            live_price=float(last_row["close"]),
        )
