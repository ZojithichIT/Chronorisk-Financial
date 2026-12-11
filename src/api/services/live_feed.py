"""Live exchange polling and incremental closed-bar persistence for real-time risk monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

import pandas as pd

from src.ingestion.base import normalize_ohlcv, timeframe_to_timedelta, validate_ohlcv
from src.ingestion.crypto_ccxt import CCXTFetcher
from src.ingestion.storage import load_from_parquet, save_to_parquet
from src.utils.logging import get_logger

logger = get_logger(__name__)


def find_missing_bar_ranges(
    timestamps: pd.Series,
    bar_delta: pd.Timedelta,
    now_utc: pd.Timestamp,
    lookback_bars: int = 500,
    max_backfill_bars: int = 2000,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Identify missing internal and trailing bar ranges in a sorted UTC timestamp series."""
    if timestamps.empty:
        return []

    ts = pd.to_datetime(timestamps, utc=True).sort_values().drop_duplicates().reset_index(drop=True)
    recent = ts.iloc[-lookback_bars:].reset_index(drop=True)
    ranges: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    for idx in range(1, len(recent)):
        prev_ts = pd.Timestamp(recent.iloc[idx - 1])
        curr_ts = pd.Timestamp(recent.iloc[idx])
        if curr_ts - prev_ts > bar_delta:
            gap_end = curr_ts - bar_delta
            gap_start = max(prev_ts + bar_delta, gap_end - max_backfill_bars * bar_delta)
            if gap_start <= gap_end:
                ranges.append((gap_start, gap_end))

    latest_closed_open = now_utc.floor(bar_delta) - bar_delta
    last_ts = pd.Timestamp(recent.iloc[-1])
    if last_ts < latest_closed_open:
        gap_start = max(last_ts + bar_delta, latest_closed_open - max_backfill_bars * bar_delta)
        if gap_start <= latest_closed_open:
            ranges.append((gap_start, latest_closed_open))

    return ranges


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
        self._backfill_lock = threading.Lock()
        self._last_saved_ts: dict[tuple[str, str], pd.Timestamp] = {}
        self._internal_gap_checked: set[tuple[str, str]] = set()

    def _get_exchange(self) -> Any:
        if self._exchange is not None:
            return self._exchange

        import ccxt

        exchange_cls = getattr(ccxt, self.exchange_id, None)
        if exchange_cls is None:
            raise ValueError(f"Unknown ccxt exchange: {self.exchange_id!r}")
        self._exchange = exchange_cls({"enableRateLimit": True})
        return self._exchange

    def backfill_gaps(
        self,
        symbol: str,
        timeframe: str = "15m",
        raw_dir: Path | None = None,
        lookback_bars: int = 500,
        max_backfill_bars: int = 2000,
    ) -> int:
        """Detect and backfill missing internal and trailing OHLCV bars from the exchange."""
        if "/" not in symbol:
            return 0

        target_raw_dir = raw_dir or self.raw_dir
        bar_delta = timeframe_to_timedelta(timeframe)
        now_utc = pd.Timestamp.now(tz="UTC")

        with self._backfill_lock:
            cached = load_from_parquet(symbol, timeframe, raw_dir=target_raw_dir)
            if cached.empty:
                return 0

            ranges = find_missing_bar_ranges(
                cached["timestamp"],
                bar_delta=bar_delta,
                now_utc=now_utc,
                lookback_bars=lookback_bars,
                max_backfill_bars=max_backfill_bars,
            )
            if not ranges:
                self._last_saved_ts[(symbol, timeframe)] = pd.Timestamp(cached["timestamp"].max())
                return 0

            fetcher = CCXTFetcher(
                exchange_id=self.exchange_id,
                exchange=self._get_exchange(),
                limit=1000,
            )
            fetched_frames: list[pd.DataFrame] = []
            had_error = False
            for start_ts, end_ts in ranges:
                try:
                    df_gap = fetcher.fetch_ohlcv(
                        symbol,
                        timeframe=timeframe,
                        start=start_ts,
                        end=end_ts + bar_delta,
                        drop_unclosed=True,
                    )
                except TypeError:
                    logger.debug("Exchange mock does not support paginated backfill; skipping.")
                    return 0
                except Exception as exc:
                    had_error = True
                    logger.warning("Gap backfill failed for %s (%s) [%s -> %s]: %s", symbol, timeframe, start_ts, end_ts, exc)
                    continue
                if not df_gap.empty:
                    fetched_frames.append(df_gap)

            if not fetched_frames:
                return -1 if had_error else 0

            merged = pd.concat(fetched_frames, ignore_index=True)
            save_to_parquet(merged, symbol=symbol, timeframe=timeframe, raw_dir=target_raw_dir)
            self._last_saved_ts[(symbol, timeframe)] = max(
                pd.Timestamp(cached["timestamp"].max()),
                pd.Timestamp(merged["timestamp"].max()),
            )
            logger.info("Backfilled %d missing bar(s) for %s (%s).", len(merged), symbol, timeframe)
            return len(merged)

    def poll_latest(
        self,
        symbol: str,
        timeframe: str = "15m",
        raw_dir: Path | None = None,
    ) -> LiveBarSnapshot:
        """Backfill gaps if needed, fetch latest 5 bars, persist newly closed bars, and return live bar info."""
        now_utc = pd.Timestamp.now(tz="UTC")
        bar_delta = timeframe_to_timedelta(timeframe)
        target_raw_dir = raw_dir or self.raw_dir

        if "/" in symbol:
            try:
                key = (symbol, timeframe)
                last_saved = self._last_saved_ts.get(key)
                needs_backfill = key not in self._internal_gap_checked or (
                    last_saved is not None and (now_utc.floor(bar_delta) - last_saved) > bar_delta
                )
                if needs_backfill:
                    bf_res = self.backfill_gaps(symbol=symbol, timeframe=timeframe, raw_dir=target_raw_dir)
                    if bf_res >= 0:
                        self._internal_gap_checked.add(key)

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
                        latest_bar_ts = pd.Timestamp(norm["timestamp"].max())
                        closed_mask = (norm["timestamp"] < latest_bar_ts) | ((norm["timestamp"] + bar_delta) <= now_utc)
                        closed_df = norm.loc[closed_mask].reset_index(drop=True)
                        if not closed_df.empty:
                            latest_closed_ts = pd.Timestamp(closed_df["timestamp"].max())
                            last_saved = self._last_saved_ts.get(key)
                            if last_saved is None or latest_closed_ts > last_saved:
                                save_to_parquet(closed_df, symbol=symbol, timeframe=timeframe, raw_dir=target_raw_dir)
                                self._last_saved_ts[key] = latest_closed_ts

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
