"""Webhook risk alerting service with per-symbol cooldown for VaR breaches and model drift."""

from __future__ import annotations

from collections.abc import Callable
import threading
import time
from typing import Any

import httpx

from src.utils.logging import get_logger

logger = get_logger(__name__)


def _default_post(url: str, payload: dict[str, Any]) -> Any:
    return httpx.post(url, json=payload, timeout=5.0)


class RiskAlertService:
    """Dispatches non-blocking webhook alerts (Discord/Slack compatible) with cooldown."""

    def __init__(
        self,
        webhook_url: str | None = None,
        cooldown_seconds: int = 900,
        post_fn: Callable[[str, dict[str, Any]], Any] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.webhook_url = (webhook_url or "").strip() or None
        self.cooldown_seconds = max(0, int(cooldown_seconds))
        self._post_fn = post_fn or _default_post
        self._clock_fn = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._last_sent: dict[tuple[str, str], float] = {}

    def notify(
        self,
        symbol: str,
        alert_type: str,
        severity: str,
        title: str,
        message: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Send a webhook alert if configured and outside cooldown; never raises."""
        if not self.webhook_url:
            return False

        key = (symbol.upper(), alert_type)
        now = float(self._clock_fn())
        with self._lock:
            prev = self._last_sent.get(key)
            if prev is not None and (now - prev) < self.cooldown_seconds:
                return False
            self._last_sent[key] = now

        summary_text = f"[{severity.upper()}] {title} ({symbol}): {message}"
        payload = {
            "content": summary_text,
            "text": summary_text,
            "chronorisk": {
                "symbol": symbol,
                "alert_type": alert_type,
                "severity": severity,
                "title": title,
                "message": message,
                "metadata": metadata or {},
            },
        }
        try:
            self._post_fn(self.webhook_url, payload)
            return True
        except Exception as exc:
            logger.warning("Failed to dispatch webhook alert for %s (%s): %s", symbol, alert_type, exc)
            return False
