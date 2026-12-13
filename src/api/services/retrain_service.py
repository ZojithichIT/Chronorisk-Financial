"""Background model retraining and zero-downtime artifact hot-reload manager."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import threading
from typing import Any
import uuid

from src.api.services.risk_service import RiskService
from src.evaluation.run_walk_forward import run_walk_forward
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RetrainJobRecord:
    """State record for a background walk-forward retraining job."""

    job_id: str
    symbol: str
    timeframe: str
    model: str
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    message: str = ""


class RetrainManager:
    """Coordinates deduplicated background retraining and hot-reloads RiskService artifacts."""

    def __init__(self, max_history: int = 20) -> None:
        self._max_history = max_history
        self._lock = threading.Lock()
        self._jobs: dict[str, RetrainJobRecord] = {}
        self._order: list[str] = []
        self._active_keys: dict[tuple[str, str, str], str] = {}

    def trigger(
        self,
        symbol: str,
        timeframe: str,
        model: str,
        service: RiskService,
        runner: Callable[..., Any] | None = None,
    ) -> tuple[RetrainJobRecord, bool]:
        """Start background retraining unless an identical job is already running."""
        resolved_model = "all" if model == "ensemble" else model
        key = (symbol, timeframe, resolved_model)

        with self._lock:
            existing_id = self._active_keys.get(key)
            if existing_id is not None and existing_id in self._jobs:
                return self._jobs[existing_id], False

            job_id = uuid.uuid4().hex[:10]
            record = RetrainJobRecord(
                job_id=job_id,
                symbol=symbol,
                timeframe=timeframe,
                model=resolved_model,
                status="running",
                started_at=datetime.now(timezone.utc),
                message=f"Retraining {symbol} ({timeframe}, {resolved_model}) in background.",
            )
            self._jobs[job_id] = record
            self._order.insert(0, job_id)
            self._active_keys[key] = job_id
            while len(self._order) > self._max_history:
                old_id = self._order.pop()
                self._jobs.pop(old_id, None)

        train_fn = runner or run_walk_forward

        def _worker() -> None:
            try:
                train_fn(
                    symbol=symbol,
                    timeframe=timeframe,
                    model_choice=resolved_model,
                    horizon=1,
                    raw_dir=service.raw_dir,
                    artifacts_dir=service.artifacts_dir,
                )
                loaded = service.load_artifacts()
                with self._lock:
                    record.status = "completed"
                    record.finished_at = datetime.now(timezone.utc)
                    record.message = f"Completed and hot-reloaded {len(loaded)} artifact(s)."
            except Exception as exc:
                logger.exception("Background retrain failed for %s (%s, %s).", symbol, timeframe, resolved_model)
                with self._lock:
                    record.status = "failed"
                    record.finished_at = datetime.now(timezone.utc)
                    record.message = f"Retrain failed: {exc}"
            finally:
                with self._lock:
                    self._active_keys.pop(key, None)

        thread = threading.Thread(target=_worker, name=f"retrain-{job_id}", daemon=True)
        thread.start()
        return record, True

    def list_jobs(self) -> list[RetrainJobRecord]:
        """Return recent retrain jobs, newest first."""
        with self._lock:
            return [self._jobs[jid] for jid in self._order if jid in self._jobs]
