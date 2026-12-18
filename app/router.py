"""Adaptive Resource Router (PS1 integration) using psutil metrics and LRU caching."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

import psutil
from pydantic import BaseModel, Field

from app.database import SessionLocal
from app.models import Session

RouteTarget = Literal["full_llm", "similarity_fallback", "cache", "queue"]

DEFAULT_CONFIG_PATH = Path("data/router_config.json")


class RouterConfig(BaseModel):
    """Configurable thresholds and bounds for adaptive resource routing."""

    full_llm_max_ram_percent: float = Field(default=70.0, ge=0.0, le=100.0)
    full_llm_max_cpu_percent: float = Field(default=70.0, ge=0.0, le=100.0)
    fallback_max_ram_percent: float = Field(default=85.0, ge=0.0, le=100.0)
    fallback_max_cpu_percent: float = Field(default=85.0, ge=0.0, le=100.0)
    queue_max_wait_seconds: float = Field(default=2.0, gt=0.0)
    queue_max_size: int = Field(default=16, ge=1)
    cache_max_size: int = Field(default=128, ge=1)
    cache_similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    decision_history_limit: int = Field(default=20, ge=1)
    cpu_sample_interval_seconds: float = Field(default=0.0, ge=0.0)


def load_router_config(config_path: Path = DEFAULT_CONFIG_PATH) -> RouterConfig:
    """Load router configuration from JSON file or fall back to defaults."""
    if not config_path.exists():
        return RouterConfig()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return RouterConfig.model_validate(raw)


def _normalize_text(value: str) -> str:
    """Normalize text for deterministic question and answer similarity matching."""
    return " ".join(value.lower().split())


class AnswerLRUCache:
    """In-memory LRU cache matching identical questions with similar prior answers."""

    def __init__(self, max_size: int = 128, similarity_threshold: float = 0.85) -> None:
        """Initialize bounded LRU cache storage."""
        self.max_size = max_size
        self.similarity_threshold = similarity_threshold
        self._entries: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        """Return number of cached question-answer entries."""
        with self._lock:
            return len(self._entries)

    def lookup(self, question: str, answer: str) -> tuple[bool, Any, float]:
        """Search for the same question with a similar prior answer and update LRU order."""
        norm_q = _normalize_text(question)
        norm_a = _normalize_text(answer)
        if not norm_q or not norm_a:
            return False, None, 0.0

        with self._lock:
            best_key: tuple[str, str] | None = None
            best_ratio = 0.0
            for key in reversed(self._entries):
                cached_q, cached_a = key
                if cached_q != norm_q:
                    continue
                ratio = SequenceMatcher(None, cached_a, norm_a).ratio()
                if ratio >= self.similarity_threshold and ratio > best_ratio:
                    best_key = key
                    best_ratio = ratio
                    if ratio == 1.0:
                        break
            if best_key is None:
                return False, None, 0.0
            self._entries.move_to_end(best_key)
            return True, self._entries[best_key], round(best_ratio, 4)

    def put(self, question: str, answer: str, result: Any) -> None:
        """Store or refresh a question-answer result while enforcing max_size."""
        norm_q = _normalize_text(question)
        norm_a = _normalize_text(answer)
        if not norm_q or not norm_a:
            return

        key = (norm_q, norm_a)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = result
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)


def _count_active_sessions() -> int:
    """Count currently active sessions stored in SQLite."""
    db = SessionLocal()
    try:
        return db.query(Session).filter(Session.status == "active").count()
    except Exception:
        return 0
    finally:
        db.close()


class AdaptiveRouter:
    """Selects execution strategy based on live system load and answer cache."""

    def __init__(
        self,
        config: RouterConfig | None = None,
        config_path: Path = DEFAULT_CONFIG_PATH,
        session_counter: Callable[[], int] | None = None,
    ) -> None:
        """Initialize router configuration, LRU cache, queue, and decision history."""
        self.config = config or load_router_config(config_path)
        self.cache = AnswerLRUCache(
            max_size=self.config.cache_max_size,
            similarity_threshold=self.config.cache_similarity_threshold,
        )
        self._history: deque[dict[str, Any]] = deque(maxlen=self.config.decision_history_limit)
        self._history_lock = threading.Lock()
        self._session_counter = session_counter
        self._queue: asyncio.Queue[int] | None = None
        self._queued_count = 0

    def _get_queue(self) -> asyncio.Queue[int]:
        """Lazily create the bounded asyncio queue in the active event loop."""
        if self._queue is None:
            self._queue = asyncio.Queue(maxsize=self.config.queue_max_size)
        return self._queue

    def get_queue_length(self) -> int:
        """Return current number of items waiting in the short asyncio queue."""
        if self._queue is not None:
            return max(self._queue.qsize(), self._queued_count)
        return self._queued_count

    def collect_metrics(self, active_sessions: int | None = None) -> dict[str, Any]:
        """Sample RAM %, CPU %, active session count, and queue length via psutil."""
        ram_percent = float(psutil.virtual_memory().percent)
        cpu_percent = float(
            psutil.cpu_percent(interval=self.config.cpu_sample_interval_seconds)
        )
        sessions = (
            active_sessions
            if active_sessions is not None
            else (
                self._session_counter()
                if self._session_counter is not None
                else _count_active_sessions()
            )
        )
        return {
            "ram_percent": round(ram_percent, 2),
            "cpu_percent": round(cpu_percent, 2),
            "active_sessions": int(sessions),
            "queue_length": int(self.get_queue_length()),
            "cache_size": len(self.cache),
        }

    def _select_route_from_metrics(self, metrics: dict[str, Any]) -> tuple[RouteTarget, str]:
        """Choose target route and human-readable reasoning from resource metrics."""
        ram = metrics["ram_percent"]
        cpu = metrics["cpu_percent"]
        cfg = self.config

        if ram > cfg.fallback_max_ram_percent or cpu > cfg.fallback_max_cpu_percent:
            return (
                "queue",
                f"High load (RAM {ram:.1f}%, CPU {cpu:.1f}% > "
                f"{cfg.fallback_max_ram_percent:.0f}%/{cfg.fallback_max_cpu_percent:.0f}%); "
                f"routing to bounded queue (wait <= {cfg.queue_max_wait_seconds:.1f}s).",
            )

        if ram < cfg.full_llm_max_ram_percent and cpu < cfg.full_llm_max_cpu_percent:
            return (
                "full_llm",
                f"Normal load (RAM {ram:.1f}% < {cfg.full_llm_max_ram_percent:.0f}%, "
                f"CPU {cpu:.1f}% < {cfg.full_llm_max_cpu_percent:.0f}%); routing to full LLM.",
            )

        return (
            "similarity_fallback",
            f"Moderate load (RAM {ram:.1f}%, CPU {cpu:.1f}% within fallback band); "
            "routing to similarity-only fallback.",
        )

    def _record_decision(
        self,
        task_type: str,
        routed_to: RouteTarget,
        reasoning: str,
        latency_ms: float,
        metrics: dict[str, Any],
    ) -> None:
        """Append routing decision to bounded history buffer."""
        entry = {
            "task_type": task_type,
            "routed_to": routed_to,
            "reasoning": reasoning,
            "latency_ms": latency_ms,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ram_percent": metrics["ram_percent"],
            "cpu_percent": metrics["cpu_percent"],
            "active_sessions": metrics["active_sessions"],
            "queue_length": metrics["queue_length"],
        }
        with self._history_lock:
            self._history.append(entry)

    def route_request(
        self,
        task_type: str,
        question: str | None = None,
        answer: str | None = None,
        active_sessions: int | None = None,
    ) -> dict[str, Any]:
        """Determine route for a heavy task and return route, reasoning, and latency_ms."""
        started = time.perf_counter()
        metrics = self.collect_metrics(active_sessions=active_sessions)

        if question is not None and answer is not None:
            hit, _, similarity = self.cache.lookup(question, answer)
            if hit:
                routed_to: RouteTarget = "cache"
                reasoning = (
                    f"LRU cache hit for '{task_type}' "
                    f"(answer similarity {similarity:.2f} >= "
                    f"{self.config.cache_similarity_threshold:.2f})."
                )
                latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                self._record_decision(task_type, routed_to, reasoning, latency_ms, metrics)
                return {
                    "routed_to": routed_to,
                    "reasoning": reasoning,
                    "latency_ms": latency_ms,
                }

        routed_to, reasoning = self._select_route_from_metrics(metrics)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        self._record_decision(task_type, routed_to, reasoning, latency_ms, metrics)
        return {
            "routed_to": routed_to,
            "reasoning": reasoning,
            "latency_ms": latency_ms,
        }

    async def enqueue_task(self, work: Callable[[], Awaitable[Any]]) -> Any:
        """Execute an async task through the short bounded queue with configurable max wait."""
        queue = self._get_queue()
        self._queued_count += 1
        try:
            await asyncio.wait_for(queue.put(1), timeout=self.config.queue_max_wait_seconds)
            try:
                return await asyncio.wait_for(
                    work(),
                    timeout=self.config.queue_max_wait_seconds,
                )
            finally:
                queue.get_nowait()
                queue.task_done()
        finally:
            self._queued_count = max(0, self._queued_count - 1)

    def get_status(self) -> dict[str, Any]:
        """Return current psutil resource metrics and the last N routing decisions."""
        metrics = self.collect_metrics()
        with self._history_lock:
            decisions = list(self._history)
        return {
            "metrics": metrics,
            "recent_decisions": decisions,
        }


default_router = AdaptiveRouter()


def route_request(
    task_type: str,
    question: str | None = None,
    answer: str | None = None,
    active_sessions: int | None = None,
) -> dict[str, Any]:
    """Route a task using the shared AdaptiveRouter instance."""
    return default_router.route_request(
        task_type=task_type,
        question=question,
        answer=answer,
        active_sessions=active_sessions,
    )
