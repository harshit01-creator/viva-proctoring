"""Background batched LLM refinement worker for non-blocking answer scoring."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_futures
import json
import logging
import threading
from typing import Any

from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import sessionmaker

from app.copied_indicator import evaluate_copied_indicator, has_cached_model_answer
from app.models import Answer, Session
from app.report import build_session_report
from app.scorer import refine_pending_concepts

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="viva-llm-refine")
_db_write_lock = threading.Lock()
_futures_lock = threading.Lock()
_active_futures: set[Future[None]] = set()


def _finalize_with_similarity_rules(
    question: dict[str, Any],
    initial_concepts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Ensure pending_llm concepts finalize cleanly using similarity state if an error occurs."""
    concepts_meta = question.get("concepts", [])
    max_marks = float(question.get("max_marks", 0))
    finalized: list[dict[str, Any]] = []
    for entry in initial_concepts:
        copied = dict(entry)
        if copied.get("via") == "pending_llm":
            copied["via"] = "fallback_similarity_error"
        finalized.append(copied)
    earned_marks = sum(
        float(concepts_meta[i].get("marks", 0))
        for i, entry in enumerate(finalized)
        if i < len(concepts_meta) and entry.get("covered")
    )
    return {
        "subject_score": round(min(earned_marks, max_marks), 2),
        "max_marks": max_marks,
        "concepts": finalized,
    }


def _refine_and_persist(
    bind: Engine | Connection,
    answer_id: int,
    session_id: str,
    question: dict[str, Any],
    initial_concepts: list[dict[str, Any]],
    pending_items: list[dict[str, Any]],
    transcript: str = "",
    comm_result: dict[str, Any] | None = None,
    speech_timing: dict[str, Any] | None = None,
) -> None:
    """Run batched LLM judge off the request path and atomically update Answer + report."""
    llm_refined = False
    if pending_items:
        try:
            final_score, llm_refined = refine_pending_concepts(
                question,
                initial_concepts,
                pending_items,
                refined_via="llm_refined",
            )
        except Exception as exc:
            logger.warning(
                "Background LLM refinement failed for answer %s; finalizing via similarity rules: %s",
                answer_id,
                exc,
            )
            final_score = _finalize_with_similarity_rules(question, initial_concepts)
            llm_refined = False
    else:
        final_score = None

    refreshed_indicator: dict[str, Any] | None = None
    if transcript and not has_cached_model_answer(str(question.get("q_id") or "")):
        try:
            refreshed_indicator = evaluate_copied_indicator(
                transcript,
                question,
                comm_result=comm_result,
                speech_timing=speech_timing,
                allow_live_ollama=True,
            )
        except Exception:
            refreshed_indicator = None

    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=bind)
    with _db_write_lock:
        worker_db = SessionFactory()
        try:
            ans = worker_db.get(Answer, answer_id)
            if ans is not None:
                if final_score is not None:
                    ans.subject_score = final_score["subject_score"]
                    ans.concepts_json = json.dumps(final_score["concepts"])
                    ans.refinement_status = "finalized"
                    ans.llm_refined = llm_refined
                if refreshed_indicator is not None:
                    ans.copied_indicator_json = json.dumps(refreshed_indicator)
                worker_db.flush()

            sess = worker_db.get(Session, session_id)
            if sess is not None:
                report_snapshot = build_session_report(worker_db, session_id)
                sess.report_json = json.dumps(report_snapshot)

            worker_db.commit()
        except Exception:
            worker_db.rollback()
            raise
        finally:
            worker_db.close()


def enqueue_answer_refinement(
    bind: Engine | Connection,
    answer_id: int,
    session_id: str,
    question: dict[str, Any],
    initial_concepts: list[dict[str, Any]],
    pending_items: list[dict[str, Any]],
    transcript: str = "",
    comm_result: dict[str, Any] | None = None,
    speech_timing: dict[str, Any] | None = None,
) -> Future[None]:
    """Schedule background batched LLM refinement without blocking the HTTP response."""
    future = _executor.submit(
        _refine_and_persist,
        bind,
        answer_id,
        session_id,
        question,
        [dict(c) for c in initial_concepts],
        [dict(p) for p in pending_items],
        transcript,
        dict(comm_result) if comm_result else None,
        dict(speech_timing) if speech_timing else None,
    )
    with _futures_lock:
        _active_futures.add(future)

    def _cleanup(done_future: Future[None]) -> None:
        with _futures_lock:
            _active_futures.discard(done_future)

    future.add_done_callback(_cleanup)
    return future


def wait_for_refinements(timeout: float = 30.0) -> bool:
    """Wait until all currently scheduled background refinements complete."""
    while True:
        with _futures_lock:
            snapshot = list(_active_futures)
        if not snapshot:
            return True
        done, not_done = wait_futures(snapshot, timeout=timeout)
        if not_done:
            return False
        for fut in done:
            fut.result()
