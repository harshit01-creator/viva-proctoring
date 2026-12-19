"""Adaptive viva question flow manager with targeted follow-up support."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.scorer import DEFAULT_QUESTION_BANK_PATH, get_question_by_id, load_question_bank

QUESTION_SETS: dict[str, list[str] | None] = {
    "dbms": None,
    "all": None,
    "default": None,
    "dbms-quick": ["DBMS-01", "DBMS-02"],
    "dbms-set-1": ["DBMS-01", "DBMS-02", "DBMS-03"],
    "dbms-core": ["DBMS-01", "DBMS-02", "DBMS-03", "DBMS-04", "DBMS-05"],
}


@dataclass
class SessionFlowState:
    """In-memory progression state for an active viva session."""

    question_set_id: str
    questions: list[dict[str, Any]]
    current_index: int = 0
    followup_used_for_question: set[str] = field(default_factory=set)
    finished: bool = False


_flow_lock = threading.Lock()
_flow_states: dict[str, SessionFlowState] = {}


def reset_flow_state(session_id: str | None = None) -> None:
    """Clear stored flow state for one session or all sessions."""
    with _flow_lock:
        if session_id is None:
            _flow_states.clear()
        else:
            _flow_states.pop(session_id, None)


def load_questions_for_set(
    question_set_id: str,
    bank_path: Path = DEFAULT_QUESTION_BANK_PATH,
) -> list[dict[str, Any]]:
    """Load and order questions matching a question_set_id."""
    bank = load_question_bank(bank_path)
    if not bank:
        return []

    key = question_set_id.strip().lower()
    if key in QUESTION_SETS:
        allowed = QUESTION_SETS[key]
        if allowed is None:
            return bank
        by_id = {q["q_id"]: q for q in bank}
        return [by_id[qid] for qid in allowed if qid in by_id]

    if "," in question_set_id:
        requested = [part.strip() for part in question_set_id.split(",") if part.strip()]
        by_id = {q["q_id"]: q for q in bank}
        matched = [by_id[qid] for qid in requested if qid in by_id]
        if matched:
            return matched

    return bank


def init_session_flow(
    session_id: str,
    question_set_id: str,
    bank_path: Path = DEFAULT_QUESTION_BANK_PATH,
) -> dict[str, Any] | None:
    """Initialize flow state for a session and return its first question dictionary."""
    questions = load_questions_for_set(question_set_id, bank_path=bank_path)
    with _flow_lock:
        _flow_states[session_id] = SessionFlowState(
            question_set_id=question_set_id,
            questions=questions,
            current_index=0,
            finished=len(questions) == 0,
        )
    return questions[0] if questions else None


def _get_or_init_state(
    session_id: str,
    question_set_id: str,
    bank_path: Path,
) -> SessionFlowState:
    """Return existing session flow state or initialize it lazily."""
    if session_id not in _flow_states:
        questions = load_questions_for_set(question_set_id, bank_path=bank_path)
        _flow_states[session_id] = SessionFlowState(
            question_set_id=question_set_id,
            questions=questions,
            current_index=0,
            finished=len(questions) == 0,
        )
    return _flow_states[session_id]


def _find_first_missed_followup(
    question: dict[str, Any],
    score_result: dict[str, Any],
) -> str | None:
    """Return the follow-up prompt for the first missed concept if one exists."""
    concept_defs = {str(c["id"]): c for c in question.get("concepts", [])}
    for item in score_result.get("concepts", []):
        if item.get("covered"):
            continue
        c_def = concept_defs.get(str(item.get("id")))
        if c_def and str(c_def.get("followup", "")).strip():
            return str(c_def["followup"]).strip()
    return None


def advance_flow(
    session_id: str,
    question_id: str,
    score_result: dict[str, Any],
    question_set_id: str = "dbms",
    bank_path: Path = DEFAULT_QUESTION_BANK_PATH,
) -> dict[str, Any]:
    """Determine next question or follow-up after scoring an answer.

    Returns {"next_question": str | None, "next_question_id": str | None,
             "is_followup": bool, "finished": bool}.
    """
    with _flow_lock:
        state = _get_or_init_state(session_id, question_set_id, bank_path)
        question = next(
            (q for q in state.questions if q.get("q_id") == question_id),
            None,
        ) or get_question_by_id(question_id, path=bank_path)

        max_marks = float(score_result.get("max_marks", 0))
        subject_score = float(score_result.get("subject_score", 0))
        below_half = max_marks > 0.0 and (subject_score / max_marks) < 0.50

        if (
            question is not None
            and below_half
            and question_id not in state.followup_used_for_question
        ):
            followup = _find_first_missed_followup(question, score_result)
            if followup is not None:
                state.followup_used_for_question.add(question_id)
                return {
                    "next_question": followup,
                    "next_question_id": question_id,
                    "is_followup": True,
                    "finished": False,
                }

        # Advance past the answered question (max 1 follow-up per question already enforced).
        matched_idx = next(
            (i for i, q in enumerate(state.questions) if q.get("q_id") == question_id),
            None,
        )
        if matched_idx is not None:
            state.current_index = max(state.current_index + 1, matched_idx + 1)
        else:
            state.current_index += 1

        if state.current_index < len(state.questions):
            next_q = state.questions[state.current_index]
            return {
                "next_question": next_q["question"],
                "next_question_id": next_q["q_id"],
                "is_followup": False,
                "finished": False,
            }

        state.finished = True
        return {
            "next_question": None,
            "next_question_id": None,
            "is_followup": False,
            "finished": True,
        }
