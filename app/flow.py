"""Adaptive viva question flow manager backed by instructor-uploaded question sets (zero sample seed)."""

from __future__ import annotations

import json
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.scorer import DEFAULT_QUESTION_BANK_PATH, _row_to_question_dict, get_question_by_id, load_question_bank

DEFAULT_QUESTION_SETS_PATH = Path("data/question_sets.json")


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


def load_question_set_definitions(
    sets_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load optional JSON question-set definitions when explicitly present (tests/fixtures)."""
    resolved_sets = sets_path if sets_path is not None else DEFAULT_QUESTION_SETS_PATH
    defs: dict[str, dict[str, Any]] = {}
    if resolved_sets.is_file():
        raw = json.loads(resolved_sets.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for key, item in raw.items():
                if isinstance(item, dict):
                    defs[str(key).strip().lower()] = {
                        "label": str(item.get("label") or key),
                        "questions": item.get("questions"),
                        "shuffle": bool(item.get("shuffle", False)),
                    }
    return defs


def get_available_question_sets(
    sets_path: Path | None = None,
    bank_path: Path | None = None,
    db: Any = None,
) -> list[dict[str, Any]]:
    """List question sets from SQLite (or explicit JSON fixture files)."""
    resolved_sets = sets_path if sets_path is not None else DEFAULT_QUESTION_SETS_PATH
    resolved_bank = bank_path if bank_path is not None else DEFAULT_QUESTION_BANK_PATH
    if resolved_sets.is_file() and resolved_bank.is_file():
        defs = load_question_set_definitions(resolved_sets)
        total_bank = len(load_question_bank(resolved_bank))
        items: list[dict[str, Any]] = []
        for set_id, cfg in defs.items():
            q_list = cfg.get("questions")
            count = len(q_list) if isinstance(q_list, list) else total_bank
            items.append(
                {
                    "id": set_id,
                    "label": cfg.get("label", set_id),
                    "count": count,
                    "shuffle": bool(cfg.get("shuffle", False)),
                }
            )
        return items

    from app.database import SessionLocal
    from app.default_questions import DEFAULT_VIVA_SET_ID
    from app.models import Question, QuestionSet, Session as VivaSession, Student
    from app.question_sets import format_set_display

    owns = db is None
    session_db = db or SessionLocal()
    try:
        sets = session_db.query(QuestionSet).order_by(QuestionSet.created_at.desc(), QuestionSet.id.asc()).all()
        items = []
        for qs in sets:
            q_rows = session_db.query(Question.max_marks).filter(Question.question_set_id == qs.id).all()
            cnt = len(q_rows)
            total_marks = round(sum(float(r[0] or 0.0) for r in q_rows), 2)
            stu_cnt = session_db.query(Student.id).filter(Student.question_set_id == qs.id).count()
            locked = (
                session_db.query(VivaSession.id)
                .filter(VivaSession.question_set_id == qs.id, VivaSession.status != "blocked")
                .first()
                is not None
            )
            lbl, ver = format_set_display(qs, qs.id)
            items.append(
                {
                    "id": qs.id,
                    "label": lbl,
                    "version": ver,
                    "count": int(cnt),
                    "total_marks": total_marks,
                    "students_assigned": int(stu_cnt),
                    "locked": locked,
                    "is_default": qs.id == DEFAULT_VIVA_SET_ID,
                    "shuffle": bool(qs.shuffle),
                }
            )
        return items
    except Exception:
        return []
    finally:
        if owns:
            session_db.close()


def load_questions_for_set(
    question_set_id: str,
    bank_path: Path | None = None,
    *,
    shuffle: bool | None = None,
    seed: str | None = None,
    sets_path: Path | None = None,
    db: Any = None,
) -> list[dict[str, Any]]:
    """Load and order questions matching question_set_id from DB (or explicit fixture files)."""
    resolved_bank = bank_path if bank_path is not None else DEFAULT_QUESTION_BANK_PATH
    resolved_sets = sets_path if sets_path is not None else DEFAULT_QUESTION_SETS_PATH
    key = question_set_id.strip().lower()
    ordered: list[dict[str, Any]] = []
    set_shuffle = False

    if resolved_bank.is_file():
        bank = load_question_bank(resolved_bank)
        if not bank:
            return []
        defs = load_question_set_definitions(resolved_sets)
        if key in defs:
            cfg = defs[key]
            allowed = cfg.get("questions")
            set_shuffle = bool(cfg.get("shuffle", False))
            if allowed is None:
                ordered = list(bank)
            else:
                by_id = {q["q_id"]: q for q in bank}
                ordered = [by_id[qid] for qid in allowed if qid in by_id]
        elif "," in question_set_id:
            requested = [part.strip() for part in question_set_id.split(",") if part.strip()]
            by_id = {q["q_id"]: q for q in bank}
            matched = [by_id[qid] for qid in requested if qid in by_id]
            ordered = matched if matched else list(bank)
        else:
            ordered = list(bank)
    else:
        from app.database import SessionLocal
        from app.models import Question, QuestionSet

        owns = db is None
        session_db = db or SessionLocal()
        try:
            qs_rows = session_db.query(QuestionSet).all()
            matched_qs = next((s for s in qs_rows if s.id.lower() == key), None)
            if matched_qs is not None:
                set_shuffle = bool(matched_qs.shuffle)
                q_rows = (
                    session_db.query(Question)
                    .filter(Question.question_set_id == matched_qs.id)
                    .order_by(Question.order_index.asc(), Question.id.asc())
                    .all()
                )
                ordered = [_row_to_question_dict(r) for r in q_rows]
            elif "," in question_set_id:
                requested = [part.strip() for part in question_set_id.split(",") if part.strip()]
                q_rows = (
                    session_db.query(Question)
                    .filter(Question.q_id.in_(requested))
                    .order_by(Question.id.asc())
                    .all()
                )
                by_qid: dict[str, dict[str, Any]] = {}
                for row in q_rows:
                    if row.q_id not in by_qid:
                        by_qid[row.q_id] = _row_to_question_dict(row)
                ordered = [by_qid[qid] for qid in requested if qid in by_qid]
            elif key in ("all", "default"):
                q_rows = session_db.query(Question).order_by(Question.order_index.asc(), Question.id.asc()).all()
                seen_qids: set[str] = set()
                for row in q_rows:
                    if row.q_id not in seen_qids:
                        seen_qids.add(row.q_id)
                        ordered.append(_row_to_question_dict(row))
            else:
                ordered = []
        except Exception:
            ordered = []
        finally:
            if owns:
                session_db.close()

    should_shuffle = set_shuffle if shuffle is None else bool(shuffle)
    if should_shuffle and ordered:
        ordered = list(ordered)
        rng = random.Random(str(seed or question_set_id))
        rng.shuffle(ordered)
    return ordered


def init_session_flow(
    session_id: str,
    question_set_id: str,
    bank_path: Path | None = None,
    *,
    shuffle: bool | None = None,
    sets_path: Path | None = None,
    db: Any = None,
) -> dict[str, Any] | None:
    """Initialize flow state for a session using fixed/seeded paper order and return first question."""
    questions = load_questions_for_set(
        question_set_id,
        bank_path=bank_path,
        shuffle=shuffle,
        seed=session_id,
        sets_path=sets_path,
        db=db,
    )
    with _flow_lock:
        _flow_states[session_id] = SessionFlowState(
            question_set_id=question_set_id,
            questions=questions,
            current_index=0,
            finished=len(questions) == 0,
        )
    return questions[0] if questions else None


def get_session_question_order(session_id: str) -> list[str]:
    """Return ordered question IDs assigned to a session."""
    with _flow_lock:
        state = _flow_states.get(session_id)
        if state is None:
            return []
        return [str(q["q_id"]) for q in state.questions]


def restore_session_flow(
    session_id: str,
    question_set_id: str,
    ordered_q_ids: list[str],
    answered_q_ids: list[str] | None = None,
    bank_path: Path | None = None,
    db: Any = None,
) -> SessionFlowState:
    """Rebuild in-memory flow state deterministically from stored question order and answers."""
    bank = load_question_bank(bank_path, db=db)
    by_id = {q["q_id"]: q for q in bank}
    questions = [by_id[qid] for qid in ordered_q_ids if qid in by_id]
    if not questions:
        questions = load_questions_for_set(question_set_id, bank_path=bank_path, seed=session_id, db=db)

    answered = list(answered_q_ids or [])
    followup_used: set[str] = set()
    idx = 0
    seen_counts: dict[str, int] = {}
    for qid in answered:
        seen_counts[qid] = seen_counts.get(qid, 0) + 1
    while idx < len(questions):
        qid = str(questions[idx]["q_id"])
        cnt = seen_counts.get(qid, 0)
        if cnt == 0:
            break
        if cnt >= 2:
            followup_used.add(qid)
        idx += 1

    state = SessionFlowState(
        question_set_id=question_set_id,
        questions=questions,
        current_index=idx,
        followup_used_for_question=followup_used,
        finished=idx >= len(questions),
    )
    with _flow_lock:
        _flow_states[session_id] = state
    return state


def _get_or_init_state(
    session_id: str,
    question_set_id: str,
    bank_path: Path | None,
    db: Any = None,
) -> SessionFlowState:
    """Return existing session flow state or initialize it lazily."""
    if session_id not in _flow_states:
        questions = load_questions_for_set(question_set_id, bank_path=bank_path, seed=session_id, db=db)
        _flow_states[session_id] = SessionFlowState(
            question_set_id=question_set_id,
            questions=questions,
            current_index=0,
            finished=len(questions) == 0,
        )
    return _flow_states[session_id]


def get_expected_question_id(
    session_id: str,
    question_set_id: str = "",
    bank_path: Path | None = None,
    db: Any = None,
) -> tuple[str | None, bool]:
    """Return (expected_question_id, is_finished) enforcing fixed paper progression."""
    with _flow_lock:
        state = _get_or_init_state(session_id, question_set_id, bank_path, db=db)
        if state.finished or state.current_index >= len(state.questions):
            return None, True
        return str(state.questions[state.current_index]["q_id"]), False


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
    question_set_id: str = "",
    bank_path: Path | None = None,
    db: Any = None,
) -> dict[str, Any]:
    """Determine next question or follow-up after scoring an answer."""
    with _flow_lock:
        state = _get_or_init_state(session_id, question_set_id, bank_path, db=db)
        question = next(
            (q for q in state.questions if q.get("q_id") == question_id),
            None,
        ) or get_question_by_id(question_id, path=bank_path, db=db, question_set_id=question_set_id)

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
