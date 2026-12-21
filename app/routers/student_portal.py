"""Student-only portal (/student), student metadata API (/api/student/me), and exam UI (/exam)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session as OrmSession

from app.auth import require_student_portal
from app.database import get_db
from app.flow import load_questions_for_set
from app.models import Answer, QuestionSet, Session as VivaSession, Student
from app.question_sets import format_set_display, resolve_effective_question_set
from app.report import build_session_report, load_report_config

router = APIRouter(tags=["student-portal"], dependencies=[Depends(require_student_portal)])
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _compute_student_portal_status(student: Student, latest_session: VivaSession | None) -> tuple[str, bool, bool]:
    """Return plain-English (status_label, can_start_exam, exam_submitted)."""
    if bool(getattr(student, "face_locked", False)):
        return "Locked, ask your instructor", False, False

    if latest_session is not None and latest_session.status == "active":
        return "In progress", True, False

    attempt_used = bool(getattr(student, "attempt_used", False))
    if latest_session is not None and attempt_used:
        if latest_session.status == "terminated_violations":
            return "Terminated for violations", False, True
        if latest_session.status == "completed":
            return "Completed", False, True
        return "Locked, ask your instructor", False, False

    if attempt_used:
        return "Locked, ask your instructor", False, False

    now = datetime.now(timezone.utc)
    win_end = student.window_end
    if win_end is not None:
        win_end_utc = win_end.replace(tzinfo=timezone.utc) if win_end.tzinfo is None else win_end.astimezone(timezone.utc)
        if now > win_end_utc:
            return "Locked, ask your instructor", False, False

    return "Not started", True, False


@router.get("/student", response_class=HTMLResponse)
def student_portal_page() -> HTMLResponse:
    """Serve the student landing portal (rules, camera/mic test, status, Start exam button)."""
    return HTMLResponse(content=(STATIC_DIR / "student_portal.html").read_text(encoding="utf-8"))


@router.get("/exam", response_class=HTMLResponse)
def student_exam_page() -> HTMLResponse:
    """Serve the locked live viva exam page (requires student cookie)."""
    return HTMLResponse(content=(STATIC_DIR / "session_demo.html").read_text(encoding="utf-8"))


@router.get("/api/student/me")
def get_student_portal_info(
    student_id: str = Depends(require_student_portal),
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Return assigned paper, attempt, plain-words status, rules, and conditionally released scores."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Student account not found.")

    eff_qs, is_auto = resolve_effective_question_set(db, student.question_set_id)
    eff_qset_id = eff_qs.id if eff_qs is not None else (student.question_set_id or "")
    qset_label, qset_ver = format_set_display(eff_qs, eff_qset_id)
    if is_auto:
        paper_display = f"{qset_label} (auto)"
    elif qset_ver > 1:
        paper_display = f"{qset_label} (v{qset_ver})"
    else:
        paper_display = qset_label

    questions = load_questions_for_set(eff_qset_id, db=db)

    latest_session = (
        db.query(VivaSession)
        .filter(VivaSession.student_id == student.id, VivaSession.status != "blocked")
        .order_by(VivaSession.started_at.desc())
        .first()
    )
    status_label, can_start_exam, exam_submitted = _compute_student_portal_status(student, latest_session)
    risk_cfg = load_report_config()
    results_released = bool(getattr(student, "results_released", False))

    payload: dict[str, Any] = {
        "student_id": student.id,
        "name": student.name,
        "question_set_id": eff_qset_id,
        "question_set_label": qset_label,
        "question_set_version": qset_ver,
        "question_set_is_auto": is_auto,
        "question_paper_display": paper_display,
        "question_count": len(questions),
        "attempt_number": int(getattr(student, "current_attempt_number", 1) or 1),
        "max_attempts": int(getattr(student, "max_attempts", 2) or 2),
        "status_label": status_label,
        "can_start_exam": can_start_exam,
        "exam_submitted": exam_submitted,
        "results_released": results_released,
        "rules": {
            "fullscreen_lock": True,
            "max_violations": int(risk_cfg.max_violations),
            "warn_at": max(1, int(risk_cfg.max_violations) - 2),
            "beeps": True,
            "camera_and_mic_required": True,
            "face_check_required": True,
        },
        "released_results": None,
    }

    if results_released and latest_session is not None and latest_session.status in ("completed", "terminated_violations"):
        rep = build_session_report(db, latest_session.id)
        payload["released_results"] = {
            "status": rep["status"],
            "subject_score_total": float(rep.get("subject_score_total", 0.0)),
            "communication_score_avg": float(rep.get("communication_score_avg", 0.0)),
            "refinement_status": rep.get("refinement_status", "finalized"),
            "per_question": [
                {
                    "question_id": q.get("question_id", ""),
                    "question": q.get("question", ""),
                    "marks": q.get("marks", 0.0),
                    "comm_score": q.get("comm_score", 0.0),
                    "concepts_covered": q.get("concepts_covered", []),
                    "concepts_missed": q.get("concepts_missed", []),
                }
                for q in (rep.get("per_question") or [])
            ],
        }

    return payload
