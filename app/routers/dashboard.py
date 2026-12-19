"""Instructor dashboard, live webcam/mic demo pages, and session list endpoint."""

from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session as OrmSession

from app.database import get_db
from app.models import Answer, Incident, Session, Student
from app.report import (
    compute_overall_risk,
    get_incident_category,
    load_report_config,
    summarize_browser_integrity,
)
from app.schemas import SessionSummaryOut

router = APIRouter(tags=["dashboard"])

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@router.get("/sessions", response_model=list[SessionSummaryOut])
def list_sessions(db: OrmSession = Depends(get_db)) -> list[SessionSummaryOut]:
    """Return all recorded viva sessions ordered newest first with risk summaries."""
    cfg = load_report_config()
    sessions = db.query(Session).order_by(Session.started_at.desc()).all()
    summaries: list[SessionSummaryOut] = []

    for sess in sessions:
        student = db.get(Student, sess.student_id)
        answers = db.query(Answer).filter(Answer.session_id == sess.id).all()
        incidents = db.query(Incident).filter(Incident.session_id == sess.id).order_by(Incident.id.asc()).all()
        incident_count = len(incidents)
        raw_vcount = getattr(sess, "violation_count", None)
        violation_count = int(raw_vcount) if raw_vcount is not None and raw_vcount > 0 else incident_count
        grouped_flags = list(dict.fromkeys(get_incident_category(inc.type) for inc in incidents))
        browser_summary = summarize_browser_integrity(incidents)

        subject_total = round(
            sum(float(a.subject_score) for a in answers if a.subject_score is not None),
            2,
        )
        comm_scores = [float(a.comm_score) for a in answers if a.comm_score is not None]
        comm_avg = round(sum(comm_scores) / len(comm_scores), 2) if comm_scores else 0.0
        any_pending = any(
            (getattr(a, "refinement_status", "finalized") or "finalized") == "pending"
            for a in answers
        )
        llm_refined_count = sum(1 for a in answers if bool(getattr(a, "llm_refined", False)))

        summaries.append(
            SessionSummaryOut(
                session_id=sess.id,
                student_id=sess.student_id,
                student_name=student.name if student else f"Student {sess.student_id}",
                question_set_id=sess.question_set_id,
                status=sess.status,
                identity_verified=bool(sess.identity_verified),
                started_at=sess.started_at.isoformat(),
                ended_at=sess.ended_at.isoformat() if sess.ended_at else None,
                subject_score_total=subject_total,
                communication_score_avg=comm_avg,
                incident_count=incident_count,
                violation_count=violation_count,
                max_violations=int(cfg.max_violations),
                termination_reason=getattr(sess, "termination_reason", None),
                grouped_flags=grouped_flags,
                browser_integrity=browser_summary,
                overall_risk=compute_overall_risk(
                    max(incident_count, violation_count),
                    cfg,
                    browser_violation_count=browser_summary["total_count"],
                    browser_seconds_away=browser_summary["total_seconds_away"],
                ),
                refinement_status="pending" if any_pending else "finalized",
                llm_refined_count=llm_refined_count,
            )
        )
    return summaries


@router.get("/dashboard", response_class=HTMLResponse)
def instructor_dashboard() -> HTMLResponse:
    """Serve the offline HTML/JS instructor dashboard."""
    html_text = (STATIC_DIR / "dashboard.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html_text)


@router.get("/dashboard/session-demo", response_class=HTMLResponse)
def live_session_demo() -> HTMLResponse:
    """Serve the offline browser webcam/mic live proctoring demo screen."""
    html_text = (STATIC_DIR / "session_demo.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html_text)


@router.get("/dashboard/tools", response_class=HTMLResponse)
def instructor_tools_page() -> HTMLResponse:
    """Serve the instructor-only debug overlay and live threshold configuration page."""
    html_text = (STATIC_DIR / "tools.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html_text)
