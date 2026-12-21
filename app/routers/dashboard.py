"""Instructor dashboard, large-cohort query/export, per-student view, and live demo pages."""

from __future__ import annotations

import csv
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import secrets
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from sqlalchemy.orm import Session as OrmSession

from app.auth import require_instructor
from app.database import get_db
from app.flow import get_available_question_sets, init_session_flow
from app.models import Answer, AttemptGrant, Incident, QuestionSet, Session, Student
from app.monitor import load_monitor_config
from app.question_sets import (
    format_instructor_set_label,
    format_set_display,
    resolve_effective_question_set,
    resolve_question_set,
)
from app.report import (
    SECURITY_EVENT_TYPES,
    _compute_duration_seconds,
    _serialize_incident,
    compute_overall_risk,
    get_incident_category,
    load_report_config,
    summarize_browser_integrity,
)
from app.schemas import SessionPageResponse, SessionSummaryOut, StudentDetailResponse

router = APIRouter(tags=["dashboard"])

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
RISK_SORT_ORDER = {"high": 0, "medium": 1, "low": 2}


def _build_filtered_session_summaries(
    db: OrmSession,
    q: str | None = None,
    risk: str | None = None,
    status_filter: str | None = None,
    question_set: str | None = None,
    sort_by: str = "newest",
    student_id_exact: str | None = None,
) -> list[SessionSummaryOut]:
    """Assemble and filter/sort session summaries cleanly in bulk."""
    cfg = load_report_config()
    sess_query = db.query(Session)
    if student_id_exact is not None:
        sess_query = sess_query.filter(Session.student_id == student_id_exact)
    if status_filter and status_filter.strip().lower() not in ("", "all"):
        sess_query = sess_query.filter(Session.status == status_filter.strip())

    qset_filter_raw = (question_set or "").strip()
    qset_filter_id: str | None = None
    if qset_filter_raw and qset_filter_raw.lower() != "all":
        resolved_filter = resolve_question_set(db, qset_filter_raw)
        qset_filter_id = resolved_filter.id if resolved_filter is not None else qset_filter_raw
        sess_query = sess_query.filter(Session.question_set_id == qset_filter_id)

    sessions = sess_query.order_by(Session.started_at.desc()).all()
    if not sessions:
        return []

    session_ids = [s.id for s in sessions]
    student_ids = list({s.student_id for s in sessions})

    students_map = {
        stu.id: stu for stu in db.query(Student).filter(Student.id.in_(student_ids)).all()
    }
    qsets_map = {qs.id: qs for qs in db.query(QuestionSet).all()}
    answers_by_sess: dict[str, list[Answer]] = {}
    for ans in db.query(Answer).filter(Answer.session_id.in_(session_ids)).all():
        answers_by_sess.setdefault(ans.session_id, []).append(ans)

    incidents_by_sess: dict[str, list[Incident]] = {}
    for inc in (
        db.query(Incident)
        .filter(Incident.session_id.in_(session_ids))
        .order_by(Incident.id.asc())
        .all()
    ):
        incidents_by_sess.setdefault(inc.session_id, []).append(inc)

    q_norm = (q or "").strip().lower()
    risk_norm = (risk or "").strip().lower()
    summaries: list[SessionSummaryOut] = []

    for sess in sessions:
        student = students_map.get(sess.student_id)
        stu_name = student.name if student else f"Student {sess.student_id}"
        if q_norm and (q_norm not in sess.student_id.lower() and q_norm not in stu_name.lower()):
            continue

        answers = answers_by_sess.get(sess.id, [])
        incidents = incidents_by_sess.get(sess.id, [])
        incident_count = len(incidents)
        raw_vcount = getattr(sess, "violation_count", None)
        violation_count = int(raw_vcount) if raw_vcount is not None and raw_vcount > 0 else incident_count
        grouped_flags = list(dict.fromkeys(get_incident_category(inc.type) for inc in incidents))
        browser_summary = summarize_browser_integrity(incidents)
        overall_risk = compute_overall_risk(
            max(incident_count, violation_count),
            cfg,
            browser_violation_count=browser_summary["total_count"],
            browser_seconds_away=browser_summary["total_seconds_away"],
        )

        if risk_norm and risk_norm != "all" and overall_risk != risk_norm:
            continue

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
        copied_flags = 0
        for a in answers:
            raw_ci = getattr(a, "copied_indicator_json", None)
            if raw_ci:
                try:
                    if json.loads(raw_ci).get("level") in ("medium", "high"):
                        copied_flags += 1
                except json.JSONDecodeError:
                    pass

        is_auto_set = bool(getattr(sess, "question_set_auto", False))
        qset_obj = qsets_map.get(sess.question_set_id)
        qset_label, qset_version = format_set_display(
            qset_obj,
            sess.question_set_id,
        )
        qset_display = format_instructor_set_label(
            qset_obj,
            sess.question_set_id,
            is_auto=is_auto_set,
        )
        summaries.append(
            SessionSummaryOut(
                session_id=sess.id,
                student_id=sess.student_id,
                student_name=stu_name,
                question_set_id=sess.question_set_id,
                question_set_label=qset_label,
                question_set_version=qset_version,
                question_set_is_auto=is_auto_set,
                question_set_display=qset_display,
                attempt_number=int(getattr(sess, "attempt_number", 1) or 1),
                status=sess.status,
                identity_verified=bool(sess.identity_verified),
                started_at=sess.started_at.isoformat(),
                ended_at=sess.ended_at.isoformat() if sess.ended_at else None,
                duration_seconds=_compute_duration_seconds(sess),
                subject_score_total=subject_total,
                communication_score_avg=comm_avg,
                incident_count=incident_count,
                violation_count=violation_count,
                max_violations=int(cfg.max_violations),
                termination_reason=getattr(sess, "termination_reason", None),
                grouped_flags=grouped_flags,
                browser_integrity=browser_summary,
                overall_risk=overall_risk,
                refinement_status="pending" if any_pending else "finalized",
                llm_refined_count=llm_refined_count,
                copied_indicator_flags=copied_flags,
            )
        )

    if sort_by == "risk":
        summaries.sort(
            key=lambda s: (
                RISK_SORT_ORDER.get(s.overall_risk, 9),
                -s.violation_count,
                -s.incident_count,
            )
        )
    elif sort_by == "ended_desc":
        summaries.sort(
            key=lambda s: s.ended_at or s.started_at,
            reverse=True,
        )
    return summaries


@router.get("/sessions/live", dependencies=[Depends(require_instructor)])
def get_live_dashboard_feed(
    question_set: str | None = Query(default=None),
    db: OrmSession = Depends(get_db),
) -> dict[str, object]:
    """Return Recently finished (newest first), In progress sessions, and face-locked alerts."""
    all_rows = _build_filtered_session_summaries(db, question_set=question_set, sort_by="newest")
    recently_finished = [
        r for r in all_rows if r.status in ("completed", "terminated_violations")
    ]
    recently_finished.sort(key=lambda r: r.ended_at or r.started_at, reverse=True)
    in_progress = [r for r in all_rows if r.status == "active"]
    locked_students = [
        {
            "student_id": stu.id,
            "name": stu.name,
            "failed_face_attempts": int(getattr(stu, "failed_face_attempts", 0) or 0),
            "current_attempt_number": int(getattr(stu, "current_attempt_number", 1) or 1),
        }
        for stu in db.query(Student).filter(Student.face_locked.is_(True)).order_by(Student.id.asc()).all()
    ]
    return {
        "recently_finished": [r.model_dump() for r in recently_finished[:50]],
        "in_progress": [r.model_dump() for r in in_progress],
        "face_locked_students": locked_students,
    }


@router.get("/sessions", response_model=list[SessionSummaryOut], dependencies=[Depends(require_instructor)])
def list_sessions(
    q: str | None = Query(default=None),
    risk: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    question_set: str | None = Query(default=None),
    sort: str = Query(default="newest"),
    db: OrmSession = Depends(get_db),
) -> list[SessionSummaryOut]:
    """Return recorded viva sessions with optional search, filter, and sort."""
    return _build_filtered_session_summaries(
        db, q=q, risk=risk, status_filter=status_filter, question_set=question_set, sort_by=sort
    )


@router.get("/sessions/query", response_model=SessionPageResponse, dependencies=[Depends(require_instructor)])
def query_sessions_paginated(
    q: str | None = Query(default=None),
    risk: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    question_set: str | None = Query(default=None),
    sort: str = Query(default="risk"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    db: OrmSession = Depends(get_db),
) -> SessionPageResponse:
    """Server-side search, risk/status/set filter, sort (flagged first), and 50/page pagination."""
    all_rows = _build_filtered_session_summaries(
        db, q=q, risk=risk, status_filter=status_filter, question_set=question_set, sort_by=sort
    )
    total = len(all_rows)
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    safe_page = min(page, total_pages)
    start = (safe_page - 1) * page_size
    end = start + page_size
    return SessionPageResponse(
        items=all_rows[start:end],
        total=total,
        page=safe_page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get("/sessions/export.csv", dependencies=[Depends(require_instructor)])
def export_sessions_csv(
    q: str | None = Query(default=None),
    risk: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    question_set: str | None = Query(default=None),
    student_id: str | None = Query(default=None),
    sort: str = Query(default="risk"),
    db: OrmSession = Depends(get_db),
) -> Response:
    """Export filtered and sorted session rows as a downloadable CSV."""
    rows = _build_filtered_session_summaries(
        db,
        q=q,
        risk=risk,
        status_filter=status_filter,
        question_set=question_set,
        sort_by=sort,
        student_id_exact=student_id.strip() if (student_id and student_id.strip()) else None,
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "student_id",
            "student_name",
            "session_id",
            "question_set_id",
            "question_set_label",
            "question_set_version",
            "question_set_display",
            "status",
            "violation_count",
            "max_violations",
            "overall_risk",
            "subject_score_total",
            "communication_score_avg",
            "started_at",
            "ended_at",
            "termination_reason",
        ]
    )
    for row in rows:
        writer.writerow(
            [
                row.student_id,
                row.student_name,
                row.session_id,
                row.question_set_id,
                row.question_set_label,
                row.question_set_version,
                row.question_set_display or row.question_set_label,
                row.status,
                row.violation_count,
                row.max_violations,
                row.overall_risk,
                row.subject_score_total,
                row.communication_score_avg,
                row.started_at,
                row.ended_at or "",
                row.termination_reason or "",
            ]
        )
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="viva_sessions.csv"'},
    )


@router.get("/students/{student_id}", response_model=StudentDetailResponse, dependencies=[Depends(require_instructor)])
def get_student_detail(student_id: str, db: OrmSession = Depends(get_db)) -> StudentDetailResponse:
    """Return roster metadata, face-lock state, re-access grants, security events, and all attempts."""
    student = db.get(Student, student_id)
    sessions = _build_filtered_session_summaries(db, sort_by="newest", student_id_exact=student_id)
    if student is None and not sessions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Student '{student_id}' not found.",
        )
    sess_ids = [s.session_id for s in sessions]
    sec_query = db.query(Incident).filter(Incident.student_id == student_id)
    if sess_ids:
        sec_query = db.query(Incident).filter(
            (Incident.student_id == student_id) | (Incident.session_id.in_(sess_ids))
        )
    sec_incidents = [
        _serialize_incident(inc)
        for inc in sec_query.order_by(Incident.id.asc()).all()
        if inc.type in SECURITY_EVENT_TYPES or inc.session_id in sess_ids
    ]
    grants = (
        db.query(AttemptGrant)
        .filter(AttemptGrant.student_id == student_id)
        .order_by(AttemptGrant.attempt_number.asc())
        .all()
    )
    assigned_qset_id = (student.question_set_id if student else "") or ""
    eff_qs, is_auto_set = resolve_effective_question_set(db, assigned_qset_id)
    stu_qset_id = eff_qs.id if eff_qs is not None else assigned_qset_id
    stu_qset_lbl, stu_qset_ver = format_set_display(eff_qs, stu_qset_id)
    stu_qset_display = format_instructor_set_label(eff_qs, stu_qset_id, is_auto=is_auto_set)
    return StudentDetailResponse(
        student_id=student_id,
        name=student.name if student else f"Student {student_id}",
        enrollment_photo_path=student.enrollment_photo_path if student else None,
        question_set_id=stu_qset_id,
        question_set_label=stu_qset_lbl,
        question_set_version=stu_qset_ver,
        question_set_is_auto=is_auto_set,
        question_set_display=stu_qset_display,
        max_attempts=int(getattr(student, "max_attempts", 2) or 2) if student else 2,
        current_attempt_number=int(getattr(student, "current_attempt_number", 1) or 1) if student else 1,
        failed_face_attempts=int(getattr(student, "failed_face_attempts", 0) or 0) if student else 0,
        face_locked=bool(getattr(student, "face_locked", False)) if student else False,
        results_released=bool(getattr(student, "results_released", False)) if student else False,
        reaccess_grants=[
            {
                "attempt_number": g.attempt_number,
                "reason": g.reason,
                "granted_at": g.granted_at.isoformat() if g.granted_at else "",
            }
            for g in grants
        ],
        security_events=sec_incidents,
        sessions=sessions,
    )


@router.get("/dashboard/student/{student_id}", response_class=HTMLResponse, dependencies=[Depends(require_instructor)])
def student_detail_page(student_id: str) -> HTMLResponse:
    """Serve the per-student offline history HTML page."""
    _ = student_id
    html_text = (STATIC_DIR / "student.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html_text)


@router.get("/dashboard", response_class=HTMLResponse, dependencies=[Depends(require_instructor)])
def instructor_dashboard() -> HTMLResponse:
    """Serve the offline HTML/JS instructor dashboard."""
    html_text = (STATIC_DIR / "dashboard.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html_text)


@router.get("/dashboard/session-demo")
def legacy_session_demo_redirect() -> RedirectResponse:
    """Redirect legacy /dashboard/session-demo path to /exam (requires student cookie)."""
    return RedirectResponse(url="/exam", status_code=status.HTTP_302_FOUND)


@router.get("/dashboard/tools", response_class=HTMLResponse, dependencies=[Depends(require_instructor)])
def instructor_tools_page() -> HTMLResponse:
    """Serve the instructor-only debug overlay and live threshold configuration page."""
    html_text = (STATIC_DIR / "tools.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html_text)


@router.post("/dashboard/tools/session", dependencies=[Depends(require_instructor)])
def start_instructor_debug_session(db: OrmSession = Depends(get_db)) -> dict[str, str]:
    """Start a temporary instructor-only debug calibration session returning session_id and token."""
    sid = f"debug-tools-{uuid4().hex[:8]}"
    sets = get_available_question_sets(db=db) if "get_available_question_sets" in globals() else []
    qset_id = sets[0]["id"] if sets else ""
    db.add(
        Student(
            id=sid,
            name=f"Debug Preview {sid}",
            question_set_id=qset_id,
            attempt_used=True,
            created_at=datetime.now(timezone.utc),
        )
    )
    session_id = str(uuid4())
    session_token = secrets.token_urlsafe(32)
    if qset_id:
        init_session_flow(session_id, qset_id, db=db)
    db.add(
        Session(
            id=session_id,
            student_id=sid,
            question_set_id=qset_id,
            session_token=session_token,
            status="active",
            started_at=datetime.now(timezone.utc),
            identity_verified=True,
        )
    )
    db.commit()
    return {"session_id": session_id, "session_token": session_token}


@router.get("/incidents/{filename}", dependencies=[Depends(require_instructor)])
def get_incident_photo(filename: str) -> FileResponse:
    """Serve a saved incident photo, 5s clip, or answer WAV audio safely (instructor-only)."""
    safe_name = Path(filename).name
    if safe_name != filename or ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid incident filename.")
    incidents_dir = Path(load_monitor_config().incidents_dir).resolve()
    target = (incidents_dir / safe_name).resolve()
    if target.parent != incidents_dir or not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident file not found.")
    ext = target.suffix.lower()
    media_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
        ".wav": "audio/wav",
    }
    return FileResponse(target, media_type=media_map.get(ext, "application/octet-stream"))
