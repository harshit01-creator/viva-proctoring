"""Student assignment management, ID-only session gating, re-access attempts, and exam windows."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from fastapi import HTTPException, status
from sqlalchemy.orm import Session as OrmSession

from app.flow import reset_flow_state
from app.identity import validate_reference_face
from app.models import (
    Answer,
    AttemptGrant,
    DeletionAuditLog,
    Incident,
    QuestionSet,
    Session,
    Student,
)
from app.monitor import reset_session_state
from app.question_sets import (
    format_instructor_set_label,
    format_set_display,
    resolve_effective_question_set,
    resolve_question_set,
)


def _as_utc(dt: datetime | None) -> datetime | None:
    """Normalize naive SQLite datetimes to UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def has_student_started_session(db: OrmSession, student_id: str) -> bool:
    """Return True if at least one non-blocked session attempt has started for this student."""
    return (
        db.query(Session.id)
        .filter(Session.student_id == student_id, Session.status != "blocked")
        .first()
        is not None
    )


def get_student_session_summary(db: OrmSession, student: Student) -> dict[str, Any]:
    """Build instructor-facing student assignment metadata and attempt status."""
    latest_session = (
        db.query(Session)
        .filter(Session.student_id == student.id)
        .order_by(Session.started_at.desc())
        .first()
    )
    has_started = has_student_started_session(db, student.id)
    now = datetime.now(timezone.utc)
    win_end = _as_utc(student.window_end)
    expired_by_window = win_end is not None and now > win_end

    if getattr(student, "face_locked", False):
        attempt_status = "face_locked"
    elif latest_session is not None and latest_session.status == "active":
        attempt_status = "active"
    elif bool(getattr(student, "attempt_used", False)):
        attempt_status = "used"
    elif expired_by_window:
        attempt_status = "expired"
    else:
        attempt_status = "ready"

    grants = (
        db.query(AttemptGrant)
        .filter(AttemptGrant.student_id == student.id)
        .order_by(AttemptGrant.attempt_number.asc())
        .all()
    )

    assigned_qset_id = (student.question_set_id or "").strip()
    eff_qs, is_auto = resolve_effective_question_set(db, assigned_qset_id)
    eff_qset_id = eff_qs.id if eff_qs is not None else assigned_qset_id
    qset_label, qset_version = format_set_display(eff_qs, eff_qset_id)
    qset_display = format_instructor_set_label(eff_qs, eff_qset_id, is_auto=is_auto)

    return {
        "student_id": student.id,
        "name": student.name,
        "question_set_id": eff_qset_id,
        "assigned_question_set_id": assigned_qset_id,
        "question_set_label": qset_label,
        "question_set_version": qset_version,
        "question_set_is_auto": is_auto,
        "question_set_display": qset_display,
        "enrollment_photo_path": student.enrollment_photo_path,
        "has_enrollment_photo": bool(student.enrollment_photo_path),
        "attempt_used": bool(getattr(student, "attempt_used", False)),
        "attempt_status": attempt_status,
        "max_attempts": int(getattr(student, "max_attempts", 2) or 2),
        "current_attempt_number": int(getattr(student, "current_attempt_number", 1) or 1),
        "failed_face_attempts": int(getattr(student, "failed_face_attempts", 0) or 0),
        "face_locked": bool(getattr(student, "face_locked", False)),
        "results_released": bool(getattr(student, "results_released", False)),
        "reaccess_grants": [
            {
                "attempt_number": g.attempt_number,
                "reason": g.reason,
                "granted_at": _as_utc(g.granted_at).isoformat() if g.granted_at else "",
            }
            for g in grants
        ],
        "window_start": _as_utc(student.window_start).isoformat() if student.window_start else None,
        "window_end": win_end.isoformat() if win_end else None,
        "locked": has_started,
        "lock_reason": (
            "Locked after session started to preserve exam audit integrity."
            if has_started
            else None
        ),
        "session_status": latest_session.status if latest_session else None,
        "latest_session_id": latest_session.id if latest_session else None,
    }


def _record_security_incident(
    db: OrmSession,
    *,
    student_id: str | None,
    session_id: str | None,
    attempt_number: int | None,
    incident_type: str,
    frame_path: str | None = None,
    confidence: float | None = None,
    data: dict[str, Any] | None = None,
) -> None:
    """Persist an auditable security/identity incident linked to student and/or session."""
    db.add(
        Incident(
            session_id=session_id,
            student_id=student_id,
            attempt_number=attempt_number,
            type=incident_type,
            timestamp=datetime.now(timezone.utc).isoformat(),
            frame_path=frame_path,
            confidence=confidence,
            data_json=json.dumps(data) if data else None,
        )
    )
    db.commit()


def resolve_student_for_session_start(
    db: OrmSession,
    student_id: str,
    *,
    log_failures: bool = True,
    now: datetime | None = None,
) -> Student:
    """Resolve an assigned student by ID only, enforcing face lock, window, and 1-session limit."""
    sid = student_id.strip()
    if not sid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "missing_student_id", "message": "Student ID is required."},
        )

    student = db.get(Student, sid)
    if student is None:
        # Generic error: do not disclose whether adjacent IDs exist.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "id_not_found", "message": "ID not found"},
        )

    if getattr(student, "face_locked", False):
        raise HTTPException(
            status_code=status.HTTP_423_LOCKED,
            detail={
                "code": "face_locked",
                "message": "Entry locked after 3 failed face matches. Ask your instructor to unlock.",
            },
        )

    current_time = _as_utc(now) or datetime.now(timezone.utc)
    win_start = _as_utc(student.window_start)
    win_end = _as_utc(student.window_end)
    if win_end is not None and current_time > win_end:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail={
                "code": "window_ended",
                "message": "Exam window has ended for this Student ID.",
            },
        )
    if win_start is not None and current_time < win_start:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "window_not_started",
                "message": f"Exam window opens at {win_start.isoformat()}.",
            },
        )

    latest_session = (
        db.query(Session)
        .filter(Session.student_id == student.id)
        .order_by(Session.started_at.desc())
        .first()
    )

    if latest_session is not None and latest_session.status == "active":
        if log_failures:
            _record_security_incident(
                db,
                student_id=student.id,
                session_id=latest_session.id,
                attempt_number=student.current_attempt_number,
                incident_type="reuse_attempt",
                data={"reason": "duplicate_active_session", "attempt_number": student.current_attempt_number},
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "duplicate_active_session",
                "message": "A session is already active or completed for this ID. Ask your instructor to grant re-access.",
                "active_session_id": latest_session.id,
            },
        )

    if bool(getattr(student, "attempt_used", False)):
        if log_failures:
            _record_security_incident(
                db,
                student_id=student.id,
                session_id=latest_session.id if latest_session is not None else None,
                attempt_number=student.current_attempt_number,
                incident_type="reuse_attempt",
                data={"reason": "attempt_already_used", "attempt_number": student.current_attempt_number},
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "already_started",
                "message": "A session has already been started for this ID. Ask your instructor to grant re-access.",
            },
        )

    return student


def grant_student_reaccess(
    db: OrmSession,
    student_id: str,
    reason: str,
) -> Student:
    """Authorize a new numbered attempt while preserving all prior attempts and violations."""
    cleaned_reason = reason.strip()
    if not cleaned_reason:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="A reason is required to grant re-access.",
        )

    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="ID not found")

    active = (
        db.query(Session)
        .filter(Session.student_id == student.id, Session.status == "active")
        .first()
    )
    if active is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot grant re-access while a session is currently active.",
        )

    max_att = int(getattr(student, "max_attempts", 2) or 2)
    curr_att = int(getattr(student, "current_attempt_number", 1) or 1)
    if curr_att >= max_att:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "max_attempts_reached",
                "message": f"Maximum attempts ({max_att}) already reached for '{student_id}'.",
            },
        )

    student.current_attempt_number = curr_att + 1
    student.attempt_used = False
    student.failed_face_attempts = 0
    student.face_locked = False

    db.add(
        AttemptGrant(
            student_id=student.id,
            attempt_number=student.current_attempt_number,
            reason=cleaned_reason,
            granted_at=datetime.now(timezone.utc),
        )
    )
    db.commit()
    db.refresh(student)
    return student


def import_roster_csv_stream(handle: TextIO, db: OrmSession) -> dict[str, Any]:
    """Upsert Student assignments from CSV stream (ID, name, question set alias, optional photo path)."""
    created = 0
    updated = 0
    skipped = 0
    locked_skipped = 0
    unknown_set_skipped = 0
    unknown_sets: list[dict[str, str]] = []

    reader = csv.DictReader(handle)
    for row in reader:
        norm_row = {str(k or "").strip().lower().replace(" ", "_"): v for k, v in row.items()}
        sid = str(
            norm_row.get("student_id")
            or norm_row.get("id")
            or norm_row.get("roll_no")
            or norm_row.get("reg_no")
            or ""
        ).strip()
        if not sid:
            skipped += 1
            continue
        name = str(norm_row.get("name") or norm_row.get("full_name") or f"Student {sid}").strip() or f"Student {sid}"
        raw_qset = str(
            norm_row.get("question_set_id")
            or norm_row.get("question_set")
            or norm_row.get("set")
            or ""
        ).strip()
        if raw_qset:
            matched_qs = resolve_question_set(db, raw_qset)
            if matched_qs is None:
                skipped += 1
                unknown_set_skipped += 1
                unknown_sets.append({"student_id": sid, "question_set": raw_qset})
                continue
            qset = matched_qs.id
        else:
            qset = ""
        raw_photo = str(norm_row.get("enrollment_photo_path") or "").strip()
        photo_path = raw_photo or None

        if photo_path is not None:
            face_check = validate_reference_face(Path(photo_path))
            if not face_check["valid"]:
                skipped += 1
                continue

        existing = db.get(Student, sid)
        if existing is None:
            db.add(
                Student(
                    id=sid,
                    name=name,
                    question_set_id=qset,
                    enrollment_photo_path=photo_path,
                    attempt_used=False,
                    max_attempts=2,
                    current_attempt_number=1,
                    failed_face_attempts=0,
                    face_locked=False,
                    created_at=datetime.now(timezone.utc),
                )
            )
            db.flush()
            created += 1
        elif has_student_started_session(db, sid):
            locked_skipped += 1
        else:
            existing.name = name
            existing.question_set_id = qset
            if photo_path is not None:
                existing.enrollment_photo_path = photo_path
            updated += 1

    db.commit()
    return {
        "created": created,
        "updated": updated,
        "skipped": skipped,
        "locked_skipped": locked_skipped,
        "unknown_set_skipped": unknown_set_skipped,
        "unknown_sets": unknown_sets,
    }


def import_roster_csv(csv_path: Path, db: OrmSession) -> dict[str, int]:
    """Upsert Student assignments from a CSV file returning legacy 3-key counts."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Roster CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        res = import_roster_csv_stream(handle, db)
    return {
        "created": res["created"],
        "updated": res["updated"],
        "skipped": res["skipped"] + res["locked_skipped"],
    }


def import_roster_csv_text(csv_text: str, db: OrmSession) -> dict[str, Any]:
    """Upsert Student assignments from uploaded CSV text."""
    return import_roster_csv_stream(io.StringIO(csv_text.lstrip("\ufeff"), newline=""), db)


_FIXTURES_ROOT = (Path(__file__).resolve().parent.parent / "tests" / "fixtures").resolve()


def _safe_candidate_file(path_str: str | None) -> Path | None:
    """Resolve an uploaded/incident path if it exists and is not a shared test fixture asset."""
    if not path_str or not str(path_str).strip():
        return None
    p = Path(str(path_str).strip()).resolve()
    if not p.is_file():
        return None
    if _FIXTURES_ROOT == p or _FIXTURES_ROOT in p.parents:
        return None
    return p


def _collect_student_files(
    db: OrmSession,
    student: Student,
    sessions: list[Session],
    answers: list[Answer],
    incidents: list[Incident],
    *,
    uploads_dir: Path,
    incidents_dir: Path,
) -> list[Path]:
    """Gather all stored files (reference photo, answer audio, incident frames/clips) for a student."""
    _ = db
    paths: dict[Path, Path] = {}

    def _add(p: Path | None) -> None:
        if p is not None:
            paths[p] = p

    _add(_safe_candidate_file(student.enrollment_photo_path))
    for ans in answers:
        _add(_safe_candidate_file(getattr(ans, "audio_path", None)))
    for inc in incidents:
        _add(_safe_candidate_file(getattr(inc, "frame_path", None)))
        _add(_safe_candidate_file(getattr(inc, "clip_path", None)))

    session_prefixes = [f"{s.id}_" for s in sessions]
    student_prefixes = [f"{student.id}_att", f"{student.id}_"]

    if incidents_dir.is_dir():
        for entry in incidents_dir.iterdir():
            if not entry.is_file():
                continue
            name = entry.name
            if any(name.startswith(pref) for pref in session_prefixes) or any(
                name.startswith(pref) for pref in student_prefixes
            ):
                _add(_safe_candidate_file(str(entry)))

    if uploads_dir.is_dir():
        for entry in uploads_dir.iterdir():
            if not entry.is_file():
                continue
            name = entry.name
            if any(name.startswith(pref) for pref in session_prefixes):
                _add(_safe_candidate_file(str(entry)))

    return list(paths.values())


def get_student_delete_summary(
    db: OrmSession,
    student_id: str,
    *,
    uploads_dir: Path,
    incidents_dir: Path,
) -> dict[str, Any]:
    """Return pre-delete counts, active session status, termination reasons, and report links."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")

    sessions = (
        db.query(Session)
        .filter(Session.student_id == student_id)
        .order_by(Session.started_at.desc())
        .all()
    )
    session_ids = [s.id for s in sessions]
    active_sess = next((s for s in sessions if s.status == "active"), None)
    latest_sess = sessions[0] if sessions else None

    answers = (
        db.query(Answer).filter(Answer.session_id.in_(session_ids)).all()
        if session_ids
        else []
    )
    if session_ids:
        incidents = (
            db.query(Incident)
            .filter((Incident.session_id.in_(session_ids)) | (Incident.student_id == student_id))
            .all()
        )
    else:
        incidents = db.query(Incident).filter(Incident.student_id == student_id).all()

    grants_count = db.query(AttemptGrant.id).filter(AttemptGrant.student_id == student_id).count()
    files = _collect_student_files(
        db,
        student,
        sessions,
        answers,
        incidents,
        uploads_dir=uploads_dir,
        incidents_dir=incidents_dir,
    )
    term_reasons = list(
        dict.fromkeys(
            str(s.termination_reason).strip()
            for s in sessions
            if getattr(s, "termination_reason", None) and str(s.termination_reason).strip()
        )
    )
    return {
        "student_id": student.id,
        "locked": has_student_started_session(db, student.id),
        "can_delete": active_sess is None,
        "active_session_id": active_sess.id if active_sess else None,
        "latest_session_id": latest_sess.id if latest_sess else None,
        "sessions_count": len(sessions),
        "attempts_count": max(len(sessions), grants_count),
        "answers_count": len(answers),
        "audio_count": sum(1 for a in answers if getattr(a, "audio_path", None)),
        "incidents_count": len(incidents),
        "files_count": len(files),
        "termination_reasons": term_reasons,
        "csv_report_url": f"/sessions/export.csv?student_id={student.id}" if sessions else None,
        "html_report_url": f"/session/{latest_sess.id}/report.html" if latest_sess else None,
    }


def hard_delete_student(
    db: OrmSession,
    student_id: str,
    *,
    instructor: str = "instructor",
    uploads_dir: Path,
    incidents_dir: Path,
) -> dict[str, Any]:
    """Hard-delete a student, all sessions/attempts/answers/incidents, and stored files, logging non-PII audit."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")

    sessions = (
        db.query(Session)
        .filter(Session.student_id == student_id)
        .order_by(Session.started_at.desc())
        .all()
    )
    active_sess = next((s for s in sessions if s.status == "active"), None)
    if active_sess is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "session_in_progress",
                "message": "Session in progress. End it first.",
                "student_id": student_id,
                "active_session_id": active_sess.id,
            },
        )

    session_ids = [s.id for s in sessions]
    answers = (
        db.query(Answer).filter(Answer.session_id.in_(session_ids)).all()
        if session_ids
        else []
    )
    if session_ids:
        incidents = (
            db.query(Incident)
            .filter((Incident.session_id.in_(session_ids)) | (Incident.student_id == student_id))
            .all()
        )
    else:
        incidents = db.query(Incident).filter(Incident.student_id == student_id).all()

    term_reasons = list(
        dict.fromkeys(
            str(s.termination_reason).strip()
            for s in sessions
            if getattr(s, "termination_reason", None) and str(s.termination_reason).strip()
        )
    )
    termination_summary = "; ".join(term_reasons)[:256] if term_reasons else None

    files_to_remove = _collect_student_files(
        db,
        student,
        sessions,
        answers,
        incidents,
        uploads_dir=uploads_dir,
        incidents_dir=incidents_dir,
    )
    files_deleted = 0
    for fpath in files_to_remove:
        try:
            if fpath.is_file():
                fpath.unlink()
                files_deleted += 1
        except OSError:
            pass

    incidents_deleted = len(incidents)
    sessions_deleted = len(sessions)

    if session_ids:
        db.query(Incident).filter(
            (Incident.session_id.in_(session_ids)) | (Incident.student_id == student_id)
        ).delete(synchronize_session=False)
        db.query(Answer).filter(Answer.session_id.in_(session_ids)).delete(synchronize_session=False)
    else:
        db.query(Incident).filter(Incident.student_id == student_id).delete(synchronize_session=False)

    db.query(AttemptGrant).filter(AttemptGrant.student_id == student_id).delete(synchronize_session=False)
    db.query(Session).filter(Session.student_id == student_id).delete(synchronize_session=False)
    db.delete(student)

    now = datetime.now(timezone.utc)
    audit = DeletionAuditLog(
        timestamp=now,
        instructor=(instructor or "instructor").strip()[:64] or "instructor",
        student_id=student_id,
        sessions_deleted=sessions_deleted,
        incidents_deleted=incidents_deleted,
        files_deleted=files_deleted,
        termination_reason=termination_summary,
    )
    db.add(audit)
    db.commit()
    db.refresh(audit)

    for sid in session_ids:
        reset_flow_state(sid)
        reset_session_state(sid)

    return {
        "status": "deleted",
        "student_id": student_id,
        "sessions_deleted": sessions_deleted,
        "incidents_deleted": incidents_deleted,
        "files_deleted": files_deleted,
        "termination_reason": termination_summary,
        "audit_id": audit.id,
        "timestamp": now.isoformat(),
    }
