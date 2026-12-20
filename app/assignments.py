"""Student assignment management, one-time access code lifecycle, and exam-window checks."""

from __future__ import annotations

import csv
import io
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from fastapi import HTTPException, status
from sqlalchemy.orm import Session as OrmSession

from app.models import Session, Student

# Ambiguous characters (0/O, 1/I/L) excluded for legible printed exam slips.
ACCESS_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
ACCESS_CODE_LENGTH = 8


def generate_access_code(db: OrmSession, length: int = ACCESS_CODE_LENGTH) -> str:
    """Generate a unique 6-8 character one-time access code for a student."""
    safe_len = max(6, min(8, int(length)))
    for _ in range(32):
        candidate = "".join(secrets.choice(ACCESS_CODE_ALPHABET) for _ in range(safe_len))
        if db.query(Student.id).filter(Student.access_code == candidate).first() is None:
            return candidate
    raise RuntimeError("Failed to generate a unique student access code.")


def _as_utc(dt: datetime | None) -> datetime | None:
    """Normalize naive SQLite datetimes to UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def has_student_started_session(db: OrmSession, student_id: str) -> bool:
    """Return True if a live session (active/completed/terminated) has started for this student_id."""
    return (
        db.query(Session.id)
        .filter(Session.student_id == student_id, Session.status != "blocked")
        .first()
        is not None
    )


def get_student_session_summary(db: OrmSession, student: Student) -> dict[str, Any]:
    """Build instructor-facing metadata and lock status for a single student assignment."""
    latest_session = (
        db.query(Session)
        .filter(Session.student_id == student.id)
        .order_by(Session.started_at.desc())
        .first()
    )
    has_started = latest_session is not None
    now = datetime.now(timezone.utc)
    win_end = _as_utc(student.window_end)
    expired_by_window = win_end is not None and now > win_end
    session_ended = bool(
        latest_session is not None
        and latest_session.status in ("completed", "terminated_violations")
    )

    if expired_by_window or (student.access_code_used and session_ended):
        code_status = "expired"
    elif student.access_code_used:
        code_status = "used"
    else:
        code_status = "unused"

    return {
        "student_id": student.id,
        "name": student.name,
        "question_set_id": student.question_set_id,
        "enrollment_photo_path": student.enrollment_photo_path,
        "has_enrollment_photo": bool(student.enrollment_photo_path),
        "access_code": student.access_code,
        "access_code_used": bool(student.access_code_used),
        "code_status": code_status,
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


def resolve_access_code_for_session(
    db: OrmSession,
    access_code: str,
    now: datetime | None = None,
) -> Student:
    """Validate an exam access code (reject unknown 404, used 409, expired 410, or before window 403)."""
    normalized = access_code.strip().upper()
    if not normalized:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "unknown_code", "message": "Access code not found."},
        )

    student = db.query(Student).filter(Student.access_code == normalized).first()
    if student is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "unknown_code", "message": f"Unknown access code '{normalized}'."},
        )

    current_time = _as_utc(now) or datetime.now(timezone.utc)
    win_start = _as_utc(student.window_start)
    win_end = _as_utc(student.window_end)

    if win_end is not None and current_time > win_end:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail={
                "code": "expired_code",
                "message": "Access code has expired (exam window has ended).",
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

    active_session = (
        db.query(Session)
        .filter(Session.student_id == student.id, Session.status == "active")
        .first()
    )
    if active_session is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "duplicate_active_session",
                "message": f"Access code already used: student '{student.id}' has an active session.",
                "active_session_id": active_session.id,
            },
        )

    if student.access_code_used:
        ended_session = (
            db.query(Session)
            .filter(
                Session.student_id == student.id,
                Session.status.in_(("completed", "terminated_violations")),
            )
            .first()
        )
        if ended_session is not None:
            raise HTTPException(
                status_code=status.HTTP_410_GONE,
                detail={
                    "code": "expired_code",
                    "message": "Access code has expired because the assigned viva session already ended.",
                },
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "used_code",
                "message": "Access code has already been used.",
            },
        )

    return student


def import_roster_csv_stream(handle: TextIO, db: OrmSession) -> dict[str, Any]:
    """Upsert Student assignments from CSV stream, skipping records locked by started sessions."""
    created = 0
    updated = 0
    skipped = 0
    locked_skipped = 0

    reader = csv.DictReader(handle)
    for row in reader:
        sid = str(row.get("student_id") or "").strip()
        if not sid:
            skipped += 1
            continue
        name = str(row.get("name") or f"Student {sid}").strip() or f"Student {sid}"
        qset = str(row.get("question_set_id") or "dbms-quick").strip() or "dbms-quick"
        raw_photo = str(row.get("enrollment_photo_path") or "").strip()
        photo_path = raw_photo or None

        existing = db.get(Student, sid)
        if existing is None:
            code = generate_access_code(db)
            db.add(
                Student(
                    id=sid,
                    name=name,
                    question_set_id=qset,
                    enrollment_photo_path=photo_path,
                    access_code=code,
                    access_code_used=False,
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
            if not existing.access_code:
                existing.access_code = generate_access_code(db)
            updated += 1

    db.commit()
    return {
        "created": created,
        "updated": updated,
        "skipped": skipped,
        "locked_skipped": locked_skipped,
    }


def import_roster_csv(csv_path: Path, db: OrmSession) -> dict[str, int]:
    """Upsert Student assignments from a CSV file (student_id, name, question_set_id, enrollment_photo_path)."""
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
