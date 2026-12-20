"""Student assignment management, hashed access codes, re-access attempts, and exam-window checks."""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from fastapi import HTTPException, status
from sqlalchemy.orm import Session as OrmSession

from app.identity import validate_reference_face
from app.models import AttemptGrant, Incident, Session, Student

# Ambiguous characters (0/O, 1/I/L) excluded when auto-generating codes.
ACCESS_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
ACCESS_CODE_DEFAULT_LENGTH = 8
ACCESS_CODE_PATTERN = re.compile(r"^[A-Za-z0-9]{6,12}$")
PBKDF2_ITERATIONS = 10_000


def normalize_access_code(raw_code: str) -> str:
    """Trim whitespace and normalize access code characters to uppercase."""
    return raw_code.strip().upper()


def validate_custom_access_code(raw_code: str) -> str:
    """Validate instructor-chosen access code (6-12 alphanumeric characters)."""
    cleaned = normalize_access_code(raw_code)
    if not ACCESS_CODE_PATTERN.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Access code must be 6 to 12 letters and digits only (no spaces or symbols).",
        )
    return cleaned


def hash_access_code(plain_code: str) -> str:
    """Hash an access code with a random 16-byte salt via PBKDF2-SHA256."""
    normalized = normalize_access_code(plain_code)
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        normalized.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_access_code_hash(plain_code: str, stored_hash: str | None) -> bool:
    """Constant-time verification of a candidate access code against a PBKDF2 hash."""
    if not plain_code or not stored_hash or "$" not in stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False

    normalized = normalize_access_code(plain_code)
    actual = hashlib.pbkdf2_hmac(
        "sha256",
        normalized.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(actual, expected)


def _as_utc(dt: datetime | None) -> datetime | None:
    """Normalize naive SQLite datetimes to UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _is_active_unused_code_holder(stu: Student, now: datetime) -> bool:
    """Return True if student currently holds an unconsumed, unrevoked, unexpired code."""
    if not stu.access_code_hash or stu.access_code_used or stu.access_code_revoked:
        return False
    win_end = _as_utc(stu.window_end)
    if win_end is not None and now > win_end:
        return False
    return True


def ensure_code_unique_among_active(
    db: OrmSession,
    candidate_code: str,
    exclude_student_id: str | None = None,
) -> None:
    """Reject custom/generated code with 409 if already active for another student."""
    now = datetime.now(timezone.utc)
    active_students = (
        db.query(Student)
        .filter(
            Student.access_code_hash.isnot(None),
            Student.access_code_used.is_(False),
            Student.access_code_revoked.is_(False),
        )
        .all()
    )
    for stu in active_students:
        if exclude_student_id is not None and stu.id == exclude_student_id:
            continue
        if not _is_active_unused_code_holder(stu, now):
            continue
        if verify_access_code_hash(candidate_code, stu.access_code_hash):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Access code is already in use by another active student.",
            )


def prepare_access_code(
    db: OrmSession,
    custom_code: str | None = None,
    exclude_student_id: str | None = None,
    length: int = ACCESS_CODE_DEFAULT_LENGTH,
) -> tuple[str, str]:
    """Validate or generate a unique access code and return (plaintext_once, pbkdf2_hash)."""
    if custom_code is not None and custom_code.strip():
        plain = validate_custom_access_code(custom_code)
        ensure_code_unique_among_active(db, plain, exclude_student_id=exclude_student_id)
        return plain, hash_access_code(plain)

    safe_len = max(6, min(12, int(length)))
    for _ in range(32):
        candidate = "".join(secrets.choice(ACCESS_CODE_ALPHABET) for _ in range(safe_len))
        try:
            ensure_code_unique_among_active(db, candidate, exclude_student_id=exclude_student_id)
            return candidate, hash_access_code(candidate)
        except HTTPException:
            continue
    raise RuntimeError("Failed to generate a unique access code.")


def has_student_started_session(db: OrmSession, student_id: str) -> bool:
    """Return True if at least one non-blocked session attempt has started for this student."""
    return (
        db.query(Session.id)
        .filter(Session.student_id == student_id, Session.status != "blocked")
        .first()
        is not None
    )


def get_student_session_summary(db: OrmSession, student: Student) -> dict[str, Any]:
    """Build instructor-facing metadata without ever exposing a stored plaintext access code."""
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

    if getattr(student, "access_code_revoked", False):
        code_status = "revoked"
    elif not getattr(student, "access_code_hash", None):
        code_status = "none"
    elif student.access_code_used:
        code_status = "used"
    elif expired_by_window:
        code_status = "expired"
    else:
        code_status = "unused"

    grants = (
        db.query(AttemptGrant)
        .filter(AttemptGrant.student_id == student.id)
        .order_by(AttemptGrant.attempt_number.asc())
        .all()
    )

    return {
        "student_id": student.id,
        "name": student.name,
        "question_set_id": student.question_set_id,
        "enrollment_photo_path": student.enrollment_photo_path,
        "has_enrollment_photo": bool(student.enrollment_photo_path),
        "access_code_set": bool(getattr(student, "access_code_hash", None)),
        "access_code_used": bool(student.access_code_used),
        "access_code_revoked": bool(getattr(student, "access_code_revoked", False)),
        "code_status": code_status,
        "max_attempts": int(getattr(student, "max_attempts", 2) or 2),
        "current_attempt_number": int(getattr(student, "current_attempt_number", 1) or 1),
        "failed_face_attempts": int(getattr(student, "failed_face_attempts", 0) or 0),
        "face_locked": bool(getattr(student, "face_locked", False)),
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
    import json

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


def resolve_student_and_access_code(
    db: OrmSession,
    student_id: str,
    access_code: str,
    *,
    log_failures: bool = True,
    now: datetime | None = None,
) -> Student:
    """Validate Student ID + hashed access code pair, logging reuse_attempt or tamper_attempt."""
    sid = student_id.strip()
    norm_code = normalize_access_code(access_code)
    if not sid or not norm_code:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "missing_credentials", "message": "Student ID and Access code are required."},
        )

    student = db.get(Student, sid)
    if student is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "unknown_student", "message": f"Unknown student ID '{sid}'."},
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
                data={"reason": "duplicate_active_session_or_used_code", "attempt_number": student.current_attempt_number},
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "duplicate_active_session",
                "message": "This access code has already been used. Ask your instructor.",
                "active_session_id": latest_session.id,
            },
        )

    if getattr(student, "access_code_revoked", False):
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail={
                "code": "revoked_code",
                "message": "This access code has been revoked. Ask your instructor.",
            },
        )

    if student.access_code_used:
        if log_failures:
            _record_security_incident(
                db,
                student_id=student.id,
                session_id=latest_session.id if latest_session is not None else None,
                attempt_number=student.current_attempt_number,
                incident_type="reuse_attempt",
                data={"reason": "code_already_used", "attempt_number": student.current_attempt_number},
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "used_code",
                "message": "This access code has already been used. Ask your instructor.",
            },
        )

    if not verify_access_code_hash(norm_code, getattr(student, "access_code_hash", None)):
        # Detect cross-student code substitution attempt as tamper_attempt.
        other_active = (
            db.query(Student)
            .filter(
                Student.id != student.id,
                Student.access_code_hash.isnot(None),
                Student.access_code_used.is_(False),
                Student.access_code_revoked.is_(False),
            )
            .all()
        )
        matched_other = next(
            (o.id for o in other_active if verify_access_code_hash(norm_code, o.access_code_hash)),
            None,
        )
        if matched_other is not None and log_failures:
            _record_security_incident(
                db,
                student_id=student.id,
                session_id=latest_session.id if latest_session is not None else None,
                attempt_number=student.current_attempt_number,
                incident_type="tamper_attempt",
                data={
                    "reason": "submitted_code_for_another_student",
                    "submitted_student_id": student.id,
                    "target_student_id": matched_other,
                },
            )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "invalid_code", "message": "Invalid access code for this Student ID."},
        )

    return student


def grant_student_reaccess(
    db: OrmSession,
    student_id: str,
    reason: str,
    custom_code: str | None = None,
) -> tuple[Student, str]:
    """Authorize a new attempt with a new hashed access code while keeping prior attempts intact."""
    cleaned_reason = reason.strip()
    if not cleaned_reason:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="A reason is required to grant re-access.",
        )

    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")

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

    plain_code, code_hash = prepare_access_code(db, custom_code=custom_code, exclude_student_id=student.id)
    student.current_attempt_number = curr_att + 1
    student.access_code = None
    student.access_code_hash = code_hash
    student.access_code_used = False
    student.access_code_revoked = False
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
    return student, plain_code


def import_roster_csv_stream(handle: TextIO, db: OrmSession) -> dict[str, Any]:
    """Upsert Student assignments from CSV stream with hashed access codes."""
    created = 0
    updated = 0
    skipped = 0
    locked_skipped = 0
    issued_codes: list[dict[str, str]] = []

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
        raw_code = str(row.get("access_code") or "").strip() or None

        if photo_path is not None:
            face_check = validate_reference_face(Path(photo_path))
            if not face_check["valid"]:
                skipped += 1
                continue

        existing = db.get(Student, sid)
        if existing is None:
            plain_code, code_hash = prepare_access_code(db, custom_code=raw_code)
            db.add(
                Student(
                    id=sid,
                    name=name,
                    question_set_id=qset,
                    enrollment_photo_path=photo_path,
                    access_code=None,
                    access_code_hash=code_hash,
                    access_code_used=False,
                    access_code_revoked=False,
                    max_attempts=2,
                    current_attempt_number=1,
                    failed_face_attempts=0,
                    face_locked=False,
                    created_at=datetime.now(timezone.utc),
                )
            )
            db.flush()
            created += 1
            issued_codes.append({"student_id": sid, "access_code": plain_code})
        elif has_student_started_session(db, sid):
            locked_skipped += 1
        else:
            existing.name = name
            existing.question_set_id = qset
            if photo_path is not None:
                existing.enrollment_photo_path = photo_path
            if not existing.access_code_hash:
                plain_code, code_hash = prepare_access_code(db, custom_code=raw_code, exclude_student_id=sid)
                existing.access_code_hash = code_hash
                existing.access_code_used = False
                existing.access_code_revoked = False
                issued_codes.append({"student_id": sid, "access_code": plain_code})
            updated += 1

    db.commit()
    return {
        "created": created,
        "updated": updated,
        "skipped": skipped,
        "locked_skipped": locked_skipped,
        "issued_codes": issued_codes,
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
