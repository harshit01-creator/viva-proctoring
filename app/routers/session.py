"""Session endpoints for starting sessions, logging incidents, scoring answers, and reports."""

import json
import logging
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse
from pydantic import ValidationError
from sqlalchemy.orm import Session as OrmSession
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.assignments import resolve_student_for_session_start
from app.auth import require_instructor, require_student_portal, require_student_session
from app.copied_indicator import evaluate_copied_indicator, has_cached_model_answer
from app.database import get_db
from app.flow import (
    advance_flow,
    get_expected_question_id,
    get_session_question_order,
    init_session_flow,
    load_questions_for_set,
    restore_session_flow,
)
from app.identity import decode_image, load_identity_config, verify_identity
from app.models import Answer, Incident, QuestionSet, Session, Student
from app.question_sets import (
    format_instructor_set_label,
    format_set_display,
    resolve_effective_question_set,
)
from app.monitor import (
    _save_incident_frame,
    evaluate_periodic_identity_recheck,
    load_monitor_config,
    process_frame_with_details,
    record_event_snapshot_clip,
    refresh_pending_incident_clips,
    should_debounce_browser_event,
)
from app.refinement import enqueue_answer_refinement
from app.report import (
    ALLOWED_EVENT_TYPES,
    build_session_report,
    compute_warning_level,
    effective_warn_at,
    finalize_session_record,
    load_report_config,
    render_report_html,
)
from app.schemas import (
    AnswerSubmitRequest,
    AnswerSubmitResponse,
    FrameProcessResponse,
    SessionEndResponse,
    SessionEventRequest,
    SessionEventResponse,
    SessionReportResponse,
    SessionStartRequest,
    SessionStartResponse,
    SessionStudentStatusResponse,
    StudentLookupRequest,
    StudentLookupResponse,
)
from app.scorer import communication_score, get_question_by_id, score_answer_initial
from app.stt import SUPPORTED_AUDIO_FORMATS, save_answer_wav, transcribe_with_timing

router = APIRouter(prefix="/session", tags=["session"])
logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

ALLOWED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
ALLOWED_IMAGE_CONTENT_TYPES = frozenset(
    {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}
)
ALLOWED_AUDIO_CONTENT_TYPES = frozenset(
    {
        "audio/webm",
        "video/webm",
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/mpeg",
        "audio/mp3",
    }
)


def _ensure_no_duplicate_active_session(db: OrmSession, student_id: str) -> None:
    """Reject starting a second concurrent active session for the same student_id."""
    active = (
        db.query(Session)
        .filter(Session.student_id == student_id, Session.status == "active")
        .first()
    )
    if active is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "duplicate_active_session",
                "message": f"Student '{student_id}' already has an active session ('{active.id}').",
                "active_session_id": active.id,
            },
        )


def _ensure_student(
    db: OrmSession,
    student_id: str,
    enrollment_photo_path: str | None = None,
) -> Student:
    """Return an existing student or create a record, updating enrollment path if supplied."""
    student = db.get(Student, student_id)
    if student is not None:
        if enrollment_photo_path is not None:
            student.enrollment_photo_path = enrollment_photo_path
            db.flush()
        return student
    student = Student(
        id=student_id,
        name=f"Student {student_id}",
        enrollment_photo_path=enrollment_photo_path,
    )
    db.add(student)
    db.flush()
    return student


def _get_session_or_404(db: OrmSession, session_id: str) -> Session:
    """Fetch a session by ID or raise a 404 HTTPException."""
    session = db.get(Session, session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    return session


def _ensure_session_not_blocked(session: Session) -> None:
    """Reject operations on sessions blocked due to failed identity or terminated by violations."""
    if session.status == "blocked" or not session.identity_verified:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Session '{session.id}' is blocked due to failed identity verification.",
        )
    if session.status == "terminated_violations":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "terminated_violations",
                "message": session.termination_reason or "Exam terminated due to repeated violations.",
                "status": session.status,
                "violation_count": int(session.violation_count or 0),
            },
        )


def _parse_event_timestamp_seconds(timestamp_str: str) -> float:
    """Parse ISO-8601 timestamp to seconds for deterministic server-side debounce."""
    try:
        normalized = timestamp_str.strip().replace("Z", "+00:00")
        return datetime.fromisoformat(normalized).timestamp()
    except ValueError:
        return time.monotonic()


def _apply_violation_increment(
    db: OrmSession,
    session: Session,
    increment: int,
) -> tuple[int, int, int, str, bool, str | None]:
    """Increment Session.violation_count, auto-terminate at max_violations, and finalize report."""
    risk_cfg = load_report_config()
    max_violations = int(risk_cfg.max_violations)
    warn_at = effective_warn_at(risk_cfg)

    if increment > 0:
        session.violation_count = int(session.violation_count or 0) + int(increment)

    count = int(session.violation_count or 0)
    terminated = False
    if count >= max_violations and session.status != "terminated_violations":
        session.status = "terminated_violations"
        session.ended_at = datetime.now(timezone.utc)
        session.termination_reason = (
            f"Exam ended automatically after reaching violation limit ({count}/{max_violations})."
        )
        terminated = True
        finalize_session_record(db, session, config=risk_cfg)
    elif session.status == "terminated_violations":
        terminated = True

    warning_level = compute_warning_level(count, warn_at, max_violations)
    return count, max_violations, warn_at, warning_level, terminated, session.termination_reason


async def _read_bounded_upload(
    upload: StarletteUploadFile,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> bytes:
    """Read an uploaded file in chunks and reject payloads larger than max_bytes with 413."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_image_upload(upload: StarletteUploadFile, raw_bytes: bytes) -> np.ndarray:
    """Validate uploaded image extension/MIME/content and return BGR ndarray or raise 415."""
    suffix = Path(upload.filename or "").suffix.lower()
    content_type = (upload.content_type or "").lower().split(";")[0].strip()

    if suffix and suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported image extension '{suffix}'.",
        )
    if (
        content_type
        and content_type != "application/octet-stream"
        and content_type not in ALLOWED_IMAGE_CONTENT_TYPES
    ):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported image media type '{content_type}'.",
        )

    decoded = decode_image(raw_bytes)
    if decoded is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Uploaded file is not a valid readable image.",
        )
    return decoded


def _validate_audio_upload(upload: StarletteUploadFile, raw_bytes: bytes) -> None:
    """Validate uploaded audio extension/MIME/container or raise 415."""
    suffix = Path(upload.filename or "").suffix.lower()
    content_type = (upload.content_type or "").lower().split(";")[0].strip()

    if suffix not in SUPPORTED_AUDIO_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported audio format '{suffix}'. Supported: .webm, .wav, .mp3.",
        )
    if (
        content_type
        and content_type != "application/octet-stream"
        and content_type not in ALLOWED_AUDIO_CONTENT_TYPES
    ):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported audio media type '{content_type}'.",
        )
    if raw_bytes:
        # Reject non-audio payloads disguised with an audio filename extension.
        import av
        import io

        try:
            with av.open(io.BytesIO(raw_bytes)) as container:
                if not container.streams.audio:
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail="Uploaded file contains no audio stream.",
                    )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Uploaded file could not be decoded as valid audio.",
            ) from exc


def _save_upload_bytes(
    raw_bytes: bytes,
    original_filename: str | None,
    target_dir: Path,
    filename_prefix: str,
    default_suffix: str = ".jpg",
) -> Path:
    """Persist validated upload bytes to disk and return the saved file path."""
    target_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(original_filename or "").suffix.lower() or default_suffix
    dest = target_dir / f"{filename_prefix}{suffix}"
    dest.write_bytes(raw_bytes)
    return dest


@router.post("/lookup", response_model=StudentLookupResponse)
def lookup_assignment_by_id(
    payload: StudentLookupRequest,
    cookie_student_id: str = Depends(require_student_portal),
    db: OrmSession = Depends(get_db),
) -> StudentLookupResponse:
    """Return read-only assignment metadata strictly for the logged-in student cookie ID."""
    sent_sid = (payload.student_id or "").strip()
    if sent_sid and sent_sid != cookie_student_id:
        from app.assignments import _record_security_incident

        _record_security_incident(
            db,
            student_id=cookie_student_id,
            incident_type="tamper_attempt",
            detail={"field": "student_id", "sent": sent_sid, "assigned": cookie_student_id, "endpoint": "/session/lookup"},
        )
    student = resolve_student_for_session_start(
        db, cookie_student_id, log_failures=False
    )
    eff_qs, is_auto = resolve_effective_question_set(db, student.question_set_id)
    eff_qset_id = eff_qs.id if eff_qs is not None else (student.question_set_id or "")
    questions = load_questions_for_set(eff_qset_id, db=db)
    qset_label, qset_ver = format_set_display(eff_qs, eff_qset_id)
    qset_display = format_instructor_set_label(eff_qs, eff_qset_id, is_auto=is_auto)
    return StudentLookupResponse(
        student_id=student.id,
        name=student.name,
        question_set_id=eff_qset_id,
        question_set_label=qset_label,
        question_set_version=qset_ver,
        question_set_is_auto=is_auto,
        question_set_display=qset_display,
        question_count=len(questions),
        attempt_number=int(getattr(student, "current_attempt_number", 1) or 1),
        max_attempts=int(getattr(student, "max_attempts", 2) or 2),
        window_start=student.window_start.isoformat() if student.window_start else None,
        window_end=student.window_end.isoformat() if student.window_end else None,
    )


def _detect_tamper_attempt(
    student: Student,
    sent_name: str | None,
    sent_question_set_id: str | None,
    sent_attempt: str | None = None,
    effective_question_set_id: str | None = None,
    sent_student_id: str | None = None,
    cookie_student_id: str | None = None,
) -> dict[str, object] | None:
    """Return tamper metadata if client attempted to override assigned ID, name, paper, or attempt."""
    mismatches: dict[str, dict[str, str]] = {}
    expected_sid = cookie_student_id or student.id
    if sent_student_id and sent_student_id.strip() and sent_student_id.strip() != expected_sid:
        mismatches["student_id"] = {"sent": sent_student_id.strip(), "assigned": expected_sid}
    if sent_name and sent_name.strip() and sent_name.strip() != student.name:
        mismatches["name"] = {"sent": sent_name.strip(), "assigned": student.name}
    expected_set = effective_question_set_id or student.question_set_id
    if (
        sent_question_set_id
        and sent_question_set_id.strip()
        and sent_question_set_id.strip() not in (student.question_set_id, expected_set)
    ):
        mismatches["question_set_id"] = {
            "sent": sent_question_set_id.strip(),
            "assigned": student.question_set_id or expected_set,
        }
    if sent_attempt and sent_attempt.strip():
        try:
            if int(sent_attempt.strip()) != int(student.current_attempt_number or 1):
                mismatches["attempt_number"] = {
                    "sent": sent_attempt.strip(),
                    "assigned": str(student.current_attempt_number or 1),
                }
        except ValueError:
            mismatches["attempt_number"] = {"sent": sent_attempt.strip(), "assigned": str(student.current_attempt_number or 1)}
    return mismatches or None


@router.post("/start", response_model=SessionStartResponse)
async def start_session(
    request: Request,
    cookie_student_id: str = Depends(require_student_portal),
    db: OrmSession = Depends(get_db),
) -> SessionStartResponse:
    """Verify student cookie ID + live face match against instructor reference photo before starting."""
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" not in content_type:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="multipart/form-data with webcam frame is required.",
        )

    form = await request.form()
    sent_student_id = str(form.get("student_id") or "").strip() or None
    student_id = cookie_student_id
    sent_name = str(form.get("name") or form.get("student_name") or "").strip() or None
    sent_qset = str(form.get("question_set_id") or "").strip() or None
    sent_attempt = str(form.get("attempt_number") or "").strip() or None
    enrollment_photo = form.get("enrollment_photo")
    frame_upload = form.get("frame")

    # Validate uploaded binaries before assignment lookup so 413/415 security checks hold deterministically.
    if isinstance(enrollment_photo, StarletteUploadFile):
        enroll_bytes_probe = await _read_bounded_upload(enrollment_photo)
        _validate_image_upload(enrollment_photo, enroll_bytes_probe)

    if not isinstance(frame_upload, StarletteUploadFile):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Webcam frame image is required for face verification before starting.",
        )
    frame_bytes = await _read_bounded_upload(frame_upload)
    frame_bgr = _validate_image_upload(frame_upload, frame_bytes)

    student = resolve_student_for_session_start(db, student_id, log_failures=True)
    _ensure_no_duplicate_active_session(db, student.id)
    eff_qs, is_auto = resolve_effective_question_set(db, student.question_set_id)
    eff_qset_id = eff_qs.id if eff_qs is not None else (student.question_set_id or "")
    tamper_info = _detect_tamper_attempt(
        student,
        sent_name,
        sent_qset,
        sent_attempt,
        effective_question_set_id=eff_qset_id,
        sent_student_id=sent_student_id,
        cookie_student_id=cookie_student_id,
    )

    enroll_path = Path(student.enrollment_photo_path or "")
    if not student.enrollment_photo_path or not enroll_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Instructor reference photo is missing for this student.",
        )

    cfg = load_identity_config()
    verify_res = verify_identity(frame_bgr, enroll_path, config=cfg)
    verified = bool(verify_res["verified"])
    now = datetime.now(timezone.utc)
    attempt_num = int(getattr(student, "current_attempt_number", 1) or 1)

    if not verified:
        # Mismatch: do NOT start a session and do NOT consume the one-time code.
        mon_cfg = load_monitor_config()
        mismatch_path = _save_incident_frame(
            frame_bgr, f"{student.id}_att{attempt_num}", mon_cfg.incidents_dir
        )
        student.failed_face_attempts = int(getattr(student, "failed_face_attempts", 0) or 0) + 1
        if student.failed_face_attempts >= 3:
            student.face_locked = True
        db.add(
            Incident(
                session_id=None,
                student_id=student.id,
                attempt_number=attempt_num,
                type="identity_mismatch",
                timestamp=now.isoformat(),
                frame_path=mismatch_path,
                confidence=float(verify_res["distance"]),
                data_json=json.dumps(
                    {
                        "reason": verify_res["reason"],
                        "distance": verify_res["distance"],
                        "threshold": verify_res["threshold"],
                        "failed_face_attempts": student.failed_face_attempts,
                        "face_locked": bool(student.face_locked),
                        "tamper": tamper_info,
                    }
                ),
            )
        )
        db.commit()
        msg = (
            "Entry locked after 3 failed face matches. Ask your instructor to unlock."
            if student.face_locked
            else "Face does not match the registered photo"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "face_locked" if student.face_locked else "identity_mismatch",
                "message": msg,
                "identity_verified": False,
                "status": "rejected",
                "distance": verify_res["distance"],
                "threshold": verify_res["threshold"],
                "reason": verify_res["reason"],
                "failed_face_attempts": student.failed_face_attempts,
                "face_locked": bool(student.face_locked),
            },
        )

    session_id = str(uuid4())
    session_token = secrets.token_urlsafe(32)
    first_q = init_session_flow(session_id, eff_qset_id, db=db)
    ordered_ids = get_session_question_order(session_id)

    session = Session(
        id=session_id,
        student_id=student.id,
        question_set_id=eff_qset_id,
        question_set_auto=is_auto,
        attempt_number=attempt_num,
        session_token=session_token,
        question_order_json=json.dumps(ordered_ids) if ordered_ids else None,
        status="active",
        started_at=now,
        ended_at=None,
        identity_verified=True,
    )
    db.add(session)
    student.attempt_used = True
    student.failed_face_attempts = 0
    if tamper_info is not None:
        tamper_path = _save_incident_frame(frame_bgr, session_id, load_monitor_config().incidents_dir)
        db.add(
            Incident(
                session_id=session_id,
                student_id=student.id,
                attempt_number=attempt_num,
                type="tamper_attempt",
                timestamp=now.isoformat(),
                frame_path=tamper_path,
                data_json=json.dumps(tamper_info),
            )
        )
        session.violation_count = 1
    db.commit()

    qset_label, qset_ver = format_set_display(eff_qs, eff_qset_id)
    qset_display = format_instructor_set_label(eff_qs, eff_qset_id, is_auto=is_auto)

    return SessionStartResponse(
        session_id=session.id,
        session_token=session_token,
        student_id=student.id,
        student_name=student.name,
        question_set_id=eff_qset_id,
        question_set_label=qset_label,
        question_set_version=qset_ver,
        question_set_is_auto=is_auto,
        question_set_display=qset_display,
        attempt_number=attempt_num,
        max_attempts=int(getattr(student, "max_attempts", 2) or 2),
        identity_verified=True,
        first_question=first_q["question"] if first_q else "",
        first_question_id=first_q["q_id"] if first_q else "",
        distance=verify_res["distance"],
        threshold=verify_res["threshold"],
        status="active",
    )


@router.post("/{session_id}/event", response_model=SessionEventResponse)
async def log_session_event(
    session_id: str,
    http_request: Request,
    session: Session = Depends(require_student_session),
    db: OrmSession = Depends(get_db),
) -> SessionEventResponse:
    """Persist a proctoring incident event (JSON or multipart with camera snapshot)."""
    _ensure_session_not_blocked(session)

    content_type = http_request.headers.get("content-type", "").lower()
    snapshot_bgr: np.ndarray | None = None
    if "multipart/form-data" in content_type:
        form = await http_request.form()
        raw_type = str(form.get("type") or "").strip()
        raw_ts = str(form.get("timestamp") or "").strip() or datetime.now(timezone.utc).isoformat()
        raw_data_field = form.get("data")
        parsed_data: dict[str, object] = {}
        if isinstance(raw_data_field, str) and raw_data_field.strip():
            try:
                loaded_data = json.loads(raw_data_field)
                if isinstance(loaded_data, dict):
                    parsed_data = loaded_data
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="Invalid JSON in multipart 'data' field.",
                ) from exc
        snap_upload = form.get("snapshot") or form.get("frame")
        if isinstance(snap_upload, StarletteUploadFile):
            snap_bytes = await _read_bounded_upload(snap_upload)
            if snap_bytes:
                snapshot_bgr = _validate_image_upload(snap_upload, snap_bytes)
        try:
            event_req = SessionEventRequest(type=raw_type, timestamp=raw_ts, data=parsed_data)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=json.loads(exc.json()),
            ) from exc
    else:
        try:
            event_req = SessionEventRequest.model_validate(await http_request.json())
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=json.loads(exc.json()),
            ) from exc

    normalized_type = event_req.type.strip().lower()
    if normalized_type not in ALLOWED_EVENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported event type: '{event_req.type}'.",
        )

    raw_confidence = event_req.data.get("confidence")
    confidence = float(raw_confidence) if raw_confidence is not None else None
    raw_frame_path = event_req.data.get("frame_path")
    frame_path = str(raw_frame_path) if raw_frame_path is not None else None
    raw_seconds_away = event_req.data.get("seconds_away")
    seconds_away: float | None = None
    if raw_seconds_away is not None:
        try:
            seconds_away = float(raw_seconds_away)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="seconds_away must be numeric.",
            ) from exc
        if seconds_away < 0.0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="seconds_away must be >= 0.",
            )

    event_ts_s = _parse_event_timestamp_seconds(event_req.timestamp)
    if should_debounce_browser_event(session_id, normalized_type, event_ts_s, debounce_seconds=1.5):
        vcount, max_v, warn_at, warn_lvl, terminated, reason = _apply_violation_increment(db, session, 0)
        return SessionEventResponse(
            status="debounced",
            frame_path=None,
            violation_count=vcount,
            max_violations=max_v,
            warn_at=warn_at,
            warning_level=warn_lvl,
            terminated=terminated,
            termination_reason=reason,
        )

    clip_path: str | None = None
    mon_cfg = load_monitor_config()
    if snapshot_bgr is not None:
        frame_path = _save_incident_frame(snapshot_bgr, session_id, mon_cfg.incidents_dir)
    clip_path = record_event_snapshot_clip(
        session_id,
        snapshot_bgr,
        mon_cfg.incidents_dir,
    ) or None

    data_json = json.dumps(event_req.data) if event_req.data else None
    incident = Incident(
        session_id=session_id,
        type=normalized_type,
        timestamp=event_req.timestamp,
        frame_path=frame_path,
        clip_path=clip_path,
        confidence=confidence,
        seconds_away=seconds_away,
        data_json=data_json,
    )
    db.add(incident)
    db.flush()
    vcount, max_v, warn_at, warn_lvl, terminated, reason = _apply_violation_increment(db, session, 1)
    db.commit()
    return SessionEventResponse(
        status="logged",
        frame_path=frame_path,
        violation_count=vcount,
        max_violations=max_v,
        warn_at=warn_at,
        warning_level=warn_lvl,
        terminated=terminated,
        termination_reason=reason,
    )


@router.post("/{session_id}/frame", response_model=FrameProcessResponse)
async def process_session_frame(
    session_id: str,
    frame: UploadFile = File(...),
    jpeg_quality: float | None = Form(default=None),
    session: Session = Depends(require_student_session),
    db: OrmSession = Depends(get_db),
) -> FrameProcessResponse:
    """Inspect an uploaded webcam frame for malpractice, log frame quality, and return debug telemetry."""
    _ensure_session_not_blocked(session)

    frame_bytes = await _read_bounded_upload(frame)
    frame_bgr = _validate_image_upload(frame, frame_bytes)
    h, w = frame_bgr.shape[:2]

    logger.info(
        "Frame received session=%s size=%dx%d bytes=%d jpeg_quality=%s",
        session_id,
        w,
        h,
        len(frame_bytes),
        f"{jpeg_quality:.2f}" if jpeg_quality is not None else "unspecified",
    )
    if w < 640 or h < 480:
        logger.warning("Low-resolution frame (%dx%d < 640x480) received for session=%s", w, h, session_id)
    if jpeg_quality is not None and jpeg_quality < 0.85:
        logger.warning("Low JPEG quality (%.2f < 0.85) received for session=%s", jpeg_quality, session_id)

    cfg = load_monitor_config()
    risk_cfg = load_report_config()
    flags, inspection = process_frame_with_details(session_id, frame_bgr, db=db, config=cfg)
    episode_inc = int(inspection.get("episode_increment", 0))

    if inspection["face_info"].get("face_count", 0) >= 1:
        student_row = db.get(Student, session.student_id)
        if student_row and student_row.enrollment_photo_path:
            recheck = evaluate_periodic_identity_recheck(
                session_id,
                frame_bgr,
                student_row.enrollment_photo_path,
                student_id=session.student_id,
                attempt_number=int(getattr(session, "attempt_number", 1) or 1),
                interval_minutes=risk_cfg.face_recheck_interval_minutes,
                consecutive_required=risk_cfg.face_recheck_consecutive_failures,
                db=db,
                config=cfg,
            )
            if recheck.get("flagged") and recheck.get("flag"):
                flags.append(recheck["flag"])
                episode_inc += int(recheck.get("episode_increment", 0))

    vcount, max_v, warn_at, warn_lvl, terminated, reason = _apply_violation_increment(
        db, session, episode_inc
    )
    db.commit()

    face_info = inspection["face_info"]
    debug_payload = {
        "frame_width": inspection["frame_width"],
        "frame_height": inspection["frame_height"],
        "frame_bytes": len(frame_bytes),
        "jpeg_quality": round(float(jpeg_quality), 3) if jpeg_quality is not None else None,
        "face_count": face_info["face_count"],
        "face_boxes": face_info["face_boxes"],
        "yaw_degrees": face_info["yaw_degrees"],
        "pitch_degrees": face_info.get("pitch_degrees"),
        "baseline_yaw_degrees": face_info.get("baseline_yaw_degrees"),
        "gaze_calibrating": bool(face_info.get("gaze_calibrating", False)),
        "seconds_since_last_face": inspection["seconds_since_last_face"],
        "yolo_detections": inspection["object_detections"],
        "thresholds": {
            "yolo_imgsz": cfg.yolo_imgsz,
            "yolo_class_conf": cfg.yolo_class_conf,
            "consecutive_object_detections": cfg.consecutive_object_detections,
            "frame_interval_ms": cfg.frame_interval_ms,
            "no_face_seconds": cfg.no_face_seconds,
            "gaze_yaw_threshold_degrees": cfg.gaze_yaw_threshold_degrees,
            "gaze_away_seconds": cfg.gaze_away_seconds,
            "multiple_faces_confirm_frames": cfg.multiple_faces_confirm_frames,
        },
    }
    return FrameProcessResponse(
        session_id=session_id,
        flags=flags,
        latency_ms=inspection["latency_ms"],
        violation_count=vcount,
        max_violations=max_v,
        warn_at=warn_at,
        warning_level=warn_lvl,
        terminated=terminated,
        termination_reason=reason,
        debug=debug_payload,
    )


@router.post("/{session_id}/answer", response_model=AnswerSubmitResponse)
async def submit_session_answer(
    session_id: str,
    request: Request,
    session: Session = Depends(require_student_session),
    db: OrmSession = Depends(get_db),
) -> AnswerSubmitResponse:
    """Accept audio or transcript, transcribe if audio, score, persist, and advance flow."""
    _ensure_session_not_blocked(session)

    speech_timing: dict[str, Any] | None = None
    saved_answer_audio_path: str | None = None
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" in content_type:
        form = await request.form()
        question_id = str(form.get("question_id", "")).strip()
        if not question_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="question_id is required.",
            )

        audio_upload = form.get("audio")
        if isinstance(audio_upload, StarletteUploadFile):
            audio_bytes = await _read_bounded_upload(audio_upload)
            _validate_audio_upload(audio_upload, audio_bytes)

            cfg = load_identity_config()
            mon_cfg = load_monitor_config()
            audio_stem = f"{session_id}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}_ans"
            saved_answer_audio_path = save_answer_wav(
                audio_bytes,
                audio_upload.filename,
                Path(mon_cfg.incidents_dir),
                audio_stem,
            )
            audio_path = _save_upload_bytes(
                audio_bytes,
                audio_upload.filename,
                Path(cfg.uploads_dir),
                f"{session_id}_{uuid4().hex[:8]}_audio",
                default_suffix=".wav",
            )
            try:
                stt_res = transcribe_with_timing(audio_path)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_415_UNPROCESSABLE_TYPE if hasattr(status, "HTTP_415_UNPROCESSABLE_TYPE") else status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail=str(exc),
                ) from exc
            transcript = stt_res["text"]
            speech_timing = stt_res.get("speech_timing")
            raw_dur = form.get("duration_seconds")
            duration_seconds = (
                float(stt_res["duration_seconds"])
                if stt_res["duration_seconds"] > 0.0
                else (float(raw_dur) if raw_dur is not None else 0.0)
            )
        else:
            transcript = str(form.get("transcript", ""))
            raw_dur = form.get("duration_seconds")
            if raw_dur is None or float(raw_dur) <= 0.0:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="duration_seconds > 0 is required for transcript answers.",
                )
            duration_seconds = float(raw_dur)
    else:
        payload = AnswerSubmitRequest.model_validate(await request.json())
        question_id = payload.question_id
        transcript = payload.transcript
        duration_seconds = payload.duration_seconds

    if session.status == "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "session_finished", "message": "Viva session has already completed."},
        )

    if session.question_order_json and not get_session_question_order(session_id):
        try:
            ordered_qids = json.loads(session.question_order_json)
        except json.JSONDecodeError:
            ordered_qids = []
        if ordered_qids:
            prior_qids = [
                row.question_id
                for row in db.query(Answer)
                .filter(Answer.session_id == session_id)
                .order_by(Answer.id.asc())
                .all()
            ]
            restore_session_flow(session_id, session.question_set_id, ordered_qids, prior_qids, db=db)

    expected_qid, flow_done = get_expected_question_id(session_id, session.question_set_id, db=db)
    if flow_done or (expected_qid is not None and question_id != expected_qid):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "wrong_question_order",
                "message": f"Out-of-order or unauthorized question '{question_id}' (expected '{expected_qid}').",
                "expected_question_id": expected_qid,
            },
        )

    question = get_question_by_id(question_id, db=db, question_set_id=session.question_set_id)
    if question is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Question '{question_id}' not found in question bank.",
        )

    subject_result, pending_items = score_answer_initial(transcript, question)
    comm_result = communication_score(transcript, duration_seconds, speech_timing=speech_timing)
    has_pending = len(pending_items) > 0
    needs_bg_model_cache = bool(transcript.strip()) and not has_cached_model_answer(question_id)
    # Defer instructor-only copied_indicator MiniLM encoding to the background worker whenever background work runs.
    if has_pending or needs_bg_model_cache:
        copied_indicator = None
    else:
        copied_indicator = evaluate_copied_indicator(
            transcript,
            question,
            comm_result=comm_result,
            speech_timing=speech_timing,
            allow_live_ollama=False,
        )
    refinement_status = "pending" if has_pending else "finalized"

    answer_row = Answer(
        session_id=session_id,
        question_id=question_id,
        transcript=transcript,
        subject_score=subject_result["subject_score"],
        max_marks=subject_result["max_marks"],
        comm_score=comm_result["score_out_of_10"],
        concepts_json=json.dumps(subject_result["concepts"]),
        copied_indicator_json=json.dumps(copied_indicator) if copied_indicator is not None else None,
        comm_details_json=json.dumps(comm_result.get("confidence_details") or {"confidence": comm_result.get("confidence", 0.0), "confidence_note": comm_result.get("confidence_note")}),
        refinement_status=refinement_status,
        llm_refined=False,
        audio_path=saved_answer_audio_path,
    )
    db.add(answer_row)

    flow_res = advance_flow(
        session_id=session_id,
        question_id=question_id,
        score_result=subject_result,
        question_set_id=session.question_set_id,
        db=db,
    )
    if flow_res["finished"]:
        session.status = "completed"
        session.ended_at = datetime.now(timezone.utc)
        finalize_session_record(db, session)
    db.commit()
    db.refresh(answer_row)

    if has_pending or needs_bg_model_cache:
        enqueue_answer_refinement(
            db.get_bind(),
            answer_row.id,
            session_id,
            question,
            subject_result["concepts"],
            pending_items,
            transcript=transcript,
            comm_result=comm_result,
            speech_timing=speech_timing,
        )

    return AnswerSubmitResponse(
        answer_id=answer_row.id,
        question_id=question_id,
        transcript=transcript,
        subject_score=subject_result["subject_score"],
        max_marks=subject_result["max_marks"],
        concepts=subject_result["concepts"],
        communication=comm_result,
        refinement_status=refinement_status,
        llm_refined=False,
        next_question=flow_res["next_question"],
        next_question_id=flow_res["next_question_id"],
        is_followup=flow_res["is_followup"],
        finished=flow_res["finished"],
    )


@router.post("/{session_id}/end", response_model=SessionEndResponse)
def end_session(
    session_id: str,
    session: Session = Depends(require_student_session),
    db: OrmSession = Depends(get_db),
) -> SessionEndResponse:
    """Mark an active viva session as completed and record its end timestamp."""
    if session.status == "blocked" or not session.identity_verified:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Session '{session.id}' is blocked due to failed identity verification.",
        )
    if session.status not in ("completed", "terminated_violations"):
        refresh_pending_incident_clips(session_id, time.monotonic() + 3.0)
        session.status = "completed"
        session.ended_at = datetime.now(timezone.utc)
        finalize_session_record(db, session)
        db.commit()
    return SessionEndResponse(status="ended")


@router.get("/{session_id}/status", response_model=SessionStudentStatusResponse)
def get_student_session_status(
    session_id: str,
    session: Session = Depends(require_student_session),
    db: OrmSession = Depends(get_db),
) -> SessionStudentStatusResponse:
    """Return student-safe scoring/refinement status (no incidents, photos, or other students)."""
    _ = session
    report_data = build_session_report(db, session_id)
    safe_questions = [
        {
            "question_id": q.get("question_id", ""),
            "question": q.get("question", ""),
            "marks": q.get("marks", 0.0),
            "concepts_covered": q.get("concepts_covered", []),
            "concepts_missed": q.get("concepts_missed", []),
            "comm_score": q.get("comm_score", 0.0),
            "refinement_status": q.get("refinement_status", "finalized"),
            "llm_refined": bool(q.get("llm_refined", False)),
        }
        for q in (report_data.get("per_question") or [])
    ]
    return SessionStudentStatusResponse(
        session_id=session_id,
        status=str(report_data["status"]),
        refinement_status=str(report_data.get("refinement_status", "finalized")),
        llm_refined=bool(report_data.get("llm_refined", False)),
        llm_refined_answers=list(report_data.get("llm_refined_answers") or []),
        subject_score_total=float(report_data.get("subject_score_total", 0.0)),
        per_question=safe_questions,
    )


@router.get("/{session_id}/report", response_model=SessionReportResponse, dependencies=[Depends(require_instructor)])
def get_session_report(
    session_id: str,
    db: OrmSession = Depends(get_db),
) -> SessionReportResponse:
    """Return the consolidated viva proctoring report in JSON format."""
    _get_session_or_404(db, session_id)
    report_data = build_session_report(db, session_id)
    return SessionReportResponse.model_validate(report_data)


@router.get("/{session_id}/report.html", response_class=HTMLResponse, dependencies=[Depends(require_instructor)])
def get_session_report_html(
    session_id: str,
    db: OrmSession = Depends(get_db),
) -> HTMLResponse:
    """Return a human-readable HTML version of the consolidated session report."""
    _get_session_or_404(db, session_id)
    report_data = build_session_report(db, session_id)
    return HTMLResponse(content=render_report_html(report_data))
