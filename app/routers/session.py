"""Session endpoints for starting sessions, logging incidents, scoring answers, and reports."""

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from sqlalchemy.orm import Session as OrmSession
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.database import get_db
from app.flow import advance_flow, init_session_flow
from app.identity import decode_image, load_identity_config, verify_identity
from app.models import Answer, Incident, Session, Student
from app.monitor import load_monitor_config, process_frame_with_details
from app.schemas import (
    AnswerSubmitRequest,
    AnswerSubmitResponse,
    FrameProcessResponse,
    IncidentOut,
    SessionEventRequest,
    SessionEventResponse,
    SessionReportResponse,
    SessionStartRequest,
    SessionStartResponse,
)
from app.scorer import communication_score, get_question_by_id, score_answer
from app.stt import transcribe

router = APIRouter(prefix="/session", tags=["session"])

STUB_FIRST_QUESTION = "Explain the difference between a process and a thread."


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
    """Reject operations on sessions blocked due to failed identity verification."""
    if session.status == "blocked" or not session.identity_verified:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Session '{session.id}' is blocked due to failed identity verification.",
        )


def _save_upload_file(upload: StarletteUploadFile, target_dir: Path, filename_prefix: str) -> Path:
    """Persist an uploaded image to disk and return its path."""
    target_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(upload.filename or "photo.jpg").suffix or ".jpg"
    dest = target_dir / f"{filename_prefix}{suffix}"
    dest.write_bytes(upload.file.read())
    return dest


@router.post("/start", response_model=SessionStartResponse)
async def start_session(
    request: Request,
    db: OrmSession = Depends(get_db),
) -> SessionStartResponse:
    """Start a viva session.

    Supports multipart/form-data with enrollment_photo + webcam frame for live
    identity verification (blocking the session on mismatch/invalid image), or
    application/json for lightweight stub testing without photos.
    """
    content_type = request.headers.get("content-type", "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        student_id = str(form.get("student_id", "")).strip()
        question_set_id = str(form.get("question_set_id", "")).strip()
        enrollment_photo = form.get("enrollment_photo")
        frame_upload = form.get("frame")

        if not student_id or not question_set_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="student_id and question_set_id are required.",
            )
        if not isinstance(enrollment_photo, StarletteUploadFile) or not isinstance(
            frame_upload, StarletteUploadFile
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Both enrollment_photo and frame files are required.",
            )

        cfg = load_identity_config()
        enroll_path = _save_upload_file(
            enrollment_photo,
            Path(cfg.uploads_dir),
            f"{student_id}_{uuid4().hex[:8]}_enroll",
        )
        frame_bytes = await frame_upload.read()
        verify_res = verify_identity(frame_bytes, enroll_path, config=cfg)

        verified = bool(verify_res["verified"])
        _ensure_student(db, student_id, enrollment_photo_path=str(enroll_path))
        now = datetime.now(timezone.utc)
        session = Session(
            id=str(uuid4()),
            student_id=student_id,
            question_set_id=question_set_id,
            status="active" if verified else "blocked",
            started_at=now,
            ended_at=None if verified else now,
            identity_verified=verified,
        )
        db.add(session)
        db.commit()

        if not verified:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "session_id": session.id,
                    "identity_verified": False,
                    "status": "blocked",
                    "distance": verify_res["distance"],
                    "threshold": verify_res["threshold"],
                    "reason": verify_res["reason"],
                },
            )

        first_q = init_session_flow(session.id, session.question_set_id)
        return SessionStartResponse(
            session_id=session.id,
            identity_verified=True,
            first_question=first_q["question"] if first_q else STUB_FIRST_QUESTION,
            distance=verify_res["distance"],
            threshold=verify_res["threshold"],
            status="active",
        )

    payload = SessionStartRequest.model_validate(await request.json())
    _ensure_student(db, payload.student_id)
    session = Session(
        id=str(uuid4()),
        student_id=payload.student_id,
        question_set_id=payload.question_set_id,
        status="active",
        started_at=datetime.now(timezone.utc),
        ended_at=None,
        identity_verified=True,
    )
    db.add(session)
    db.commit()
    first_q = init_session_flow(session.id, session.question_set_id)
    return SessionStartResponse(
        session_id=session.id,
        identity_verified=session.identity_verified,
        first_question=first_q["question"] if first_q else STUB_FIRST_QUESTION,
    )


@router.post("/{session_id}/event", response_model=SessionEventResponse)
def log_session_event(
    session_id: str,
    request: SessionEventRequest,
    db: OrmSession = Depends(get_db),
) -> SessionEventResponse:
    """Persist an incident event for an active viva session."""
    session = _get_session_or_404(db, session_id)
    _ensure_session_not_blocked(session)

    raw_confidence = request.data.get("confidence")
    confidence = float(raw_confidence) if raw_confidence is not None else None
    raw_frame_path = request.data.get("frame_path")
    frame_path = str(raw_frame_path) if raw_frame_path is not None else None

    incident = Incident(
        session_id=session_id,
        type=request.type,
        timestamp=request.timestamp,
        frame_path=frame_path,
        confidence=confidence,
    )
    db.add(incident)
    db.commit()
    return SessionEventResponse(status="logged")


@router.post("/{session_id}/frame", response_model=FrameProcessResponse)
async def process_session_frame(
    session_id: str,
    frame: UploadFile = File(...),
    db: OrmSession = Depends(get_db),
) -> FrameProcessResponse:
    """Inspect an uploaded webcam frame for malpractice and log any triggered incidents."""
    session = _get_session_or_404(db, session_id)
    _ensure_session_not_blocked(session)

    frame_bytes = await frame.read()
    frame_bgr = decode_image(frame_bytes)
    if frame_bgr is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded frame could not be decoded as an image.",
        )

    cfg = load_monitor_config()
    flags, inspection = process_frame_with_details(session_id, frame_bgr, db=db, config=cfg)
    return FrameProcessResponse(
        session_id=session_id,
        flags=flags,
        latency_ms=inspection["latency_ms"],
    )


@router.post("/{session_id}/answer", response_model=AnswerSubmitResponse)
async def submit_session_answer(
    session_id: str,
    request: Request,
    db: OrmSession = Depends(get_db),
) -> AnswerSubmitResponse:
    """Accept audio or transcript, transcribe if audio, score, persist, and advance flow."""
    session = _get_session_or_404(db, session_id)
    _ensure_session_not_blocked(session)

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
            cfg = load_identity_config()
            audio_path = _save_upload_file(
                audio_upload,
                Path(cfg.uploads_dir),
                f"{session_id}_{uuid4().hex[:8]}_audio",
            )
            try:
                stt_res = transcribe(audio_path)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=str(exc),
                ) from exc
            transcript = stt_res["text"]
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

    question = get_question_by_id(question_id)
    if question is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Question '{question_id}' not found in question bank.",
        )

    subject_result = score_answer(transcript, question)
    comm_result = communication_score(transcript, duration_seconds)

    answer_row = Answer(
        session_id=session_id,
        question_id=question_id,
        transcript=transcript,
        subject_score=subject_result["subject_score"],
        comm_score=comm_result["score_out_of_10"],
    )
    db.add(answer_row)

    flow_res = advance_flow(
        session_id=session_id,
        question_id=question_id,
        score_result=subject_result,
        question_set_id=session.question_set_id,
    )
    if flow_res["finished"]:
        session.status = "completed"
        session.ended_at = datetime.now(timezone.utc)
    db.commit()

    return AnswerSubmitResponse(
        question_id=question_id,
        transcript=transcript,
        subject_score=subject_result["subject_score"],
        max_marks=subject_result["max_marks"],
        concepts=subject_result["concepts"],
        communication=comm_result,
        next_question=flow_res["next_question"],
        next_question_id=flow_res["next_question_id"],
        is_followup=flow_res["is_followup"],
        finished=flow_res["finished"],
    )


@router.get("/{session_id}/report", response_model=SessionReportResponse)
def get_session_report(
    session_id: str,
    db: OrmSession = Depends(get_db),
) -> SessionReportResponse:
    """Return a consolidated session report with aggregated scores and logged incidents."""
    session = _get_session_or_404(db, session_id)
    incidents = (
        db.query(Incident)
        .filter(Incident.session_id == session_id)
        .order_by(Incident.id.asc())
        .all()
    )
    answers = (
        db.query(Answer)
        .filter(Answer.session_id == session_id)
        .order_by(Answer.id.asc())
        .all()
    )
    subject_total = round(
        sum(a.subject_score for a in answers if a.subject_score is not None),
        2,
    )
    comm_scores = [a.comm_score for a in answers if a.comm_score is not None]
    comm_avg = round(sum(comm_scores) / len(comm_scores), 2) if comm_scores else 0.0

    return SessionReportResponse(
        subject_score=subject_total,
        communication_score=comm_avg,
        incidents=[IncidentOut.model_validate(item) for item in incidents],
        status=session.status,
    )
