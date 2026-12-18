"""Session endpoints for starting sessions, logging incidents, and fetching reports."""

from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session as OrmSession

from app.database import get_db
from app.models import Answer, Incident, Session, Student
from app.schemas import (
    AnswerSubmitRequest,
    AnswerSubmitResponse,
    IncidentOut,
    SessionEventRequest,
    SessionEventResponse,
    SessionReportResponse,
    SessionStartRequest,
    SessionStartResponse,
)
from app.scorer import communication_score, get_question_by_id, score_answer

router = APIRouter(prefix="/session", tags=["session"])

STUB_FIRST_QUESTION = "Explain the difference between a process and a thread."


def _ensure_student(db: OrmSession, student_id: str) -> Student:
    """Return an existing student or create a placeholder record for stub sessions."""
    student = db.get(Student, student_id)
    if student is not None:
        return student
    student = Student(id=student_id, name=f"Student {student_id}", enrollment_photo_path=None)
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


@router.post("/start", response_model=SessionStartResponse)
def start_session(
    request: SessionStartRequest,
    db: OrmSession = Depends(get_db),
) -> SessionStartResponse:
    """Start a new viva proctoring session with stubbed identity and first question."""
    _ensure_student(db, request.student_id)
    session = Session(
        id=str(uuid4()),
        student_id=request.student_id,
        question_set_id=request.question_set_id,
        status="active",
        started_at=datetime.now(timezone.utc),
        ended_at=None,
        identity_verified=True,
    )
    db.add(session)
    db.commit()
    return SessionStartResponse(
        session_id=session.id,
        identity_verified=session.identity_verified,
        first_question=STUB_FIRST_QUESTION,
    )


@router.post("/{session_id}/event", response_model=SessionEventResponse)
def log_session_event(
    session_id: str,
    request: SessionEventRequest,
    db: OrmSession = Depends(get_db),
) -> SessionEventResponse:
    """Persist an incident event for an existing viva session."""
    _get_session_or_404(db, session_id)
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


@router.post("/{session_id}/answer", response_model=AnswerSubmitResponse)
def submit_session_answer(
    session_id: str,
    request: AnswerSubmitRequest,
    db: OrmSession = Depends(get_db),
) -> AnswerSubmitResponse:
    """Score a student answer and persist the Answer row in SQLite."""
    _get_session_or_404(db, session_id)
    question = get_question_by_id(request.question_id)
    if question is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Question '{request.question_id}' not found in question bank.",
        )

    subject_result = score_answer(request.transcript, question)
    comm_result = communication_score(request.transcript, request.duration_seconds)

    answer_row = Answer(
        session_id=session_id,
        question_id=request.question_id,
        transcript=request.transcript,
        subject_score=subject_result["subject_score"],
        comm_score=comm_result["score_out_of_10"],
    )
    db.add(answer_row)
    db.commit()

    return AnswerSubmitResponse(
        question_id=request.question_id,
        subject_score=subject_result["subject_score"],
        max_marks=subject_result["max_marks"],
        concepts=subject_result["concepts"],
        communication=comm_result,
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
