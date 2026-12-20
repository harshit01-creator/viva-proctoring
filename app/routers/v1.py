"""Official PS1 and PS5 /api/v1 contract endpoints as thin wrappers over existing modules."""

from __future__ import annotations

import base64
import json
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session as OrmSession

from app.assignments import resolve_student_for_session_start
from app.database import get_db
from app.flow import get_expected_question_id, load_questions_for_set, restore_session_flow
from app.identity import decode_image, load_identity_config, validate_reference_face, verify_identity
from app.models import Answer, Incident, QuestionSet, Session as SessionModel, Student
from app.monitor import load_monitor_config, record_event_snapshot_clip
from app.question_sets import resolve_effective_question_set, resolve_question_set
from app.report import build_session_report, finalize_session_record, load_report_config
from app.router_v1 import (
    ContractRouteTarget,
    get_contract_resource_status,
    route_contract_request,
)
from app.schemas import HealthResponse
from app.scorer import communication_score, get_question_by_id, score_answer

router = APIRouter(prefix="/api/v1", tags=["v1-contract"])


class V1SessionStartRequest(BaseModel):
    """PS5 contract start payload."""

    student_id: str = Field(..., min_length=1, max_length=64)
    question_set_id: str | None = Field(default="", max_length=64)
    enrollment_photo: str | None = Field(default=None, description="Optional base64 JPEG/PNG reference photo.")
    frame: str | None = Field(default=None, description="Optional base64 JPEG/PNG live webcam frame.")


class V1SessionStartResponse(BaseModel):
    """PS5 contract start response."""

    session_id: str
    identity_verified: bool


class V1SessionEventRequest(BaseModel):
    """PS5 contract session event payload."""

    type: Literal["malpractice_flag", "answer", "transcript"]
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(..., min_length=1)


class V1SessionEventResponse(BaseModel):
    """Thin acknowledgment response for /api/v1/session/{id}/event."""

    status: str
    type: str
    details: dict[str, Any] = Field(default_factory=dict)


class V1ReportFlag(BaseModel):
    """PS5 contract flag item."""

    model_config = ConfigDict(extra="forbid")

    type: str
    timestamp: str


class V1SessionReportResponse(BaseModel):
    """PS5 exact report contract shape (extra consolidated info under 'details')."""

    model_config = ConfigDict(extra="forbid")

    subject_score: float
    communication_score: float
    flags: list[V1ReportFlag]
    details: dict[str, Any] = Field(default_factory=dict)


class V1RouteRequest(BaseModel):
    """PS1 contract routing request."""

    request_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1)
    complexity_hint: Literal["low", "medium", "high"] | None = Field(default=None)


class V1RouteResponse(BaseModel):
    """PS1 contract routing response."""

    request_id: str
    routed_to: ContractRouteTarget
    reasoning: str
    latency_ms: float
    estimated_cost: float


class V1ResourceStatusResponse(BaseModel):
    """PS1 contract resource status response."""

    ram_available_mb: float
    cpu_load_pct: float
    bandwidth_kbps: float
    api_quota_remaining: int
    source: str


def _decode_base64_image(raw_b64: str) -> bytes:
    """Decode raw or data-URI base64 image string to bytes."""
    cleaned = raw_b64.strip()
    if "," in cleaned and cleaned.lower().startswith("data:"):
        cleaned = cleaned.split(",", 1)[1]
    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Invalid base64 image payload.",
        ) from exc
    if not decoded:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Empty base64 image payload.",
        )
    return decoded


def _parse_iso_timestamp(ts: str) -> str:
    """Validate ISO-8601 timestamp string and return it unchanged."""
    normalized = ts.strip()
    try:
        datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid ISO-8601 timestamp '{ts}'.",
        ) from exc
    return normalized


@router.get("/health", response_model=HealthResponse)
def v1_health() -> HealthResponse:
    """Official /api/v1 health check endpoint."""
    return HealthResponse(status="ok")


@router.post("/session/start", response_model=V1SessionStartResponse)
def v1_start_session(
    body: V1SessionStartRequest,
    db: OrmSession = Depends(get_db),
) -> V1SessionStartResponse:
    """Start a PS5 viva session (no access code required when contract_mode=true)."""
    risk_cfg = load_report_config()
    id_cfg = load_identity_config()
    clean_sid = body.student_id.strip()
    clean_qset = (body.question_set_id or "").strip()

    if not risk_cfg.contract_mode:
        student = resolve_student_for_session_start(db, clean_sid, log_failures=True)
        assigned_raw = (student.question_set_id or "").strip()
        if assigned_raw:
            matched_qs = resolve_question_set(db, assigned_raw)
            if matched_qs is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail={"code": "question_set_not_found", "message": f"Question set '{assigned_raw}' not found."},
                )
            effective_qset = matched_qs.id
            is_auto = False
        elif clean_qset:
            matched_qs = resolve_question_set(db, clean_qset)
            if matched_qs is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail={"code": "question_set_not_found", "message": f"Question set '{clean_qset}' not found."},
                )
            effective_qset = matched_qs.id
            is_auto = False
        else:
            matched_qs, is_auto = resolve_effective_question_set(db, "")
            effective_qset = matched_qs.id if matched_qs is not None else "general-viva-default"
    else:
        student = db.get(Student, clean_sid)
        if clean_qset:
            matched_qs = resolve_question_set(db, clean_qset)
            if matched_qs is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail={"code": "question_set_not_found", "message": f"Question set '{clean_qset}' not found."},
                )
            effective_qset = matched_qs.id
            is_auto = False
        else:
            assigned_raw = student.question_set_id if student else ""
            matched_qs, is_auto = resolve_effective_question_set(db, assigned_raw)
            effective_qset = matched_qs.id if matched_qs is not None else "general-viva-default"

        if student is None:
            student = Student(
                id=clean_sid,
                name=clean_sid,
                question_set_id=effective_qset if clean_qset else "",
                created_at=datetime.now(timezone.utc),
            )
            db.add(student)
            db.flush()

    identity_verified = False
    enroll_bytes = _decode_base64_image(body.enrollment_photo) if body.enrollment_photo else None
    frame_bytes = _decode_base64_image(body.frame) if body.frame else None

    if frame_bytes is not None and enroll_bytes is not None:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(enroll_bytes)
            tmp_path = Path(tmp.name)
        try:
            res = verify_identity(frame_bytes, tmp_path, config=id_cfg)
            identity_verified = bool(res.get("verified"))
        finally:
            tmp_path.unlink(missing_ok=True)
    elif frame_bytes is not None and student.enrollment_photo_path and Path(student.enrollment_photo_path).is_file():
        res = verify_identity(frame_bytes, student.enrollment_photo_path, config=id_cfg)
        identity_verified = bool(res.get("verified"))
    elif enroll_bytes is not None:
        identity_verified = bool(validate_reference_face(enroll_bytes, config=id_cfg).get("valid"))
    elif student.enrollment_photo_path and Path(student.enrollment_photo_path).is_file():
        identity_verified = True

    if not risk_cfg.contract_mode:
        if not identity_verified:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Identity verification failed under strict contract_mode=false.",
            )
        student.attempt_used = True

    session_id = str(uuid.uuid4())
    session = SessionModel(
        id=session_id,
        student_id=clean_sid,
        question_set_id=effective_qset,
        question_set_auto=is_auto,
        attempt_number=int(getattr(student, "current_attempt_number", 1) or 1),
        status="active",
        started_at=datetime.now(timezone.utc),
        identity_verified=identity_verified,
    )
    db.add(session)
    db.commit()
    return V1SessionStartResponse(session_id=session_id, identity_verified=identity_verified)


@router.post("/session/{session_id}/event", response_model=V1SessionEventResponse)
def v1_session_event(
    session_id: str,
    body: V1SessionEventRequest,
    db: OrmSession = Depends(get_db),
) -> V1SessionEventResponse:
    """Ingest PS5 contract malpractice_flag, answer, or transcript events."""
    session = db.get(SessionModel, session_id)
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{session_id}' not found.")

    ts = _parse_iso_timestamp(body.timestamp)
    payload = body.payload or {}

    if body.type == "malpractice_flag":
        kind = str(payload.get("kind") or payload.get("type") or "malpractice_flag")
        raw_conf = payload.get("confidence")
        conf = float(raw_conf) if raw_conf is not None else None
        frame_path: str | None = None
        clip_path: str | None = None
        mon_cfg = load_monitor_config()
        raw_img = payload.get("image") or payload.get("frame")
        if isinstance(raw_img, str) and raw_img.strip():
            img_bytes = _decode_base64_image(raw_img)
            inc_dir = Path(mon_cfg.incidents_dir)
            inc_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{session_id}_{uuid.uuid4().hex[:8]}.jpg"
            target = inc_dir / fname
            target.write_bytes(img_bytes)
            frame_path = f"{inc_dir.as_posix()}/{fname}"
            frame_bgr = decode_image(img_bytes)
            if frame_bgr is not None:
                clip_path = record_event_snapshot_clip(session_id, frame_bgr, mon_cfg.incidents_dir) or None
        else:
            clip_path = record_event_snapshot_clip(session_id, None, mon_cfg.incidents_dir) or None

        inc = Incident(
            session_id=session_id,
            student_id=session.student_id,
            attempt_number=int(getattr(session, "attempt_number", 1) or 1),
            type=kind,
            timestamp=ts,
            frame_path=frame_path,
            clip_path=clip_path,
            confidence=conf,
            data_json=json.dumps(payload),
        )
        db.add(inc)
        session.violation_count = int(session.violation_count or 0) + 1
        finalize_session_record(db, session)
        db.commit()
        return V1SessionEventResponse(
            status="logged",
            type="malpractice_flag",
            details={"kind": kind, "frame_path": frame_path},
        )

    if body.type == "answer":
        text = str(payload.get("text") or payload.get("transcript") or "")
        duration_seconds = max(0.5, float(payload.get("duration_seconds") or 10.0))
        req_qid = str(payload.get("question_id") or "").strip()

        if req_qid:
            question = get_question_by_id(req_qid, db=db, question_set_id=session.question_set_id)
        else:
            prior_qids = [
                row.question_id
                for row in db.query(Answer)
                .filter(Answer.session_id == session_id, Answer.subject_score.isnot(None))
                .order_by(Answer.id.asc())
                .all()
            ]
            set_questions = load_questions_for_set(session.question_set_id, db=db)
            ordered = [q["q_id"] for q in set_questions]
            restore_session_flow(session_id, session.question_set_id, ordered, prior_qids, db=db)
            next_qid, _ = get_expected_question_id(session_id, session.question_set_id, db=db)
            target_qid = next_qid or (ordered[0] if ordered else "")
            question = get_question_by_id(target_qid, db=db, question_set_id=session.question_set_id) if target_qid else None

        if question is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Question not found for answer.")

        subj = score_answer(text, question)
        comm = communication_score(text, duration_seconds, speech_timing=payload.get("speech_timing"))
        db.add(
            Answer(
                session_id=session_id,
                question_id=question["q_id"],
                transcript=text,
                subject_score=subj["subject_score"],
                max_marks=subj["max_marks"],
                comm_score=comm["score_out_of_10"],
                concepts_json=json.dumps(subj["concepts"]),
                comm_details_json=json.dumps(comm.get("confidence_details") or {"confidence": comm.get("confidence", 0.0)}),
                refinement_status="finalized",
                llm_refined=False,
            )
        )
        finalize_session_record(db, session)
        db.commit()
        return V1SessionEventResponse(
            status="scored",
            type="answer",
            details={
                "question_id": question["q_id"],
                "subject_score": subj["subject_score"],
                "max_marks": subj["max_marks"],
                "communication_score": comm["score_out_of_10"],
                "confidence_heuristic": comm.get("confidence", 0.0),
            },
        )

    # type == "transcript": store transcript text without altering subject/communication averages
    text = str(payload.get("text") or payload.get("transcript") or "")
    qid = str(payload.get("question_id") or "__transcript__")
    db.add(
        Answer(
            session_id=session_id,
            question_id=qid,
            transcript=text,
            subject_score=None,
            max_marks=None,
            comm_score=None,
            refinement_status="transcript_only",
            llm_refined=False,
        )
    )
    db.commit()
    return V1SessionEventResponse(
        status="stored",
        type="transcript",
        details={"question_id": qid, "length": len(text)},
    )


@router.get("/session/{session_id}/report", response_model=V1SessionReportResponse)
def v1_session_report(
    session_id: str,
    db: OrmSession = Depends(get_db),
) -> V1SessionReportResponse:
    """Return PS5 exact report payload with consolidated details under 'details'."""
    if db.get(SessionModel, session_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{session_id}' not found.")

    full_report = build_session_report(db, session_id)
    flags = [
        V1ReportFlag(type=str(inc["type"]), timestamp=str(inc["timestamp"]))
        for inc in full_report.get("incidents", [])
    ]
    return V1SessionReportResponse(
        subject_score=float(full_report.get("subject_score_total", 0.0)),
        communication_score=float(full_report.get("communication_score_avg", 0.0)),
        flags=flags,
        details=full_report,
    )


@router.post("/route", response_model=V1RouteResponse)
def v1_route(body: V1RouteRequest) -> V1RouteResponse:
    """Official PS1 contract routing endpoint wrapping AdaptiveRouter + simulated cloud/network conditions."""
    result = route_contract_request(
        request_id=body.request_id,
        query=body.query,
        complexity_hint=body.complexity_hint,
    )
    return V1RouteResponse(**result)


@router.get("/resource-status", response_model=V1ResourceStatusResponse)
def v1_resource_status() -> V1ResourceStatusResponse:
    """Official PS1 resource status endpoint with simulated bandwidth/quota clearly labelled."""
    return V1ResourceStatusResponse(**get_contract_resource_status())
