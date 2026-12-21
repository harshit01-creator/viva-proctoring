"""Pydantic request and response schemas for the Offline Viva Proctoring API."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    """Health-check response payload."""

    status: str


class SessionStartRequest(BaseModel):
    """Request payload to start a new viva session by Student ID."""

    student_id: str = Field(..., min_length=1, description="Assigned Student ID.")
    # Optional spoofable fields kept only to detect and log tamper_attempt events server-side.
    name: str | None = Field(default=None)
    question_set_id: str | None = Field(default=None)

    @field_validator("student_id")
    @classmethod
    def _non_empty_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("student_id cannot be empty or whitespace.")
        return cleaned


class SessionStartResponse(BaseModel):
    """Response payload returned after starting a viva session."""

    session_id: str
    session_token: str = ""
    student_id: str = ""
    student_name: str = ""
    question_set_id: str = ""
    question_set_label: str = ""
    question_set_version: int = 1
    question_set_is_auto: bool = False
    question_set_display: str = ""
    attempt_number: int = 1
    max_attempts: int = 2
    identity_verified: bool
    first_question: str
    first_question_id: str = ""
    distance: float | None = None
    threshold: float | None = None
    status: str = "active"


class StudentLookupRequest(BaseModel):
    """Optional payload for student assignment lookup (server resolves identity from student cookie)."""

    student_id: str = Field(default="")


AccessCodeLookupRequest = StudentLookupRequest


class StudentLookupResponse(BaseModel):
    """Read-only assignment metadata returned to student after verifying Student ID."""

    student_id: str
    name: str
    question_set_id: str
    question_set_label: str = ""
    question_set_version: int = 1
    question_set_is_auto: bool = False
    question_set_display: str = ""
    question_count: int
    attempt_number: int = 1
    max_attempts: int = 2
    window_start: str | None = None
    window_end: str | None = None


AccessCodeLookupResponse = StudentLookupResponse


class SessionStudentStatusResponse(BaseModel):
    """Student-safe scoring refinement status without incidents, photos, or other students."""

    session_id: str
    status: str
    refinement_status: str = "finalized"
    llm_refined: bool = False
    llm_refined_answers: list[str] = Field(default_factory=list)
    subject_score_total: float = 0.0
    per_question: list[dict[str, Any]] = Field(default_factory=list)


class StudentAssignmentOut(BaseModel):
    """Instructor-facing student assignment row."""

    student_id: str
    name: str
    question_set_id: str
    assigned_question_set_id: str = ""
    question_set_label: str = ""
    question_set_version: int = 1
    question_set_is_auto: bool = False
    question_set_display: str = ""
    enrollment_photo_path: str | None = None
    has_enrollment_photo: bool = False
    attempt_used: bool = False
    attempt_status: str = "ready"
    max_attempts: int = 2
    current_attempt_number: int = 1
    failed_face_attempts: int = 0
    face_locked: bool = False
    results_released: bool = False
    reaccess_grants: list[dict[str, Any]] = Field(default_factory=list)
    window_start: str | None = None
    window_end: str | None = None
    locked: bool = False
    lock_reason: str | None = None
    session_status: str | None = None
    latest_session_id: str | None = None


class QuestionSetOut(BaseModel):
    """Question set metadata."""

    id: str
    label: str
    version: int = 1
    count: int
    total_marks: float = 0.0
    students_assigned: int = 0
    locked: bool = False
    is_default: bool = False
    shuffle: bool = False


class SessionEventRequest(BaseModel):
    """Request payload for logging a proctoring or session event."""

    type: str = Field(..., min_length=1, description="Event or incident type.")
    timestamp: str = Field(..., min_length=1, description="ISO-8601 event timestamp.")
    data: dict[str, Any] = Field(default_factory=dict, description="Optional event metadata.")


class SessionEventResponse(BaseModel):
    """Response payload confirming an event was logged or debounced."""

    status: str
    frame_path: str | None = None
    violation_count: int = 0
    max_violations: int = 5
    warn_at: int = 3
    warning_level: str = "none"
    terminated: bool = False
    termination_reason: str | None = None


class SessionEndResponse(BaseModel):
    """Response payload confirming a session has ended."""

    status: str


class RiskConfigOut(BaseModel):
    """Public violation limit settings returned to student/instructor UIs."""

    max_violations: int
    warn_at: int
    frame_interval_ms: int = 300
    strict_mode: bool = True


class BrowserIntegritySummaryOut(BaseModel):
    """Aggregated browser-integrity violation counts and time away from the exam window."""

    total_count: int = 0
    total_seconds_away: float = 0.0
    counts_by_type: dict[str, int] = Field(default_factory=dict)


class IncidentOut(BaseModel):
    """Serialized proctoring incident returned in session reports."""

    model_config = ConfigDict(from_attributes=True)

    type: str
    category: str | None = None
    timestamp: str
    confidence: float | None = None
    frame_path: str | None = None
    clip_path: str | None = None
    latency_ms: float | None = None
    seconds_away: float | None = None
    data: dict[str, Any] | None = None


class MonitorFlagOut(BaseModel):
    """Single malpractice flag emitted by the live monitor."""

    type: str
    timestamp: str
    confidence: float
    frame_path: str
    clip_path: str | None = None
    latency_ms: float


class YoloDebugDetectionOut(BaseModel):
    """Single YOLO bounding box detection (above or below threshold) for debug overlay."""

    label: str
    confidence: float
    bbox: list[int]
    threshold: float
    above_threshold: bool


class FrameDebugOut(BaseModel):
    """Per-frame live calibration telemetry returned by POST /session/{id}/frame."""

    frame_width: int
    frame_height: int
    frame_bytes: int
    jpeg_quality: float | None = None
    face_count: int
    face_boxes: list[list[int]]
    yaw_degrees: float | None = None
    pitch_degrees: float | None = None
    baseline_yaw_degrees: float | None = None
    gaze_calibrating: bool = False
    seconds_since_last_face: float
    yolo_detections: list[YoloDebugDetectionOut]
    thresholds: dict[str, Any]


class FrameProcessResponse(BaseModel):
    """Response payload returned by POST /session/{id}/frame."""

    session_id: str
    flags: list[MonitorFlagOut]
    latency_ms: float
    violation_count: int = 0
    max_violations: int = 5
    warn_at: int = 3
    warning_level: str = "none"
    terminated: bool = False
    termination_reason: str | None = None
    debug: FrameDebugOut | None = None


class StudentReportOut(BaseModel):
    """Student summary embedded in consolidated session reports."""

    id: str
    name: str
    enrollment_photo_path: str | None = None


class CopiedIndicatorOut(BaseModel):
    """Instructor-only heuristic indicator for possible copied or AI-read answers."""

    level: str
    evidence: list[str] = Field(default_factory=list)
    disclaimer: str
    signals: dict[str, Any] = Field(default_factory=dict)


class QuestionReportOut(BaseModel):
    """Per-question evaluation entry in consolidated session reports."""

    question_id: str = ""
    question: str
    transcript: str
    marks: float
    concepts_covered: list[str]
    concepts_missed: list[str]
    comm_score: float
    refinement_status: str = "finalized"
    llm_refined: bool = False
    audio_path: str | None = None
    comm_confidence_heuristic: float | None = None
    comm_confidence_note: str | None = None
    copied_indicator: CopiedIndicatorOut | None = None


class SessionReportResponse(BaseModel):
    """Consolidated report payload for a viva session."""

    student: StudentReportOut
    attempt_number: int = 1
    question_set_id: str = ""
    question_set_label: str = ""
    question_set_version: int = 1
    question_set_is_auto: bool = False
    question_set_display: str = ""
    identity_verified: bool
    subject_score_total: float
    communication_score_avg: float
    confidence_heuristic_avg: float = 0.0
    confidence_heuristic_note: str = "Heuristic sub-score only; not validated."
    per_question: list[QuestionReportOut]
    incidents: list[IncidentOut]
    violations: list[IncidentOut] = Field(default_factory=list)
    security_events: list[IncidentOut] = Field(default_factory=list)
    reaccess_grants: list[dict[str, Any]] = Field(default_factory=list)
    violation_count: int = 0
    max_violations: int = 5
    warn_at: int = 3
    termination_reason: str | None = None
    grouped_flags: list[str] = Field(default_factory=list)
    browser_integrity: BrowserIntegritySummaryOut = Field(default_factory=BrowserIntegritySummaryOut)
    overall_risk: str
    duration: float
    status: str
    refinement_status: str = "finalized"
    llm_refined: bool = False
    llm_refined_answers: list[str] = Field(default_factory=list)


class SessionSummaryOut(BaseModel):
    """Compact summary entry returned by GET /sessions."""

    session_id: str
    student_id: str
    student_name: str
    question_set_id: str
    question_set_label: str = ""
    question_set_version: int = 1
    question_set_is_auto: bool = False
    question_set_display: str = ""
    attempt_number: int = 1
    status: str
    identity_verified: bool
    started_at: str
    ended_at: str | None = None
    duration_seconds: float | None = None
    subject_score_total: float
    communication_score_avg: float
    incident_count: int
    violation_count: int = 0
    max_violations: int = 5
    termination_reason: str | None = None
    grouped_flags: list[str] = Field(default_factory=list)
    browser_integrity: BrowserIntegritySummaryOut = Field(default_factory=BrowserIntegritySummaryOut)
    overall_risk: str
    refinement_status: str = "finalized"
    llm_refined_count: int = 0
    copied_indicator_flags: int = 0


class SessionPageResponse(BaseModel):
    """Paginated session query payload for large cohorts."""

    items: list[SessionSummaryOut]
    total: int
    page: int
    page_size: int
    total_pages: int


class StudentDetailResponse(BaseModel):
    """Per-student roster, lock state, re-access grants, security events, and attempt history."""

    student_id: str
    name: str
    enrollment_photo_path: str | None = None
    question_set_id: str = ""
    assigned_question_set_id: str = ""
    question_set_label: str = ""
    question_set_version: int = 1
    question_set_is_auto: bool = False
    question_set_display: str = ""
    max_attempts: int = 2
    current_attempt_number: int = 1
    failed_face_attempts: int = 0
    face_locked: bool = False
    results_released: bool = False
    reaccess_grants: list[dict[str, Any]] = Field(default_factory=list)
    security_events: list[IncidentOut] = Field(default_factory=list)
    sessions: list[SessionSummaryOut]


class ConceptScoreOut(BaseModel):
    """Per-concept grading explanation returned by the answer scorer."""

    id: str
    covered: bool
    via: str
    similarity: float
    evidence: str | None = None


class CommunicationScoreOut(BaseModel):
    """Speech delivery and grammar evaluation payload."""

    score_out_of_10: float
    fluency: float
    grammar_errors: int
    words_per_minute: float
    filler_count: int
    fillers_found: list[str]
    confidence: float = 0.0
    confidence_note: str = "Heuristic sub-score only; not validated."
    confidence_details: dict[str, Any] = Field(default_factory=dict)


class AnswerSubmitRequest(BaseModel):
    """Request payload for submitting a transcribed student answer."""

    question_id: str = Field(..., min_length=1, description="Question ID from question bank.")
    transcript: str = Field(..., description="Transcribed student answer text.")
    duration_seconds: float = Field(..., gt=0.0, description="Answer speaking duration in seconds.")


class AnswerSubmitResponse(BaseModel):
    """Response payload containing subject score, communication score, and next flow step."""

    answer_id: int | None = None
    question_id: str
    transcript: str = ""
    subject_score: float
    max_marks: float
    concepts: list[ConceptScoreOut]
    communication: CommunicationScoreOut
    refinement_status: str = "finalized"
    llm_refined: bool = False
    next_question: str | None = None
    next_question_id: str | None = None
    is_followup: bool = False
    finished: bool = False


class RouterMetricsOut(BaseModel):
    """Live system resource and queue metrics collected by the router."""

    ram_percent: float
    cpu_percent: float
    active_sessions: int
    queue_length: int
    cache_size: int


class RoutingDecisionOut(BaseModel):
    """Recorded routing decision entry."""

    task_type: str
    routed_to: str
    reasoning: str
    latency_ms: float
    timestamp: str
    ram_percent: float
    cpu_percent: float
    active_sessions: int
    queue_length: int


class RouterStatusResponse(BaseModel):
    """Response payload for GET /router/status."""

    metrics: RouterMetricsOut
    recent_decisions: list[RoutingDecisionOut]
