"""SQLAlchemy ORM models for students, attempts, sessions, incidents, and answers."""

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class Student(Base):
    """Registered student assignment with hashed access code, attempt tracking, and face lock state."""

    __tablename__ = "students"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    enrollment_photo_path: Mapped[str | None] = mapped_column(String(256), nullable=True)
    question_set_id: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    attempt_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=2)
    current_attempt_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    failed_face_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    face_locked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    results_released: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    window_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    sessions: Mapped[list["Session"]] = relationship(back_populates="student")
    attempt_grants: Mapped[list["AttemptGrant"]] = relationship(back_populates="student")


class AttemptGrant(Base):
    """Instructor-authorized re-access attempt log with mandatory reason."""

    __tablename__ = "attempt_grants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("students.id"),
        nullable=False,
        index=True,
    )
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False)
    reason: Mapped[str] = mapped_column(String(256), nullable=False)
    granted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    student: Mapped[Student] = relationship(back_populates="attempt_grants")


class Session(Base):
    """Viva examination session attempt record."""

    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    student_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("students.id"),
        nullable=False,
        index=True,
    )
    question_set_id: Mapped[str] = mapped_column(String(64), nullable=False)
    question_set_auto: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    session_token: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    question_order_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    identity_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    violation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    termination_reason: Mapped[str | None] = mapped_column(String(256), nullable=True)
    report_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    student: Mapped[Student] = relationship(back_populates="sessions")
    incidents: Mapped[list["Incident"]] = relationship(back_populates="session")
    answers: Mapped[list["Answer"]] = relationship(back_populates="session")


class Incident(Base):
    """Proctoring violation, identity mismatch, reuse, or tamper event."""

    __tablename__ = "incidents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("sessions.id"),
        nullable=True,
        index=True,
    )
    student_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    attempt_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    type: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[str] = mapped_column(String(64), nullable=False)
    frame_path: Mapped[str | None] = mapped_column(String(256), nullable=True)
    clip_path: Mapped[str | None] = mapped_column(String(256), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    seconds_away: Mapped[float | None] = mapped_column(Float, nullable=True)
    data_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    session: Mapped[Session | None] = relationship(back_populates="incidents")


class Answer(Base):
    """Transcribed and scored viva answer for a specific question."""

    __tablename__ = "answers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("sessions.id"),
        nullable=False,
        index=True,
    )
    question_id: Mapped[str] = mapped_column(String(64), nullable=False)
    transcript: Mapped[str | None] = mapped_column(Text, nullable=True)
    subject_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_marks: Mapped[float | None] = mapped_column(Float, nullable=True)
    comm_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    concepts_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    copied_indicator_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    comm_details_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    refinement_status: Mapped[str] = mapped_column(String(32), nullable=False, default="finalized")
    llm_refined: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    audio_path: Mapped[str | None] = mapped_column(String(256), nullable=True)

    session: Mapped[Session] = relationship(back_populates="answers")


class QuestionSet(Base):
    """Instructor-uploaded viva question set."""

    __tablename__ = "question_sets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    shuffle: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    questions: Mapped[list["Question"]] = relationship(
        back_populates="question_set",
        cascade="all, delete-orphan",
    )


class Question(Base):
    """Question definition and concept rubric belonging to a QuestionSet."""

    __tablename__ = "questions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    q_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    question_set_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("question_sets.id"),
        nullable=False,
        index=True,
    )
    order_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    max_marks: Mapped[float] = mapped_column(Float, nullable=False, default=5.0)
    model_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    concepts_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    question_set: Mapped[QuestionSet] = relationship(back_populates="questions")


class DeletionAuditLog(Base):
    """Privacy-safe instructor deletion audit record (no names, photos, transcripts, or PII)."""

    __tablename__ = "deletion_audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    instructor: Mapped[str] = mapped_column(String(64), nullable=False, default="instructor")
    student_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    sessions_deleted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    incidents_deleted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    files_deleted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    termination_reason: Mapped[str | None] = mapped_column(String(256), nullable=True)
