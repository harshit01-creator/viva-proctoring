"""SQLite database configuration and session management via SQLAlchemy."""

import os
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DATABASE_PATH = Path(os.environ.get("VIVA_DB_PATH", "data/viva_proctoring.db"))
DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False, "timeout": 30},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def init_db() -> None:
    """Create database directory and initialize all tables if they do not exist."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Import models so metadata is populated before create_all.
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    # Ensure existing SQLite DBs created before new columns receive migrations cleanly.
    with engine.begin() as conn:
        conn.exec_driver_sql("PRAGMA journal_mode=WAL")
        sess_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(sessions)").fetchall()]
        if sess_cols and "report_json" not in sess_cols:
            conn.exec_driver_sql("ALTER TABLE sessions ADD COLUMN report_json TEXT")
        if sess_cols and "violation_count" not in sess_cols:
            conn.exec_driver_sql(
                "ALTER TABLE sessions ADD COLUMN violation_count INTEGER NOT NULL DEFAULT 0"
            )
        if sess_cols and "termination_reason" not in sess_cols:
            conn.exec_driver_sql(
                "ALTER TABLE sessions ADD COLUMN termination_reason VARCHAR(256)"
            )
        if sess_cols and "session_token" not in sess_cols:
            conn.exec_driver_sql("ALTER TABLE sessions ADD COLUMN session_token VARCHAR(128)")
        if sess_cols and "access_code" in sess_cols:
            try:
                conn.exec_driver_sql("ALTER TABLE sessions DROP COLUMN access_code")
            except Exception:
                pass
        if sess_cols and "question_order_json" not in sess_cols:
            conn.exec_driver_sql("ALTER TABLE sessions ADD COLUMN question_order_json TEXT")
        if sess_cols and "attempt_number" not in sess_cols:
            conn.exec_driver_sql(
                "ALTER TABLE sessions ADD COLUMN attempt_number INTEGER NOT NULL DEFAULT 1"
            )
        if sess_cols and "duration_seconds" not in sess_cols:
            conn.exec_driver_sql("ALTER TABLE sessions ADD COLUMN duration_seconds FLOAT")
        if sess_cols and "question_set_auto" not in sess_cols:
            conn.exec_driver_sql(
                "ALTER TABLE sessions ADD COLUMN question_set_auto BOOLEAN NOT NULL DEFAULT 0"
            )

        stu_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(students)").fetchall()]
        if stu_cols and "question_set_id" not in stu_cols:
            conn.exec_driver_sql(
                "ALTER TABLE students ADD COLUMN question_set_id VARCHAR(64) NOT NULL DEFAULT ''"
            )
        if stu_cols and "attempt_used" not in stu_cols:
            conn.exec_driver_sql(
                "ALTER TABLE students ADD COLUMN attempt_used BOOLEAN NOT NULL DEFAULT 0"
            )
            if "access_code_used" in stu_cols:
                conn.exec_driver_sql("UPDATE students SET attempt_used = access_code_used")
        for legacy_col in ("access_code", "access_code_hash", "access_code_used", "access_code_revoked"):
            if stu_cols and legacy_col in stu_cols:
                try:
                    if legacy_col == "access_code":
                        conn.exec_driver_sql("DROP INDEX IF EXISTS ix_students_access_code")
                    conn.exec_driver_sql(f"ALTER TABLE students DROP COLUMN {legacy_col}")
                except Exception:
                    pass
        if stu_cols and "max_attempts" not in stu_cols:
            conn.exec_driver_sql(
                "ALTER TABLE students ADD COLUMN max_attempts INTEGER NOT NULL DEFAULT 2"
            )
        if stu_cols and "current_attempt_number" not in stu_cols:
            conn.exec_driver_sql(
                "ALTER TABLE students ADD COLUMN current_attempt_number INTEGER NOT NULL DEFAULT 1"
            )
        if stu_cols and "failed_face_attempts" not in stu_cols:
            conn.exec_driver_sql(
                "ALTER TABLE students ADD COLUMN failed_face_attempts INTEGER NOT NULL DEFAULT 0"
            )
        if stu_cols and "face_locked" not in stu_cols:
            conn.exec_driver_sql(
                "ALTER TABLE students ADD COLUMN face_locked BOOLEAN NOT NULL DEFAULT 0"
            )
        if stu_cols and "results_released" not in stu_cols:
            conn.exec_driver_sql(
                "ALTER TABLE students ADD COLUMN results_released BOOLEAN NOT NULL DEFAULT 0"
            )
        if stu_cols and "window_start" not in stu_cols:
            conn.exec_driver_sql("ALTER TABLE students ADD COLUMN window_start DATETIME")
        if stu_cols and "window_end" not in stu_cols:
            conn.exec_driver_sql("ALTER TABLE students ADD COLUMN window_end DATETIME")
        if stu_cols and "created_at" not in stu_cols:
            conn.exec_driver_sql("ALTER TABLE students ADD COLUMN created_at DATETIME")

        inc_info = conn.exec_driver_sql("PRAGMA table_info(incidents)").fetchall()
        inc_cols = [row[1] for row in inc_info]
        if inc_cols and "latency_ms" not in inc_cols:
            conn.exec_driver_sql("ALTER TABLE incidents ADD COLUMN latency_ms FLOAT")
        if inc_cols and "seconds_away" not in inc_cols:
            conn.exec_driver_sql("ALTER TABLE incidents ADD COLUMN seconds_away FLOAT")
        if inc_cols and "data_json" not in inc_cols:
            conn.exec_driver_sql("ALTER TABLE incidents ADD COLUMN data_json TEXT")
        if inc_cols and "student_id" not in inc_cols:
            conn.exec_driver_sql("ALTER TABLE incidents ADD COLUMN student_id VARCHAR(64)")
        if inc_cols and "attempt_number" not in inc_cols:
            conn.exec_driver_sql("ALTER TABLE incidents ADD COLUMN attempt_number INTEGER")
        if inc_cols and "clip_path" not in inc_cols:
            conn.exec_driver_sql("ALTER TABLE incidents ADD COLUMN clip_path VARCHAR(256)")

        # Rebuild legacy incidents table if session_id was NOT NULL so pre-start mismatch events work cleanly.
        session_id_notnull = next((row[3] for row in inc_info if row[1] == "session_id"), 0)
        if session_id_notnull:
            conn.exec_driver_sql(
                """
                CREATE TABLE incidents_v2 (
                    id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
                    session_id VARCHAR(64) REFERENCES sessions(id),
                    student_id VARCHAR(64),
                    attempt_number INTEGER,
                    type VARCHAR(64) NOT NULL,
                    timestamp VARCHAR(64) NOT NULL,
                    frame_path VARCHAR(256),
                    confidence FLOAT,
                    latency_ms FLOAT,
                    seconds_away FLOAT,
                    data_json TEXT
                )
                """
            )
            conn.exec_driver_sql(
                """
                INSERT INTO incidents_v2
                    (id, session_id, student_id, attempt_number, type, timestamp, frame_path, confidence, latency_ms, seconds_away, data_json)
                SELECT
                    id, session_id, student_id, attempt_number, type, timestamp, frame_path, confidence, latency_ms, seconds_away, data_json
                FROM incidents
                """
            )
            conn.exec_driver_sql("DROP TABLE incidents")
            conn.exec_driver_sql("ALTER TABLE incidents_v2 RENAME TO incidents")
            conn.exec_driver_sql(
                "CREATE INDEX IF NOT EXISTS ix_incidents_session_id ON incidents (session_id)"
            )
            conn.exec_driver_sql(
                "CREATE INDEX IF NOT EXISTS ix_incidents_student_id ON incidents (student_id)"
            )
        ans_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(answers)").fetchall()]
        if ans_cols and "concepts_json" not in ans_cols:
            conn.exec_driver_sql("ALTER TABLE answers ADD COLUMN concepts_json TEXT")
        if ans_cols and "copied_indicator_json" not in ans_cols:
            conn.exec_driver_sql("ALTER TABLE answers ADD COLUMN copied_indicator_json TEXT")
        if ans_cols and "max_marks" not in ans_cols:
            conn.exec_driver_sql("ALTER TABLE answers ADD COLUMN max_marks FLOAT")
        if ans_cols and "refinement_status" not in ans_cols:
            conn.exec_driver_sql(
                "ALTER TABLE answers ADD COLUMN refinement_status VARCHAR(32) NOT NULL DEFAULT 'finalized'"
            )
        if ans_cols and "llm_refined" not in ans_cols:
            conn.exec_driver_sql(
                "ALTER TABLE answers ADD COLUMN llm_refined BOOLEAN NOT NULL DEFAULT 0"
            )
        if ans_cols and "audio_path" not in ans_cols:
            conn.exec_driver_sql("ALTER TABLE answers ADD COLUMN audio_path VARCHAR(256)")
        if ans_cols and "comm_details_json" not in ans_cols:
            conn.exec_driver_sql("ALTER TABLE answers ADD COLUMN comm_details_json TEXT")

        qs_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(question_sets)").fetchall()]
        if qs_cols and "version" not in qs_cols:
            conn.exec_driver_sql(
                "ALTER TABLE question_sets ADD COLUMN version INTEGER NOT NULL DEFAULT 1"
            )

    from app.default_questions import ensure_default_question_set

    with SessionLocal() as db:
        ensure_default_question_set(db)


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session and ensure it closes after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
