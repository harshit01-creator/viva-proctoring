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
        if sess_cols and "access_code" not in sess_cols:
            conn.exec_driver_sql("ALTER TABLE sessions ADD COLUMN access_code VARCHAR(16)")
        if sess_cols and "session_token" not in sess_cols:
            conn.exec_driver_sql("ALTER TABLE sessions ADD COLUMN session_token VARCHAR(128)")
        if sess_cols and "question_order_json" not in sess_cols:
            conn.exec_driver_sql("ALTER TABLE sessions ADD COLUMN question_order_json TEXT")

        stu_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(students)").fetchall()]
        if stu_cols and "question_set_id" not in stu_cols:
            conn.exec_driver_sql(
                "ALTER TABLE students ADD COLUMN question_set_id VARCHAR(64) NOT NULL DEFAULT 'dbms-quick'"
            )
        if stu_cols and "access_code" not in stu_cols:
            conn.exec_driver_sql("ALTER TABLE students ADD COLUMN access_code VARCHAR(16)")
        if stu_cols:
            conn.exec_driver_sql(
                "CREATE UNIQUE INDEX IF NOT EXISTS ix_students_access_code ON students (access_code)"
            )
        if stu_cols and "access_code_used" not in stu_cols:
            conn.exec_driver_sql(
                "ALTER TABLE students ADD COLUMN access_code_used BOOLEAN NOT NULL DEFAULT 0"
            )
        if stu_cols and "window_start" not in stu_cols:
            conn.exec_driver_sql("ALTER TABLE students ADD COLUMN window_start DATETIME")
        if stu_cols and "window_end" not in stu_cols:
            conn.exec_driver_sql("ALTER TABLE students ADD COLUMN window_end DATETIME")
        if stu_cols and "created_at" not in stu_cols:
            conn.exec_driver_sql("ALTER TABLE students ADD COLUMN created_at DATETIME")
        inc_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(incidents)").fetchall()]
        if inc_cols and "latency_ms" not in inc_cols:
            conn.exec_driver_sql("ALTER TABLE incidents ADD COLUMN latency_ms FLOAT")
        if inc_cols and "seconds_away" not in inc_cols:
            conn.exec_driver_sql("ALTER TABLE incidents ADD COLUMN seconds_away FLOAT")
        if inc_cols and "data_json" not in inc_cols:
            conn.exec_driver_sql("ALTER TABLE incidents ADD COLUMN data_json TEXT")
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


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session and ensure it closes after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
