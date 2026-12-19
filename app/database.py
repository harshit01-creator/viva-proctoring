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
    connect_args={"check_same_thread": False},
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
        inc_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(incidents)").fetchall()]
        if inc_cols and "latency_ms" not in inc_cols:
            conn.exec_driver_sql("ALTER TABLE incidents ADD COLUMN latency_ms FLOAT")
        ans_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(answers)").fetchall()]
        if ans_cols and "concepts_json" not in ans_cols:
            conn.exec_driver_sql("ALTER TABLE answers ADD COLUMN concepts_json TEXT")


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session and ensure it closes after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
