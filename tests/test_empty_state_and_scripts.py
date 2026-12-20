"""Tests for Part 2: zero seeded/fake runtime data, empty state UI, dev-only demo loader, and reset script."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.default_questions import DEFAULT_VIVA_SET_ID, ensure_default_question_set
from app.flow import get_available_question_sets, reset_flow_state
from app.main import create_app
from app.models import (
    Answer,
    AttemptGrant,
    DeletionAuditLog,
    Incident,
    Question,
    QuestionSet,
    Session as VivaSession,
    Student,
)
from app.scorer import load_question_bank
from scripts.load_demo_data import load_demo_data_into_db
from scripts.reset_data import reset_all_data
from tests.conftest import login_instructor


def test_fresh_unseeded_app_has_zero_rows_and_empty_state_ui(tmp_path: Path) -> None:
    """A brand-new DB starts with 0 rows in every table and shows the empty-state message."""
    reset_flow_state()
    db_file = tmp_path / "fresh_empty.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    with TestingSessionLocal() as db:
        ensure_default_question_set(db)
        for model in (Student, VivaSession, Incident, Answer, AttemptGrant, DeletionAuditLog):
            assert db.query(model).count() == 0
        sets = db.query(QuestionSet).all()
        assert [s.id for s in sets] == [DEFAULT_VIVA_SET_ID]
        assert db.query(Question).filter(Question.question_set_id == DEFAULT_VIVA_SET_ID).count() == 8
        assert len(load_question_bank(db=db)) == 8
        avail = get_available_question_sets(db=db)
        assert len(avail) == 1
        assert avail[0]["id"] == DEFAULT_VIVA_SET_ID
        assert avail[0]["is_default"] is True

    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    with TestClient(test_app) as client:
        login_instructor(client)
        r_students = client.get("/api/students")
        assert r_students.status_code == 200
        assert r_students.json() == []

        r_qsets = client.get("/api/question-sets")
        assert r_qsets.status_code == 200
        qsets = r_qsets.json()
        assert len(qsets) == 1
        assert qsets[0]["id"] == DEFAULT_VIVA_SET_ID
        assert qsets[0]["count"] == 8

        r_page = client.get("/dashboard/students")
        assert r_page.status_code == 200
        assert "No students yet. Upload a student list PDF." in r_page.text
        assert "Load demo data" not in r_page.text

        r_dash = client.get("/dashboard")
        assert r_dash.status_code == 200
        assert "Load demo data" not in r_dash.text


def test_load_demo_data_requires_dev_mode_and_reset_data_wipes_all(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """scripts/load_demo_data.py requires VIVA_DEV_MODE=1; scripts/reset_data.py wipes all tables and media."""
    db_file = tmp_path / "demo_and_reset.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    enroll_dir = tmp_path / "enrollments"
    inc_dir = tmp_path / "incidents"
    inc_dir.mkdir(parents=True, exist_ok=True)
    (inc_dir / "sample.jpg").write_bytes(b"fake-jpg")

    monkeypatch.delenv("VIVA_DEV_MODE", raising=False)
    with TestingSessionLocal() as db:
        with pytest.raises(PermissionError, match="VIVA_DEV_MODE=1"):
            load_demo_data_into_db(db, enrollments_dir=enroll_dir)

    monkeypatch.setenv("VIVA_DEV_MODE", "1")
    with TestingSessionLocal() as db:
        loaded = load_demo_data_into_db(db, enrollments_dir=enroll_dir)
        assert loaded["students_added"] == 2
        assert loaded["sets_added"] >= 1
        assert loaded["questions_added"] >= 10
        assert db.query(Student).count() == 2
        assert db.query(Question).count() >= 10

        summary = reset_all_data(db, media_dirs=(enroll_dir, inc_dir))
        assert summary["students"] == 2
        assert summary["files_removed"] >= 2
        for model in (Student, VivaSession, Incident, Answer, AttemptGrant, DeletionAuditLog):
            assert db.query(model).count() == 0
        remaining_sets = [s.id for s in db.query(QuestionSet).all()]
        assert remaining_sets == [DEFAULT_VIVA_SET_ID]
        assert db.query(Question).count() == 8
        assert not (inc_dir / "sample.jpg").exists()
