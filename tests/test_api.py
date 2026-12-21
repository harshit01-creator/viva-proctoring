"""Pytest integration tests for the FastAPI skeleton endpoints."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.main import create_app
from tests.conftest import assign_student, login_instructor, seed_fixture_question_bank, start_assigned_session, student_get


@pytest.fixture()
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Provide a TestClient backed by an isolated temporary SQLite database."""
    db_file = tmp_path / "test_viva.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    with TestingSessionLocal() as db:
        seed_fixture_question_bank(db)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db

    with TestClient(test_app) as test_client:
        login_instructor(test_client)
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    """GET /health returns status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_start_session_stub(client: TestClient) -> None:
    """POST /session/start creates a session by Student ID and returns verification and question."""
    body = start_assigned_session(client, "stu-001", "dbms-quick")
    assert isinstance(body["session_id"], str) and len(body["session_id"]) > 0
    assert body["identity_verified"] is True
    assert isinstance(body["first_question"], str) and len(body["first_question"]) > 0


def test_log_session_event_stub(client: TestClient) -> None:
    """POST /session/{id}/event stores an incident and returns logged status."""
    started = start_assigned_session(client, "stu-002", "dbms-set-1")
    session_id = started["session_id"]
    hdr = {"X-Session-Token": started["session_token"]}

    event_resp = client.post(
        f"/session/{session_id}/event",
        headers=hdr,
        json={
            "type": "phone_detected",
            "timestamp": "2026-12-18T19:00:00Z",
            "data": {"confidence": 0.91, "frame_path": "data/uploads/frame_1.jpg"},
        },
    )
    assert event_resp.status_code == 200
    ev_body = event_resp.json()
    assert ev_body["status"] == "logged"
    assert ev_body["violation_count"] == 1


def test_get_session_report_stub(client: TestClient) -> None:
    """GET /session/{id}/report returns consolidated report fields and logged incidents."""
    started = start_assigned_session(client, "stu-003", "cn-set-1")
    session_id = started["session_id"]
    hdr = {"X-Session-Token": started["session_token"]}

    report_resp = client.get(f"/session/{session_id}/report")
    assert report_resp.status_code == 200
    initial = report_resp.json()
    assert initial["student"]["id"] == "stu-003"
    assert initial["identity_verified"] is True
    assert initial["subject_score_total"] == 0.0
    assert initial["communication_score_avg"] == 0.0
    assert initial["per_question"] == []
    assert initial["incidents"] == []
    assert initial["overall_risk"] == "low"
    assert initial["duration"] >= 0.0
    assert initial["status"] == "active"

    client.post(
        f"/session/{session_id}/event",
        headers=hdr,
        json={
            "type": "gaze_away",
            "timestamp": "2026-12-18T19:01:00Z",
            "data": {"confidence": 0.85},
        },
    )
    updated_report = client.get(f"/session/{session_id}/report")
    assert updated_report.status_code == 200
    body = updated_report.json()
    assert len(body["incidents"]) == 1
    assert body["incidents"][0]["type"] == "gaze_away"
    assert body["incidents"][0]["confidence"] == 0.85
    assert body["overall_risk"] == "medium"


def test_offline_docs_and_static_assets(client: TestClient) -> None:
    """Swagger UI, dashboard, front page, and exam pages load locally with zero external CDN URLs."""
    assign_student(client, "stu-offline-1", "dbms-quick")
    for path in ("/", "/docs", "/dashboard"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert "cdn.jsdelivr.net" not in resp.text
        assert "fonts.googleapis.com" not in resp.text
        assert "fastapi.tiangolo.com" not in resp.text

    exam_resp = student_get(client, "stu-offline-1", "/exam")
    assert exam_resp.status_code == 200
    assert "cdn.jsdelivr.net" not in exam_resp.text
    assert "fonts.googleapis.com" not in exam_resp.text
    assert "fastapi.tiangolo.com" not in exam_resp.text

    redir_demo = student_get(client, "stu-offline-1", "/dashboard/session-demo", follow_redirects=False)
    assert redir_demo.status_code in (302, 307)
    assert redir_demo.headers["location"] == "/exam"

    css_resp = client.get("/static/swagger/swagger-ui.css")
    js_resp = client.get("/static/swagger/swagger-ui-bundle.js")
    assert css_resp.status_code == 200
    assert js_resp.status_code == 200
    assert len(js_resp.content) > 100000

    redoc_resp = client.get("/redoc", follow_redirects=False)
    assert redoc_resp.status_code in (302, 307)
    assert redoc_resp.headers["location"] == "/docs"
