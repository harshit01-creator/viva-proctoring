"""Tests for the offline Instructor Dashboard, /sessions, and /dashboard/session-demo."""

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
def dashboard_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Isolated TestClient backed by a temporary SQLite DB."""
    db_file = tmp_path / "test_dashboard.db"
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
    with TestClient(test_app) as client:
        login_instructor(client)
        yield client


def test_get_sessions_list_with_risk_and_status(dashboard_client: TestClient) -> None:
    """GET /sessions lists sessions with status, risk badge, scores, and incident counts."""
    started = start_assigned_session(dashboard_client, "stu-dash-1", "dbms-quick")
    s1 = started["session_id"]

    dashboard_client.post(
        f"/session/{s1}/event",
        headers={"X-Session-Token": started["session_token"]},
        json={"type": "gaze_away", "timestamp": "2026-12-19T13:00:00Z", "data": {"confidence": 0.9}},
    )

    resp = dashboard_client.get("/sessions")
    assert resp.status_code == 200
    sessions = resp.json()
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == s1
    assert sessions[0]["student_id"] == "stu-dash-1"
    assert sessions[0]["status"] == "active"
    assert sessions[0]["incident_count"] == 1
    assert sessions[0]["grouped_flags"] == ["gaze_away"]
    assert sessions[0]["overall_risk"] == "medium"


def test_dashboard_and_session_demo_pages_offline(dashboard_client: TestClient) -> None:
    """/dashboard and /dashboard/session-demo serve offline HTML without external CDNs."""
    dash_resp = dashboard_client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert "text/html" in dash_resp.headers["content-type"]
    dash_html = dash_resp.text
    assert "https://cdn" not in dash_html.lower()
    assert "http://cdn" not in dash_html.lower()
    assert "<video" not in dash_html.lower()
    assert "getUserMedia" not in dash_html
    assert "/sessions" in dash_html
    assert "/router/status" in dash_html
    assert "/incidents/" in dash_html
    assert "3000" in dash_html
    assert "2000" in dash_html
    assert "refining..." in dash_html

    assign_student(dashboard_client, "stu-page-1", "dbms-quick")
    demo_resp = student_get(dashboard_client, "stu-page-1", "/exam")
    assert demo_resp.status_code == 200
    assert "text/html" in demo_resp.headers["content-type"]
    demo_html = demo_resp.text
    assert "https://cdn" not in demo_html.lower()
    assert demo_html.count("getUserMedia") == 1
    assert 'id="self-preview-box" class="video-wrap"' in demo_html
    assert "320px" in demo_html
    assert "scaleX(-1)" in demo_html
    assert "/frame" in demo_html
    assert "/answer" in demo_html
    assert "/risk/config" in demo_html
    assert "2000" in demo_html
    assert "refining..." in demo_html
    assert "debug-toggle" not in demo_html
    assert "debug-overlay" not in demo_html
    assert "cfg-conf-phone" not in demo_html

    tools_resp = dashboard_client.get("/dashboard/tools")
    assert tools_resp.status_code == 200
    tools_html = tools_resp.text
    assert "https://cdn" not in tools_html.lower()
    assert "debug-toggle" in tools_html
    assert "debug-overlay" in tools_html
    assert "/monitor/config" in tools_html
    assert "/stt/config" in tools_html
    assert "cfg-conf-phone" in tools_html
    assert "/dashboard/tools" in dash_html
