"""Tests for browser-integrity monitoring events, grouping, risk thresholds, and UI hooks."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.main import create_app
from app.report import (
    BROWSER_INTEGRITY_TYPES,
    compute_overall_risk,
    load_report_config,
)
from tests.conftest import assign_student, login_instructor, seed_fixture_question_bank, start_assigned_session, student_get


@pytest.fixture()
def integrity_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Isolated FastAPI TestClient backed by a temporary SQLite database."""
    db_file = tmp_path / "test_browser_integrity.db"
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


def test_browser_event_types_grouping_and_totals(integrity_client: TestClient) -> None:
    """All 5 browser-integrity event types persist, group under browser_integrity, and aggregate totals."""
    started = start_assigned_session(integrity_client, "stu-bi-1", "dbms-quick")
    session_id = started["session_id"]
    hdr = {"X-Session-Token": started["session_token"]}

    events = [
        ("tab_switch", {"seconds_away": 4.25}),
        ("window_blur", {"visible": True}),
        ("fullscreen_exit", {}),
        ("copy_paste_attempt", {"action": "paste"}),
        ("devtools_shortcut", {"key": "F12"}),
    ]
    for idx, (ev_type, data) in enumerate(events):
        resp = integrity_client.post(
            f"/session/{session_id}/event",
            headers=hdr,
            json={
                "type": ev_type,
                "timestamp": f"2026-12-19T18:00:0{idx}Z",
                "data": data,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "logged"
        assert body["violation_count"] == idx + 1

    report = integrity_client.get(f"/session/{session_id}/report").json()
    assert report["grouped_flags"] == ["browser_integrity"]
    assert len(report["incidents"]) == 5
    for inc in report["incidents"]:
        assert inc["type"] in BROWSER_INTEGRITY_TYPES
        assert inc["category"] == "browser_integrity"
    assert report["incidents"][0]["seconds_away"] == 4.25

    bi = report["browser_integrity"]
    assert bi["total_count"] == 5
    assert bi["total_seconds_away"] == 4.25
    assert bi["counts_by_type"] == {
        "tab_switch": 1,
        "window_blur": 1,
        "fullscreen_exit": 1,
        "copy_paste_attempt": 1,
        "devtools_shortcut": 1,
    }
    assert report["overall_risk"] == "high"

    sessions = integrity_client.get("/sessions").json()
    assert sessions[0]["grouped_flags"] == ["browser_integrity"]
    assert sessions[0]["browser_integrity"] == bi
    assert sessions[0]["overall_risk"] == "high"

    html_body = integrity_client.get(f"/session/{session_id}/report.html").text
    assert "browser_integrity (tab_switch)" in html_body
    assert "4.25s" in html_body
    assert "Browser Integrity:" in html_body


def test_browser_risk_thresholds_from_risk_config(integrity_client: TestClient) -> None:
    """Verify data/risk_config.json rules: 1-2 => medium, >=3 or >30s away => high."""
    cfg = load_report_config(Path("data/risk_config.json"))
    assert cfg.browser_medium_min_violations == 1
    assert cfg.browser_high_min_violations == 3
    assert cfg.browser_high_seconds_away == 30.0

    # Unit checks for risk function
    assert compute_overall_risk(0, cfg, browser_violation_count=0, browser_seconds_away=0.0) == "low"
    assert compute_overall_risk(1, cfg, browser_violation_count=1, browser_seconds_away=5.0) == "medium"
    assert compute_overall_risk(2, cfg, browser_violation_count=2, browser_seconds_away=15.0) == "medium"
    assert compute_overall_risk(1, cfg, browser_violation_count=1, browser_seconds_away=30.0) == "medium"
    assert compute_overall_risk(1, cfg, browser_violation_count=1, browser_seconds_away=30.1) == "high"
    assert compute_overall_risk(3, cfg, browser_violation_count=3, browser_seconds_away=0.0) == "high"

    # End-to-end check: 1 violation > 30s away => high risk
    s_long_started = start_assigned_session(integrity_client, "stu-bi-long", "dbms-quick")
    s_long_away = s_long_started["session_id"]
    integrity_client.post(
        f"/session/{s_long_away}/event",
        headers={"X-Session-Token": s_long_started["session_token"]},
        json={"type": "tab_switch", "timestamp": "2026-12-19T18:01:00Z", "data": {"seconds_away": 31.5}},
    )
    rep_long = integrity_client.get(f"/session/{s_long_away}/report").json()
    assert rep_long["browser_integrity"]["total_count"] == 1
    assert rep_long["browser_integrity"]["total_seconds_away"] == 31.5
    assert rep_long["overall_risk"] == "high"

    # End-to-end check: 2 quick violations (<=30s) => medium risk
    s_med_started = start_assigned_session(integrity_client, "stu-bi-med", "dbms-quick")
    s_med = s_med_started["session_id"]
    med_hdr = {"X-Session-Token": s_med_started["session_token"]}
    integrity_client.post(
        f"/session/{s_med}/event",
        headers=med_hdr,
        json={"type": "window_blur", "timestamp": "2026-12-19T18:02:00Z", "data": {}},
    )
    integrity_client.post(
        f"/session/{s_med}/event",
        headers=med_hdr,
        json={"type": "copy_paste_attempt", "timestamp": "2026-12-19T18:02:05Z", "data": {"action": "copy"}},
    )
    rep_med = integrity_client.get(f"/session/{s_med}/report").json()
    assert rep_med["browser_integrity"]["total_count"] == 2
    assert rep_med["overall_risk"] == "medium"


def test_event_endpoint_rejects_unknown_session_404_and_unknown_type_422(
    integrity_client: TestClient,
) -> None:
    """POST /session/{id}/event rejects unknown session IDs with 404 and unsupported types with 422."""
    missing_resp = integrity_client.post(
        "/session/nonexistent-session-999/event",
        headers={"X-Session-Token": "some-token"},
        json={"type": "tab_switch", "timestamp": "2026-12-19T18:05:00Z", "data": {}},
    )
    assert missing_resp.status_code == 404

    val_started = start_assigned_session(integrity_client, "stu-bi-val", "dbms-quick")
    session_id = val_started["session_id"]
    val_hdr = {"X-Session-Token": val_started["session_token"]}

    bad_type = integrity_client.post(
        f"/session/{session_id}/event",
        headers=val_hdr,
        json={"type": "made_up_violation", "timestamp": "2026-12-19T18:05:05Z", "data": {}},
    )
    assert bad_type.status_code == 422

    bad_seconds = integrity_client.post(
        f"/session/{session_id}/event",
        headers=val_hdr,
        json={"type": "tab_switch", "timestamp": "2026-12-19T18:05:10Z", "data": {"seconds_away": -2}},
    )
    assert bad_seconds.status_code == 422


def test_end_session_endpoint_and_report_access(integrity_client: TestClient) -> None:
    """POST /session/{id}/end marks session completed while preserving /report access and 404 checks."""
    assert integrity_client.post("/session/missing-sess/end", headers={"X-Session-Token": "some-token"}).status_code == 404

    end_started = start_assigned_session(integrity_client, "stu-bi-end", "dbms-quick")
    session_id = end_started["session_id"]
    end_hdr = {"X-Session-Token": end_started["session_token"]}

    integrity_client.post(
        f"/session/{session_id}/event",
        headers=end_hdr,
        json={"type": "copy_paste_attempt", "timestamp": "2026-12-19T18:15:00Z", "data": {"action": "copy"}},
    )
    end_resp = integrity_client.post(f"/session/{session_id}/end", headers=end_hdr)
    assert end_resp.status_code == 200
    assert end_resp.json() == {"status": "ended"}

    rep = integrity_client.get(f"/session/{session_id}/report")
    assert rep.status_code == 200
    assert rep.json()["status"] == "completed"
    assert rep.json()["browser_integrity"]["total_count"] == 1


def test_session_demo_contains_browser_integrity_hooks(integrity_client: TestClient) -> None:
    """Live exam page (and /dashboard/session-demo redirect) embeds strict exam lock states, beep alert, overlay, and unlock hooks."""
    assign_student(integrity_client, "stu-hooks-1", "dbms-quick")
    html = student_get(integrity_client, "stu-hooks-1", "/exam").text
    for expected in (
        "sessionState",
        "End Session",
        "Return to fullscreen to continue",
        "Session ended - you may now leave this page",
        "Your exam was ended because of repeated violations",
        "Re-enter Fullscreen",
        "Leaving the exam window was recorded",
        "requestFullscreen",
        "navigator.keyboard.lock",
        "navigator.keyboard.unlock",
        "attachExamLockListeners",
        "detachExamLockListeners",
        "AudioContext",
        "stopActiveBeep",
        "square",
        "1000",
        "0.4",
        "0.15",
        "0.08",
        "Sound check",
        "5000",
        "violation-flash",
        "tab_switch",
        "window_blur",
        "fullscreen_exit",
        "copy_paste_attempt",
        "devtools_shortcut",
        "select_all",
        "ctrl+p",
        "ctrl+s",
        "ctrl+u",
        "beforeunload",
        "1500",
        "Camera active",
        "Look at the screen",
        'id="self-preview-box" class="video-wrap"',
        "clamp(185px, 28vh, 320px)",
        "transform: scaleX(-1)",
        "face-centering-guide",
        "face-oval",
    ):
        assert expected in html

    # Single getUserMedia call feeds both the top mirrored preview and frame capture.
    assert html.count("getUserMedia") == 1
    assert '<video id="webcam" autoplay muted playsinline></video>' in html

    for removed in (
        "browser-lock-toggle",
        "Browser lock",
        "beep-toggle",
        "Beep alerts",
        "debug-toggle",
        "debug-overlay",
        "renderDebugOverlay",
        "cfg-conf-phone",
        "VIVA_DEV_MODE",
        "cam-hidden-capture",
        "width: 1px; height: 1px",
        "class=\"self-preview\"",
        'id="enroll-file"',
        '<select id="question-set"',
        'id="access-code"',
    ):
        assert removed not in html

    for readonly_hook in (
        'id="student-id"',
        'id="assigned-student-name"',
        'id="assigned-question-set"',
        'id="assigned-attempt"',
        "/session/lookup",
    ):
        assert readonly_hook in html


def test_server_dev_mode_disables_strict_mode_without_exposing_to_student_ui(
    integrity_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VIVA_DEV_MODE=1 flips strict_mode server-side for rehearsal while absent from student HTML."""
    assign_student(integrity_client, "stu-dev-1", "dbms-quick")
    assert integrity_client.get("/risk/config").json()["strict_mode"] is True
    monkeypatch.setenv("VIVA_DEV_MODE", "1")
    assert integrity_client.get("/risk/config").json()["strict_mode"] is False
    assert "VIVA_DEV_MODE" not in student_get(integrity_client, "stu-dev-1", "/exam").text
