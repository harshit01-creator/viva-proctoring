"""Tests for violation counting, episode grouping, debounce, warnings, and auto-termination."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.main import create_app
from app.models import Session as SessionModel
from app.monitor import MonitorConfig, reset_session_state
from tests.conftest import login_instructor, seed_fixture_question_bank, start_assigned_session

ASSETS_DIR = Path("tests/fixtures/assets")


@pytest.fixture()
def violation_client(tmp_path: Path) -> Generator[tuple[TestClient, sessionmaker, MonitorConfig], None, None]:
    """Isolated TestClient backed by a temp SQLite database."""
    reset_session_state()
    db_file = tmp_path / "test_violations.db"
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

    cfg = MonitorConfig(incidents_dir=str(tmp_path / "incidents"))
    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    with TestClient(test_app) as client:
        login_instructor(client)
        yield client, TestingSessionLocal, cfg
    reset_session_state()


def test_event_debounce_warnings_auto_termination_and_409_rejects(
    violation_client: tuple[TestClient, sessionmaker, MonitorConfig],
) -> None:
    """Count browser events once after 1.5s debounce, warn at warn_at/final, auto-end at max, reject 409."""
    client, SessionLocalTest, cfg = violation_client
    risk_cfg = client.get("/risk/config").json()
    assert risk_cfg["max_violations"] == 5
    assert risk_cfg["warn_at"] == 3

    started = start_assigned_session(client, "stu-viol-1", "dbms-quick")
    session_id = started["session_id"]
    hdr = {"X-Session-Token": started["session_token"]}

    # 1. Rapid repeat of same event type (<1.5s) is debounced and does not increment count.
    r1 = client.post(
        f"/session/{session_id}/event",
        headers=hdr,
        json={"type": "copy_paste_attempt", "timestamp": "2026-12-19T19:00:00.0Z", "data": {}},
    ).json()
    assert r1["status"] == "logged"
    assert r1["violation_count"] == 1
    assert r1["warning_level"] == "none"

    r1_dup = client.post(
        f"/session/{session_id}/event",
        headers=hdr,
        json={"type": "copy_paste_attempt", "timestamp": "2026-12-19T19:00:00.8Z", "data": {}},
    ).json()
    assert r1_dup["status"] == "debounced"
    assert r1_dup["violation_count"] == 1

    # 2. Violation #2 -> still none; #3 -> warn_at; #4 -> final warning; #5 -> terminated_violations.
    r2 = client.post(
        f"/session/{session_id}/event",
        headers=hdr,
        json={"type": "window_blur", "timestamp": "2026-12-19T19:00:02.0Z", "data": {}},
    ).json()
    assert r2["violation_count"] == 2
    assert r2["warning_level"] == "none"

    r3 = client.post(
        f"/session/{session_id}/event",
        headers=hdr,
        json={"type": "tab_switch", "timestamp": "2026-12-19T19:00:04.0Z", "data": {"seconds_away": 2.0}},
    ).json()
    assert r3["violation_count"] == 3
    assert r3["warning_level"] == "warn"
    assert r3["terminated"] is False

    r4 = client.post(
        f"/session/{session_id}/event",
        headers=hdr,
        json={"type": "devtools_shortcut", "timestamp": "2026-12-19T19:00:06.0Z", "data": {"shortcut": "F12"}},
    ).json()
    assert r4["violation_count"] == 4
    assert r4["warning_level"] == "final"
    assert r4["terminated"] is False

    r5 = client.post(
        f"/session/{session_id}/event",
        headers=hdr,
        json={"type": "fullscreen_exit", "timestamp": "2026-12-19T19:00:08.0Z", "data": {}},
    ).json()
    assert r5["violation_count"] == 5
    assert r5["warning_level"] == "terminated"
    assert r5["terminated"] is True
    assert r5["termination_reason"]

    # Check DB Session row persisted count and status.
    db = SessionLocalTest()
    try:
        sess = db.get(SessionModel, session_id)
        assert sess is not None
        assert sess.violation_count == 5
        assert sess.status == "terminated_violations"
        assert sess.termination_reason is not None
        assert sess.report_json is not None
    finally:
        db.close()

    # 3. Further /event, /answer, and /frame calls return 409 Conflict with clear body.
    ev_409 = client.post(
        f"/session/{session_id}/event",
        headers=hdr,
        json={"type": "window_blur", "timestamp": "2026-12-19T19:00:10.0Z", "data": {}},
    )
    assert ev_409.status_code == 409
    assert ev_409.json()["detail"]["code"] == "terminated_violations"

    ans_409 = client.post(
        f"/session/{session_id}/answer",
        headers=hdr,
        json={"question_id": "DBMS-01", "transcript": "Normalization reduces redundancy.", "duration_seconds": 5.0},
    )
    assert ans_409.status_code == 409
    assert ans_409.json()["detail"]["code"] == "terminated_violations"

    normal_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()
    with patch("app.routers.session.load_monitor_config", return_value=cfg):
        frame_409 = client.post(
            f"/session/{session_id}/frame",
            headers=hdr,
            files={"frame": ("normal.jpg", normal_bytes, "image/jpeg")},
        )
    assert frame_409.status_code == 409
    assert frame_409.json()["detail"]["code"] == "terminated_violations"

    # 4. Report includes reason, count, and violations list.
    rep = client.get(f"/session/{session_id}/report").json()
    assert rep["status"] == "terminated_violations"
    assert rep["violation_count"] == 5
    assert rep["max_violations"] == 5
    assert rep["termination_reason"]
    assert len(rep["violations"]) == 5


def test_monitor_episode_counting_across_frames_clear_and_cooldown(
    violation_client: tuple[TestClient, sessionmaker, MonitorConfig],
) -> None:
    """Continuous monitor flag counts once per episode; restarts after clear or 5s cooldown."""
    client, _, cfg = violation_client
    ep_started = start_assigned_session(client, "stu-ep-1", "dbms-quick")
    session_id = ep_started["session_id"]
    ep_hdr = {"X-Session-Token": ep_started["session_token"]}

    normal_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()
    with patch("app.routers.session.load_monitor_config", return_value=cfg):
        with patch(
            "app.monitor.inspect_frame",
            side_effect=[
                # Episode 1 starts at t=0 -> violation_count becomes 1
                {
                    "frame_bgr": __import__("cv2").imread(str(ASSETS_DIR / "normal_face.jpg")),
                    "frame_width": 640,
                    "frame_height": 480,
                    "flags": [{"type": "cell_phone", "confidence": 0.8}],
                    "new_episode_flags": [{"type": "cell_phone", "confidence": 0.8}],
                    "episode_increment": 1,
                    "object_detections": [],
                    "face_info": {"face_count": 1, "face_boxes": [], "yaw_degrees": 0.0},
                    "seconds_since_last_face": 0.0,
                    "latency_ms": 10.0,
                },
                # Same continuous episode (<5s) -> episode_increment=0 -> violation_count stays 1
                {
                    "frame_bgr": __import__("cv2").imread(str(ASSETS_DIR / "normal_face.jpg")),
                    "frame_width": 640,
                    "frame_height": 480,
                    "flags": [{"type": "cell_phone", "confidence": 0.82}],
                    "new_episode_flags": [],
                    "episode_increment": 0,
                    "object_detections": [],
                    "face_info": {"face_count": 1, "face_boxes": [], "yaw_degrees": 0.0},
                    "seconds_since_last_face": 0.0,
                    "latency_ms": 10.0,
                },
            ],
        ):
            f1 = client.post(
                f"/session/{session_id}/frame",
                headers=ep_hdr,
                files={"frame": ("f1.jpg", normal_bytes, "image/jpeg")},
            ).json()
            assert f1["violation_count"] == 1
            f2 = client.post(
                f"/session/{session_id}/frame",
                headers=ep_hdr,
                files={"frame": ("f2.jpg", normal_bytes, "image/jpeg")},
            ).json()
            assert f2["violation_count"] == 1
            assert len(f2["flags"]) == 1


def test_record_monitor_episodes_clear_and_cooldown() -> None:
    """Episode starts once, suppresses repeats within 5s, restarts on clear or after 5s."""
    from app.monitor import _get_session_state, _record_monitor_episodes

    reset_session_state("ep-unit")
    st = _get_session_state("ep-unit")
    phone = [{"type": "cell_phone", "confidence": 0.9}]

    assert len(_record_monitor_episodes(st, phone, now_s=0.0, cooldown_seconds=5.0)) == 1
    assert len(_record_monitor_episodes(st, phone, now_s=2.0, cooldown_seconds=5.0)) == 0
    # After 5s cooldown while still present -> counts as new episode
    assert len(_record_monitor_episodes(st, phone, now_s=5.1, cooldown_seconds=5.0)) == 1
    # Clear episode -> immediately counts when seen again
    assert len(_record_monitor_episodes(st, [], now_s=5.5, cooldown_seconds=5.0)) == 0
    assert len(_record_monitor_episodes(st, phone, now_s=6.0, cooldown_seconds=5.0)) == 1
    reset_session_state("ep-unit")
