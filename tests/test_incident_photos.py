"""Tests for Part 1: incident snapshots on browser events, gallery filter/modal, and retention purge."""

from __future__ import annotations

import os
import time
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.main import create_app
from app.monitor import MonitorConfig, reset_session_state
from app.report import BROWSER_INTEGRITY_TYPES, load_report_config
from scripts.purge_incidents import purge_old_incident_photos
from tests.conftest import assign_student, login_instructor, seed_fixture_question_bank, start_assigned_session, student_get

ASSETS_DIR = Path("tests/fixtures/assets")


@pytest.fixture()
def photo_client(tmp_path: Path) -> Generator[tuple[TestClient, MonitorConfig], None, None]:
    """Isolated TestClient with isolated incidents directory."""
    reset_session_state()
    db_file = tmp_path / "test_photos.db"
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

    mon_cfg = MonitorConfig(incidents_dir=str(tmp_path / "incidents"))
    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    with TestClient(test_app) as client:
        login_instructor(client)
        yield client, mon_cfg
    reset_session_state()


def test_browser_event_saves_snapshot_for_all_types_and_missing_shows_fallback(
    photo_client: tuple[TestClient, MonitorConfig],
) -> None:
    """Every browser event type persists uploaded JPEG snapshot to incidents_dir; absent snapshot stores None."""
    client, mon_cfg = photo_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    started = start_assigned_session(client, "stu-snap-1", "dbms-quick")
    sid = started["session_id"]
    hdr1 = {"X-Session-Token": started["session_token"]}

    with patch("app.routers.session.load_monitor_config", return_value=mon_cfg), patch(
        "app.routers.dashboard.load_monitor_config", return_value=mon_cfg
    ):
        for idx, ev_type in enumerate(sorted(BROWSER_INTEGRITY_TYPES)):
            resp = client.post(
                f"/session/{sid}/event",
                headers=hdr1,
                data={
                    "type": ev_type,
                    "timestamp": f"2026-12-20T10:00:0{idx}Z",
                    "data": '{"seconds_away": 2.5}' if ev_type == "tab_switch" else "{}",
                },
                files={"snapshot": (f"{ev_type}.jpg", face_bytes, "image/jpeg")},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "logged"
            assert body["frame_path"]
            saved_file = Path(body["frame_path"])
            assert saved_file.is_file()
            assert saved_file.parent == Path(mon_cfg.incidents_dir)

            # Photo route serves saved JPEG bytes
            img_resp = client.get(f"/incidents/{saved_file.name}")
            assert img_resp.status_code == 200
            assert img_resp.headers["content-type"].startswith("image/jpeg")

        # Event without snapshot stores frame_path=None and displays "no photo available"
        started2 = start_assigned_session(client, "stu-snap-2", "dbms-quick")
        sid2 = started2["session_id"]
        no_snap = client.post(
            f"/session/{sid2}/event",
            headers={"X-Session-Token": started2["session_token"]},
            json={"type": "window_blur", "timestamp": "2026-12-20T10:01:00Z", "data": {}},
        )
        assert no_snap.status_code == 200
        assert no_snap.json()["frame_path"] is None

        rep = client.get(f"/session/{sid2}/report").json()
        assert rep["incidents"][0]["frame_path"] is None

        html_rep = client.get(f"/session/{sid2}/report.html").text
        assert "no photo available" in html_rep
        assert "report-type-filter" in html_rep


def test_dashboard_and_student_hooks_for_snapshots_and_type_filter(
    photo_client: tuple[TestClient, MonitorConfig],
) -> None:
    """Dashboard has type filter + lightbox modal; student demo captures snapshots with no /incidents/ exposure."""
    client, _ = photo_client
    dash_html = client.get("/dashboard").text
    assert "incident-type-filter" in dash_html
    assert "photo-modal" in dash_html
    assert "no photo available" in dash_html
    assert "openPhotoModal" in dash_html

    assign_student(client, "stu-hooks-photo", "dbms-quick")
    demo_html = student_get(client, "stu-hooks-photo", "/exam").text
    assert "captureSnapshotBlobSafe" in demo_html
    assert 'form.append("snapshot"' in demo_html
    assert "/incidents/" not in demo_html


def test_retention_config_and_purge_incidents_script(tmp_path: Path) -> None:
    """risk_config.json defines 30-day retention and purge_incidents.py deletes only aged photos."""
    cfg = load_report_config(Path("data/risk_config.json"))
    assert cfg.incident_retention_days == 30

    inc_dir = tmp_path / "incidents"
    inc_dir.mkdir(parents=True, exist_ok=True)
    old_file = inc_dir / "old_incident.jpg"
    new_file = inc_dir / "new_incident.jpg"
    old_file.write_bytes(b"old-jpg")
    new_file.write_bytes(b"new-jpg")

    now_ts = time.time()
    os.utime(old_file, (now_ts - 35 * 86400, now_ts - 35 * 86400))
    os.utime(new_file, (now_ts - 2 * 86400, now_ts - 2 * 86400))

    res = purge_old_incident_photos(incidents_dir=inc_dir, retention_days=30, dry_run=False, now_ts=now_ts)
    assert res["deleted"] == ["old_incident.jpg"]
    assert res["kept"] == 1
    assert not old_file.exists()
    assert new_file.exists()
