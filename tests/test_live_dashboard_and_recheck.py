"""Tests for periodic in-session face re-check, immediate finalization, live dashboard, and student history."""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.flow import reset_flow_state
from app.identity import IdentityConfig
from app.main import create_app
from app.models import Incident, Session as SessionModel, Student
from app.monitor import MonitorConfig, evaluate_periodic_identity_recheck, reset_session_state
from app.report import ReportConfig
from tests.conftest import login_instructor

ASSETS_DIR = Path("tests/assets")


@pytest.fixture()
def live_client(
    tmp_path: Path,
) -> Generator[tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig], None, None]:
    """Isolated TestClient for periodic re-check, finalization, live tables, and student history."""
    reset_session_state()
    reset_flow_state()
    db_file = tmp_path / "test_live_dashboard.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    id_cfg = IdentityConfig(uploads_dir=str(tmp_path / "uploads"))
    mon_cfg = MonitorConfig(incidents_dir=str(tmp_path / "incidents"))
    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    with TestClient(test_app) as client:
        login_instructor(client)
        yield client, TestingSessionLocal, id_cfg, mon_cfg
    reset_session_state()
    reset_flow_state()


def _create_student_and_start(
    client: TestClient,
    id_cfg: IdentityConfig,
    *,
    student_id: str,
    name: str,
    code: str,
    question_set_id: str = "dbms-quick",
    max_attempts: int = 2,
) -> tuple[str, dict]:
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()
    with patch("app.routers.students.load_identity_config", return_value=id_cfg):
        reg = client.post(
            "/api/students",
            data={
                "student_id": student_id,
                "name": name,
                "question_set_id": question_set_id,
                "access_code": code,
                "max_attempts": str(max_attempts),
            },
            files={"enrollment_photo": ("ref.jpg", face_bytes, "image/jpeg")},
        )
        assert reg.status_code == 201, reg.text

    with (
        patch("app.routers.session.load_identity_config", return_value=id_cfg),
        patch("app.routers.session.verify_identity", return_value={"verified": True, "distance": 0.14, "threshold": 0.60, "reason": "matched"}),
    ):
        start = client.post(
            "/session/start",
            data={"student_id": student_id, "access_code": code},
            files={"frame": ("live.jpg", face_bytes, "image/jpeg")},
        )
        assert start.status_code == 200, start.text
    payload = start.json()
    return payload["session_id"], {"Authorization": f"Bearer {payload['session_token']}"}


def test_periodic_recheck_unit_skips_no_face_and_flags_on_three_mismatches(
    live_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Periodic face re-check skips absent faces, resets on match, and raises different_person after 3 misses."""
    _, SessionMaker, _, mon_cfg = live_client
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    ref_path = ASSETS_DIR / "normal_face.jpg"

    with SessionMaker() as db:
        db.add(Student(id="22RCK01", name="Recheck Student", enrollment_photo_path=str(ref_path)))
        db.add(
            SessionModel(
                id="sess-recheck-1",
                student_id="22RCK01",
                question_set_id="dbms-quick",
                status="active",
                started_at=datetime.now(timezone.utc),
                identity_verified=True,
                attempt_number=1,
            )
        )
        db.commit()

        # Anchored at t=0 -> not checked before 5 minutes (300 s)
        r0 = evaluate_periodic_identity_recheck(
            "sess-recheck-1", frame, str(ref_path), student_id="22RCK01", attempt_number=1,
            interval_minutes=5.0, consecutive_required=3, now_s=0.0, db=db, config=mon_cfg,
        )
        assert r0["checked"] is False

        # At t=301 -> no_face should NOT increment mismatch streak
        with patch("app.identity.verify_identity", return_value={"verified": False, "distance": 1.0, "reason": "no_face"}):
            r_nf = evaluate_periodic_identity_recheck(
                "sess-recheck-1", frame, str(ref_path), student_id="22RCK01", attempt_number=1,
                interval_minutes=5.0, consecutive_required=3, now_s=301.0, db=db, config=mon_cfg,
            )
        assert r_nf["flagged"] is False and r_nf["checked"] is False

        # Miss 1 & 2 -> not yet flagged; match resets streak
        with patch("app.identity.verify_identity", return_value={"verified": False, "distance": 0.85, "reason": "mismatch"}):
            assert evaluate_periodic_identity_recheck(
                "sess-recheck-1", frame, str(ref_path), student_id="22RCK01", attempt_number=1,
                interval_minutes=5.0, consecutive_required=3, now_s=302.0, db=db, config=mon_cfg,
            )["flagged"] is False
        with patch("app.identity.verify_identity", return_value={"verified": True, "distance": 0.21, "reason": "matched"}):
            matched = evaluate_periodic_identity_recheck(
                "sess-recheck-1", frame, str(ref_path), student_id="22RCK01", attempt_number=1,
                interval_minutes=5.0, consecutive_required=3, now_s=303.0, db=db, config=mon_cfg,
            )
            assert matched["verified"] is True

        # Wait another interval (t=605), then 3 consecutive mismatches raise different_person
        with patch("app.identity.verify_identity", return_value={"verified": False, "distance": 0.91, "reason": "mismatch"}):
            m1 = evaluate_periodic_identity_recheck(
                "sess-recheck-1", frame, str(ref_path), student_id="22RCK01", attempt_number=1,
                interval_minutes=5.0, consecutive_required=3, now_s=605.0, db=db, config=mon_cfg,
            )
            m2 = evaluate_periodic_identity_recheck(
                "sess-recheck-1", frame, str(ref_path), student_id="22RCK01", attempt_number=1,
                interval_minutes=5.0, consecutive_required=3, now_s=606.0, db=db, config=mon_cfg,
            )
            m3 = evaluate_periodic_identity_recheck(
                "sess-recheck-1", frame, str(ref_path), student_id="22RCK01", attempt_number=1,
                interval_minutes=5.0, consecutive_required=3, now_s=607.0, db=db, config=mon_cfg,
            )
        db.commit()

        assert m1["flagged"] is False and m2["flagged"] is False
        assert m3["flagged"] is True
        assert m3["flag"]["type"] == "different_person"
        assert m3["episode_increment"] == 1
        assert Path(m3["flag"]["frame_path"]).is_file()

        inc = db.query(Incident).filter(Incident.session_id == "sess-recheck-1").one()
        assert inc.type == "different_person"
        assert inc.student_id == "22RCK01"
        assert inc.attempt_number == 1


def test_periodic_recheck_through_frame_endpoint_increments_violations(
    live_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """POST /session/{id}/frame raises different_person violation with photo after 3 re-check misses."""
    client, _, id_cfg, mon_cfg = live_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()
    session_id, s_headers = _create_student_and_start(
        client, id_cfg, student_id="22FRM01", name="Frame Recheck", code="FRM12345"
    )
    risk_cfg = ReportConfig(face_recheck_interval_minutes=0.0, face_recheck_consecutive_failures=3)
    fake_inspection = {
        "frame_width": 640,
        "frame_height": 480,
        "face_info": {"face_count": 1, "face_boxes": [[10, 10, 110, 110]], "yaw_degrees": 0.0, "pitch_degrees": 0.0},
        "seconds_since_last_face": 0.0,
        "object_detections": [],
        "latency_ms": 12.0,
        "episode_increment": 0,
    }

    with (
        patch("app.routers.session.load_monitor_config", return_value=mon_cfg),
        patch("app.routers.session.load_report_config", return_value=risk_cfg),
        patch("app.routers.session.process_frame_with_details", return_value=([], fake_inspection)),
        patch("app.identity.verify_identity", return_value={"verified": False, "distance": 0.89, "reason": "mismatch"}),
    ):
        for i in range(2):
            res = client.post(
                f"/session/{session_id}/frame",
                headers=s_headers,
                files={"frame": (f"f{i}.jpg", face_bytes, "image/jpeg")},
            )
            assert res.status_code == 200
            assert res.json()["violation_count"] == 0

        res3 = client.post(
            f"/session/{session_id}/frame",
            headers=s_headers,
            files={"frame": ("f3.jpg", face_bytes, "image/jpeg")},
        )
        assert res3.status_code == 200
        body3 = res3.json()
        assert body3["violation_count"] == 1
        assert any(f["type"] == "different_person" for f in body3["flags"])
        dp_flag = next(f for f in body3["flags"] if f["type"] == "different_person")
        assert Path(dp_flag["frame_path"]).is_file()


def test_live_dashboard_ordering_student_history_and_auth_isolation(
    live_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Finished sessions appear newest-first on /sessions/live, multi-attempt history works, and auth is enforced."""
    client, SessionMaker, id_cfg, mon_cfg = live_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    # Student 1 completes Attempt 1, then gets re-access for Attempt 2 (in progress)
    s1_attempt1, h1 = _create_student_and_start(
        client, id_cfg, student_id="22LIVE01", name="Live One", code="LIVE1111", max_attempts=3
    )
    ev = client.post(
        f"/session/{s1_attempt1}/event",
        headers=h1,
        json={"type": "tab_switch", "timestamp": datetime.now(timezone.utc).isoformat(), "data": {"seconds_away": 2.0}},
    )
    assert ev.status_code == 200
    with patch("app.routers.session.load_monitor_config", return_value=mon_cfg):
        end1 = client.post(f"/session/{s1_attempt1}/end", headers=h1)
    assert end1.status_code == 200

    # Student 2 completes AFTER Student 1 (so should appear first in recently_finished)
    s2_id, h2 = _create_student_and_start(
        client, id_cfg, student_id="22LIVE02", name="Live Two", code="LIVE2222"
    )
    end2 = client.post(f"/session/{s2_id}/end", headers=h2)
    assert end2.status_code == 200

    # Ensure distinct ended_at ordering deterministically in DB (SQLite timestamp resolution can tie in <1ms)
    with SessionMaker() as db:
        row1 = db.get(SessionModel, s1_attempt1)
        row2 = db.get(SessionModel, s2_id)
        row1.ended_at = datetime.now(timezone.utc) - timedelta(seconds=10)
        row2.ended_at = datetime.now(timezone.utc)
        db.commit()

    # Reuse code Attempt -> logs reuse_attempt on 22LIVE01
    reuse = client.post(
        "/session/start",
        data={"student_id": "22LIVE01", "access_code": "LIVE1111"},
        files={"frame": ("live.jpg", face_bytes, "image/jpeg")},
    )
    assert reuse.status_code == 409

    # Grant re-access and start Attempt 2 (remains active / in_progress)
    grant = client.post(
        "/api/students/22LIVE01/grant-reaccess",
        json={"reason": "Mic dropped mid-viva", "access_code": "LIVE1112"},
    )
    assert grant.status_code == 200
    with (
        patch("app.routers.session.load_identity_config", return_value=id_cfg),
        patch("app.routers.session.verify_identity", return_value={"verified": True, "distance": 0.12, "threshold": 0.60, "reason": "matched"}),
    ):
        s1_attempt2 = client.post(
            "/session/start",
            data={"student_id": "22LIVE01", "access_code": "LIVE1112"},
            files={"frame": ("live.jpg", face_bytes, "image/jpeg")},
        ).json()["session_id"]

    # Also mark a third student face-locked so alert list populates
    with SessionMaker() as db:
        db.add(
            Student(
                id="22LOCK99",
                name="Locked Student",
                enrollment_photo_path=str(ASSETS_DIR / "normal_face.jpg"),
                face_locked=True,
                failed_face_attempts=3,
            )
        )
        db.commit()

    live = client.get("/sessions/live")
    assert live.status_code == 200
    ldata = live.json()
    fin_ids = [s["session_id"] for s in ldata["recently_finished"]]
    prog_ids = [s["session_id"] for s in ldata["in_progress"]]
    assert fin_ids[:2] == [s2_id, s1_attempt1]
    assert ldata["recently_finished"][1]["attempt_number"] == 1
    assert ldata["recently_finished"][1]["violation_count"] == 1
    assert s1_attempt2 in prog_ids
    assert any(s["student_id"] == "22LOCK99" for s in ldata["face_locked_students"])

    # Unlock 22LOCK99 -> clears from face_locked_students
    unlk = client.post("/api/students/22LOCK99/unlock")
    assert unlk.status_code == 200
    live2 = client.get("/sessions/live").json()
    assert not any(s["student_id"] == "22LOCK99" for s in live2["face_locked_students"])

    # Student history includes both attempts, re-access grant, and reuse_attempt security event
    st_hist = client.get("/students/22LIVE01")
    assert st_hist.status_code == 200
    sh = st_hist.json()
    assert [s["attempt_number"] for s in sh["sessions"]] == [2, 1] or {s["attempt_number"] for s in sh["sessions"]} == {1, 2}
    assert any(g["reason"] == "Mic dropped mid-viva" for g in sh["reaccess_grants"])
    assert any(ev["type"] == "reuse_attempt" for ev in sh["security_events"])

    # Dashboard & student HTML contain required live hooks
    dash_html = client.get("/dashboard").text
    for needle in ("recently-finished-body", "in-progress-body", "row-flash", "/sessions/live", "3000", "security_events", "reaccess_grants"):
        assert needle in dash_html

    stud_html = client.get("/dashboard/student/22LIVE01").text
    for needle in ("grants-body", "security-events-body", "Unlock Face Lock"):
        assert needle in stud_html

    # Student token CANNOT access /sessions/live, /students/22LIVE01, or /session/{id}/report; unauthenticated gets 401/302
    client.cookies.clear()
    assert client.get("/sessions/live", headers=h1).status_code == 401
    assert client.get("/students/22LIVE01", headers=h1).status_code == 401
    assert client.get(f"/session/{s1_attempt1}/report", headers=h1).status_code == 401
    assert client.get("/dashboard", follow_redirects=False).status_code in (302, 303, 307, 401)
