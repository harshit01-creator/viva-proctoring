"""Tests for ID-only student gating, 1-face reference photo validation, face lock, reuse/tamper logs, and re-access."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.flow import load_questions_for_set, reset_flow_state
from app.identity import IdentityConfig
from app.main import create_app
from app.models import Incident, Session as SessionModel
from app.monitor import MonitorConfig, reset_session_state
from tests.conftest import login_instructor, seed_fixture_question_bank

ASSETS_DIR = Path("tests/fixtures/assets")


@pytest.fixture()
def assign_client(
    tmp_path: Path,
) -> Generator[tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig], None, None]:
    """Isolated TestClient for assignment, ID-only lookup, face-lock, and re-access tests."""
    reset_session_state()
    reset_flow_state()
    db_file = tmp_path / "test_assignments.db"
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

    id_cfg = IdentityConfig(uploads_dir=str(tmp_path / "uploads"))
    mon_cfg = MonitorConfig(incidents_dir=str(tmp_path / "incidents"))
    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    with TestClient(test_app) as client:
        login_instructor(client)
        yield client, TestingSessionLocal, id_cfg, mon_cfg
    reset_session_state()
    reset_flow_state()


def test_no_access_codes_in_schema_and_reference_face_validation(
    assign_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """No access code columns/routes/inputs exist; 0/multi-face photos rejected; unknown IDs return generic message."""
    client, SessionMaker, id_cfg, _ = assign_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()
    no_face_bytes = (ASSETS_DIR / "no_face.jpg").read_bytes()
    two_faces_bytes = (ASSETS_DIR / "two_faces.jpg").read_bytes()

    with patch("app.routers.students.load_identity_config", return_value=id_cfg):
        # Missing reference photo -> 422
        assert (
            client.post(
                "/api/students",
                data={"student_id": "22NOIMG", "name": "No Photo", "question_set_id": "dbms-quick"},
            ).status_code
            == 422
        )

        # No-face photo -> 422
        r_noface = client.post(
            "/api/students",
            data={"student_id": "22NOFACE", "name": "No Face", "question_set_id": "dbms-quick"},
            files={"enrollment_photo": ("empty.jpg", no_face_bytes, "image/jpeg")},
        )
        assert r_noface.status_code == 422
        assert "no_face" in r_noface.json()["detail"]["code"]

        # Several-faces photo -> 422
        r_two = client.post(
            "/api/students",
            data={"student_id": "22TWOFACE", "name": "Two Faces", "question_set_id": "dbms-quick"},
            files={"enrollment_photo": ("two.jpg", two_faces_bytes, "image/jpeg")},
        )
        assert r_two.status_code == 422
        assert "multiple_faces" in r_two.json()["detail"]["code"]

        # Valid 1-face photo -> 201, no code fields returned
        created = client.post(
            "/api/students",
            data={"student_id": "22ID01", "name": "Asha Nair", "question_set_id": "dbms-set-1"},
            files={"enrollment_photo": ("asha.jpg", face_bytes, "image/jpeg")},
        )
        assert created.status_code == 201
        c_body = created.json()
        assert "access_code" not in c_body
        assert "issued_access_code" not in c_body
        assert c_body["attempt_status"] == "ready"

        prev = client.get("/api/students/22ID01/photo")
        assert prev.status_code == 200
        assert prev.headers["content-type"].startswith("image/jpeg")

    # Ensure zero access_code columns exist on students or sessions tables
    db = SessionMaker()
    try:
        stu_cols = [r[1] for r in db.execute(text("PRAGMA table_info(students)")).fetchall()]
        sess_cols = [r[1] for r in db.execute(text("PRAGMA table_info(sessions)")).fetchall()]
        assert not any("access_code" in c for c in stu_cols)
        assert not any("access_code" in c for c in sess_cols)
    finally:
        db.close()

    # Old code management routes are removed; student page has NO access-code input
    assert client.post("/api/students/22ID01/set-code", json={"access_code": "ABC12345"}).status_code == 404
    assert client.post("/api/students/22ID01/regenerate-code").status_code == 404
    assert client.post("/api/students/22ID01/revoke-code").status_code == 404
    demo_html = client.get("/dashboard/session-demo").text
    assert 'id="student-id"' in demo_html
    assert 'id="access-code"' not in demo_html

    # Unknown ID returns generic "ID not found"
    unk_lookup = client.post("/session/lookup", json={"student_id": "UNKNOWN-999"})
    assert unk_lookup.status_code == 404
    assert unk_lookup.json()["detail"]["message"] == "ID not found"
    unk_start = client.post(
        "/session/start",
        data={"student_id": "UNKNOWN-999"},
        files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
    )
    assert unk_start.status_code == 404
    assert unk_start.json()["detail"]["message"] == "ID not found"


def test_one_time_reuse_refused_logged_and_grant_reaccess_creates_attempt_2(
    assign_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Student ID starts once (2nd start refused & logged reuse_attempt); Grant re-access issues attempt 2."""
    client, SessionMaker, id_cfg, mon_cfg = assign_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with patch("app.routers.students.load_identity_config", return_value=id_cfg):
        assert (
            client.post(
                "/api/students",
                data={"student_id": "22ONCE01", "name": "Dev Student", "question_set_id": "dbms-quick", "max_attempts": "2"},
                files={"enrollment_photo": ("ref.jpg", face_bytes, "image/jpeg")},
            ).status_code
            == 201
        )

    with patch("app.routers.session.load_identity_config", return_value=id_cfg), patch(
        "app.routers.session.load_monitor_config", return_value=mon_cfg
    ):
        s1 = client.post(
            "/session/start",
            data={"student_id": "22ONCE01"},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert s1.status_code == 200
        sid_1 = s1.json()["session_id"]
        tok_1 = s1.json()["session_token"]
        assert s1.json()["attempt_number"] == 1

        # End attempt 1 -> same Student ID cannot start again without re-access grant
        assert client.post(f"/session/{sid_1}/end", headers={"X-Session-Token": tok_1}).status_code == 200
        reuse = client.post(
            "/session/start",
            data={"student_id": "22ONCE01"},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert reuse.status_code == 409
        assert "already been started" in reuse.json()["detail"]["message"]

        rep_1 = client.get(f"/session/{sid_1}/report").json()
        assert any(i["type"] == "reuse_attempt" for i in rep_1["incidents"])

        # Reason is required for Grant re-access
        assert client.post("/api/students/22ONCE01/grant-reaccess", json={"reason": "   "}).status_code == 422

        # Grant re-access creates Attempt 2 while keeping Attempt 1
        grant = client.post(
            "/api/students/22ONCE01/grant-reaccess",
            json={"reason": "Mic dropped mid-viva"},
        )
        assert grant.status_code == 200
        assert grant.json()["current_attempt_number"] == 2
        assert grant.json()["attempt_status"] == "ready"

        s2 = client.post(
            "/session/start",
            data={"student_id": "22ONCE01"},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert s2.status_code == 200
        assert s2.json()["attempt_number"] == 2
        sid_2 = s2.json()["session_id"]
        assert sid_2 != sid_1
        client.post(f"/session/{sid_2}/end", headers={"X-Session-Token": s2.json()["session_token"]})

        cap = client.post("/api/students/22ONCE01/grant-reaccess", json={"reason": "3rd attempt?"})
        assert cap.status_code == 409
        assert cap.json()["detail"]["code"] == "max_attempts_reached"

    db = SessionMaker()
    try:
        all_sessions = (
            db.query(SessionModel)
            .filter(SessionModel.student_id == "22ONCE01")
            .order_by(SessionModel.attempt_number.asc())
            .all()
        )
        assert [s.attempt_number for s in all_sessions] == [1, 2]
    finally:
        db.close()


def test_face_mismatch_preserves_attempt_logs_photo_and_locks_after_3_failures(
    assign_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Mismatch does not start session or consume attempt, logs identity_mismatch photo, locks on 3rd failure."""
    client, SessionMaker, id_cfg, mon_cfg = assign_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with patch("app.routers.students.load_identity_config", return_value=id_cfg):
        assert (
            client.post(
                "/api/students",
                data={"student_id": "22LOCK01", "name": "Lock Candidate", "question_set_id": "dbms-quick"},
                files={"enrollment_photo": ("ref.jpg", face_bytes, "image/jpeg")},
            ).status_code
            == 201
        )

    with (
        patch("app.routers.session.load_identity_config", return_value=id_cfg),
        patch("app.routers.session.load_monitor_config", return_value=mon_cfg),
        patch(
            "app.routers.session.verify_identity",
            return_value={"verified": False, "distance": 0.91, "threshold": 0.60, "reason": "mismatch"},
        ),
    ):
        for attempt in (1, 2):
            r = client.post(
                "/session/start",
                data={"student_id": "22LOCK01"},
                files={"frame": (f"bad{attempt}.jpg", face_bytes, "image/jpeg")},
            )
            assert r.status_code == 403
            d = r.json()["detail"]
            assert d["message"] == "Face does not match the registered photo"
            assert d["failed_face_attempts"] == attempt
            assert d["face_locked"] is False

        r3 = client.post(
            "/session/start",
            data={"student_id": "22LOCK01"},
            files={"frame": ("bad3.jpg", face_bytes, "image/jpeg")},
        )
        assert r3.status_code == 403
        assert r3.json()["detail"]["face_locked"] is True

    with patch("app.routers.session.load_identity_config", return_value=id_cfg):
        locked_start = client.post(
            "/session/start",
            data={"student_id": "22LOCK01"},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert locked_start.status_code == 423

    db = SessionMaker()
    try:
        assert db.query(SessionModel).filter(SessionModel.student_id == "22LOCK01").count() == 0
        mismatches = (
            db.query(Incident)
            .filter(Incident.student_id == "22LOCK01", Incident.type == "identity_mismatch")
            .all()
        )
        assert len(mismatches) == 3
        for m in mismatches:
            assert m.frame_path and Path(m.frame_path).is_file()
    finally:
        db.close()

    stus = {s["student_id"]: s for s in client.get("/api/students").json()}
    assert stus["22LOCK01"]["face_locked"] is True
    assert stus["22LOCK01"]["attempt_used"] is False

    assert client.post("/api/students/22LOCK01/unlock").status_code == 200
    with patch("app.routers.session.load_identity_config", return_value=id_cfg):
        ok = client.post(
            "/session/start",
            data={"student_id": "22LOCK01"},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert ok.status_code == 200


def test_tamper_attempt_and_fixed_paper_order(
    assign_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Browser overrides for name/question_set_id are ignored and logged as tamper_attempt; skip returns 409."""
    client, SessionMaker, id_cfg, mon_cfg = assign_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with patch("app.routers.students.load_identity_config", return_value=id_cfg):
        assert (
            client.post(
                "/api/students",
                data={"student_id": "22TAMP-A", "name": "Real A", "question_set_id": "dbms-set-1"},
                files={"enrollment_photo": ("a.jpg", face_bytes, "image/jpeg")},
            ).status_code
            == 201
        )

    with patch("app.routers.session.load_identity_config", return_value=id_cfg), patch(
        "app.routers.session.load_monitor_config", return_value=mon_cfg
    ):
        start = client.post(
            "/session/start",
            data={
                "student_id": "22TAMP-A",
                "name": "Spoofed Name",
                "question_set_id": "dbms",
            },
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert start.status_code == 200
        body = start.json()
        assert body["student_id"] == "22TAMP-A"
        assert body["student_name"] == "Real A"
        assert body["question_set_id"] == "dbms-set-1"

        rep = client.get(f"/session/{body['session_id']}/report").json()
        tampers = [i for i in rep["incidents"] if i["type"] == "tamper_attempt"]
        assert len(tampers) == 1
        assert tampers[0]["data"]["question_set_id"]["sent"] == "dbms"

        skip = client.post(
            f"/session/{body['session_id']}/answer",
            headers={"X-Session-Token": body["session_token"]},
            json={"question_id": "DBMS-03", "transcript": "Skip.", "duration_seconds": 5.0},
        )
        assert skip.status_code == 409

    shuf_a = [q["q_id"] for q in load_questions_for_set("dbms-core", shuffle=True, seed="seed-1")]
    shuf_b = [q["q_id"] for q in load_questions_for_set("dbms-core", shuffle=True, seed="seed-1")]
    assert shuf_a == shuf_b
