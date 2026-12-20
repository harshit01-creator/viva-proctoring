"""Tests for hashed access codes, 1-face photo validation, reuse/tamper/mismatch logging, and re-access."""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta, timezone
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
from tests.conftest import login_instructor

ASSETS_DIR = Path("tests/assets")


@pytest.fixture()
def assign_client(
    tmp_path: Path,
) -> Generator[tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig], None, None]:
    """Isolated TestClient for assignment, hashed code, face-lock, and re-access tests."""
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


def test_hashed_code_custom_rules_and_reference_face_validation(
    assign_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Codes are hashed (no plaintext in DB), custom rules enforced, and 0/several-face photos rejected."""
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

        # Invalid custom code (too short / symbols) -> 422
        assert (
            client.post(
                "/api/students",
                data={"student_id": "22BAD1", "name": "Bad Code", "question_set_id": "dbms-quick", "access_code": "ABC"},
                files={"enrollment_photo": ("ok.jpg", face_bytes, "image/jpeg")},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/students",
                data={"student_id": "22BAD2", "name": "Bad Code", "question_set_id": "dbms-quick", "access_code": "ABC-123"},
                files={"enrollment_photo": ("ok.jpg", face_bytes, "image/jpeg")},
            ).status_code
            == 422
        )

        # Valid 1-face photo + custom 6-12 alnum code -> 201, code shown once only
        custom = "VIVA2026PASS"
        created = client.post(
            "/api/students",
            data={"student_id": "22HASH01", "name": "Asha Nair", "question_set_id": "dbms-set-1", "access_code": custom.lower()},
            files={"enrollment_photo": ("asha.jpg", face_bytes, "image/jpeg")},
        )
        assert created.status_code == 201
        c_body = created.json()
        assert c_body["issued_access_code"] == custom
        assert "access_code" not in c_body

        # Duplicate custom code among active unused codes rejected with 409
        dup_code = client.post(
            "/api/students",
            data={"student_id": "22HASH02", "name": "Ravi K", "question_set_id": "dbms-quick", "access_code": custom},
            files={"enrollment_photo": ("ravi.jpg", face_bytes, "image/jpeg")},
        )
        assert dup_code.status_code == 409

        # Preview endpoint serves saved reference photo
        prev = client.get("/api/students/22HASH01/photo")
        assert prev.status_code == 200
        assert prev.headers["content-type"].startswith("image/jpeg")

    # GET /api/students must NEVER return plaintext codes; SQLite rows must contain NO plaintext code
    rows = client.get("/api/students").json()
    assert len(rows) == 1
    assert rows[0]["issued_access_code"] is None
    assert rows[0]["access_code_set"] is True
    assert rows[0]["code_status"] == "unused"

    db = SessionMaker()
    try:
        raw_row = db.execute(
            text("SELECT access_code, access_code_hash FROM students WHERE id = '22HASH01'")
        ).fetchone()
        assert raw_row is not None
        assert raw_row[0] is None
        assert str(raw_row[1]).startswith("pbkdf2_sha256$")
        assert custom not in str(raw_row[1])
    finally:
        db.close()

    # Set code -> Regenerate -> Revoke lifecycle on unused student
    set_resp = client.post("/api/students/22HASH01/set-code", json={"access_code": "NEWCODE99"})
    assert set_resp.status_code == 200
    assert set_resp.json()["issued_access_code"] == "NEWCODE99"

    reg_resp = client.post("/api/students/22HASH01/regenerate-code")
    assert reg_resp.status_code == 200
    new_code = reg_resp.json()["issued_access_code"]
    assert new_code != "NEWCODE99"

    rev_resp = client.post("/api/students/22HASH01/revoke-code")
    assert rev_resp.status_code == 200
    assert rev_resp.json()["code_status"] == "revoked"
    assert (
        client.post(
            "/session/start",
            data={"student_id": "22HASH01", "access_code": new_code},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        ).status_code
        == 410
    )


def test_one_time_reuse_refused_logged_and_grant_reaccess_creates_attempt_2(
    assign_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Used code cannot be reused (logged reuse_attempt); Grant re-access issues attempt 2 and honors max_attempts."""
    client, SessionMaker, id_cfg, mon_cfg = assign_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with patch("app.routers.students.load_identity_config", return_value=id_cfg):
        stu = client.post(
            "/api/students",
            data={"student_id": "22ONCE01", "name": "Dev Student", "question_set_id": "dbms-quick", "max_attempts": "2"},
            files={"enrollment_photo": ("ref.jpg", face_bytes, "image/jpeg")},
        ).json()
    code_1 = stu["issued_access_code"]

    with patch("app.routers.session.load_identity_config", return_value=id_cfg), patch(
        "app.routers.session.load_monitor_config", return_value=mon_cfg
    ):
        s1 = client.post(
            "/session/start",
            data={"student_id": "22ONCE01", "access_code": code_1},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert s1.status_code == 200
        sid_1 = s1.json()["session_id"]
        tok_1 = s1.json()["session_token"]
        assert s1.json()["attempt_number"] == 1

        # End attempt 1 -> code 1 stays permanently used and never works again
        assert client.post(f"/session/{sid_1}/end", headers={"X-Session-Token": tok_1}).status_code == 200
        reuse = client.post(
            "/session/start",
            data={"student_id": "22ONCE01", "access_code": code_1},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert reuse.status_code == 409
        assert "already been used" in reuse.json()["detail"]["message"]

        # Verify reuse_attempt incident logged and visible to instructor
        rep_1 = client.get(f"/session/{sid_1}/report").json()
        assert any(i["type"] == "reuse_attempt" for i in rep_1["incidents"])

        # Reason is required for Grant re-access
        assert client.post("/api/students/22ONCE01/grant-reaccess", json={"reason": "   "}).status_code == 422

        # Grant re-access creates Attempt 2 with new code while keeping Attempt 1
        grant = client.post(
            "/api/students/22ONCE01/grant-reaccess",
            json={"reason": "Mic dropped mid-viva", "access_code": "RETRY222"},
        )
        assert grant.status_code == 200
        g_body = grant.json()
        assert g_body["current_attempt_number"] == 2
        assert g_body["issued_access_code"] == "RETRY222"

        # Old code cannot start Attempt 2; Attempt 2 code starts Attempt 2 cleanly
        assert (
            client.post(
                "/session/start",
                data={"student_id": "22ONCE01", "access_code": code_1},
                files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
            ).status_code
            == 403
        )
        s2 = client.post(
            "/session/start",
            data={"student_id": "22ONCE01", "access_code": "RETRY222"},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert s2.status_code == 200
        assert s2.json()["attempt_number"] == 2
        sid_2 = s2.json()["session_id"]
        assert sid_2 != sid_1
        client.post(f"/session/{sid_2}/end", headers={"X-Session-Token": s2.json()["session_token"]})

        # Max attempts (2) enforced on 3rd grant attempt
        cap = client.post("/api/students/22ONCE01/grant-reaccess", json={"reason": "3rd attempt?"})
        assert cap.status_code == 409
        assert cap.json()["detail"]["code"] == "max_attempts_reached"

    db = SessionMaker()
    try:
        all_sessions = db.query(SessionModel).filter(SessionModel.student_id == "22ONCE01").order_by(SessionModel.attempt_number.asc()).all()
        assert [s.attempt_number for s in all_sessions] == [1, 2]
    finally:
        db.close()


def test_face_mismatch_preserves_code_logs_photo_and_locks_after_3_failures(
    assign_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Mismatch does not start or consume code, logs identity_mismatch photo, locks on 3rd failure."""
    client, SessionMaker, id_cfg, mon_cfg = assign_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with patch("app.routers.students.load_identity_config", return_value=id_cfg):
        stu = client.post(
            "/api/students",
            data={"student_id": "22LOCK01", "name": "Lock Candidate", "question_set_id": "dbms-quick"},
            files={"enrollment_photo": ("ref.jpg", face_bytes, "image/jpeg")},
        ).json()
    code = stu["issued_access_code"]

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
                data={"student_id": "22LOCK01", "access_code": code},
                files={"frame": (f"bad{attempt}.jpg", face_bytes, "image/jpeg")},
            )
            assert r.status_code == 403
            d = r.json()["detail"]
            assert d["message"] == "Face does not match the registered photo"
            assert d["failed_face_attempts"] == attempt
            assert d["face_locked"] is False

        # 3rd mismatch locks student entry
        r3 = client.post(
            "/session/start",
            data={"student_id": "22LOCK01", "access_code": code},
            files={"frame": ("bad3.jpg", face_bytes, "image/jpeg")},
        )
        assert r3.status_code == 403
        assert r3.json()["detail"]["face_locked"] is True

    # While locked, even matching face cannot start (423 Locked)
    with patch("app.routers.session.load_identity_config", return_value=id_cfg):
        locked_start = client.post(
            "/session/start",
            data={"student_id": "22LOCK01", "access_code": code},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert locked_start.status_code == 423

    # Code was NEVER consumed; 3 identity_mismatch incidents with saved frames exist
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

    # Instructor sees face_locked badge and unlocks -> candidate can now start with same unconsumed code!
    stus = {s["student_id"]: s for s in client.get("/api/students").json()}
    assert stus["22LOCK01"]["face_locked"] is True
    assert stus["22LOCK01"]["code_status"] == "unused"

    assert client.post("/api/students/22LOCK01/unlock").status_code == 200
    with patch("app.routers.session.load_identity_config", return_value=id_cfg):
        ok = client.post(
            "/session/start",
            data={"student_id": "22LOCK01", "access_code": code},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert ok.status_code == 200


def test_tamper_attempt_and_fixed_paper_order(
    assign_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Browser overrides for name/question_set/other code are ignored and logged as tamper_attempt; skip returns 409."""
    client, SessionMaker, id_cfg, mon_cfg = assign_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with patch("app.routers.students.load_identity_config", return_value=id_cfg):
        s_a = client.post(
            "/api/students",
            data={"student_id": "22TAMP-A", "name": "Real A", "question_set_id": "dbms-set-1"},
            files={"enrollment_photo": ("a.jpg", face_bytes, "image/jpeg")},
        ).json()
        s_b = client.post(
            "/api/students",
            data={"student_id": "22TAMP-B", "name": "Real B", "question_set_id": "dbms-quick"},
            files={"enrollment_photo": ("b.jpg", face_bytes, "image/jpeg")},
        ).json()

    with patch("app.routers.session.load_identity_config", return_value=id_cfg), patch(
        "app.routers.session.load_monitor_config", return_value=mon_cfg
    ):
        # Cross-student access code substitution refused & logged as tamper_attempt
        cross = client.post(
            "/session/start",
            data={"student_id": "22TAMP-A", "access_code": s_b["issued_access_code"]},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
        assert cross.status_code == 403

        # Spoofed name/question_set_id ignored, assigned values used, tamper_attempt logged
        start = client.post(
            "/session/start",
            data={
                "student_id": "22TAMP-A",
                "access_code": s_a["issued_access_code"],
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

        # Fixed paper order rejects skipping to DBMS-03
        skip = client.post(
            f"/session/{body['session_id']}/answer",
            headers={"X-Session-Token": body["session_token"]},
            json={"question_id": "DBMS-03", "transcript": "Skip.", "duration_seconds": 5.0},
        )
        assert skip.status_code == 409

    db = SessionMaker()
    try:
        all_tampers = db.query(Incident).filter(Incident.student_id == "22TAMP-A", Incident.type == "tamper_attempt").all()
        assert len(all_tampers) == 2
    finally:
        db.close()

    shuf_a = [q["q_id"] for q in load_questions_for_set("dbms-core", shuffle=True, seed="seed-1")]
    shuf_b = [q["q_id"] for q in load_questions_for_set("dbms-core", shuffle=True, seed="seed-1")]
    assert shuf_a == shuf_b
