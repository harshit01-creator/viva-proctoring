"""Tests for Part 2: Instructor student assignments, CSV import, access codes, tamper logging, and fixed papers."""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.flow import load_questions_for_set, reset_flow_state
from app.identity import IdentityConfig
from app.main import create_app
from app.monitor import MonitorConfig, reset_session_state
from tests.conftest import login_instructor

ASSETS_DIR = Path("tests/assets")


@pytest.fixture()
def assign_client(
    tmp_path: Path,
) -> Generator[tuple[TestClient, IdentityConfig, MonitorConfig], None, None]:
    """Isolated TestClient for assignment, access-code, and tamper-detection tests."""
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
        yield client, id_cfg, mon_cfg
    reset_session_state()
    reset_flow_state()


def test_student_crud_csv_import_and_assignment_locked_after_start(
    assign_client: tuple[TestClient, IdentityConfig, MonitorConfig],
) -> None:
    """Instructor can add/edit/delete/import students before start; ID/name/set lock once session starts."""
    client, id_cfg, _ = assign_client

    page = client.get("/dashboard/students")
    assert page.status_code == 200
    assert "Print Access Codes" in page.text
    assert "Bulk Import CSV" in page.text

    # 1. Create student with unique ID
    with patch("app.routers.students.load_identity_config", return_value=id_cfg):
        create_resp = client.post(
            "/api/students",
            json={"student_id": "22CS100", "name": "Priya Menon", "question_set_id": "dbms-set-1"},
        )
    assert create_resp.status_code == 201
    stu = create_resp.json()
    assert stu["student_id"] == "22CS100"
    assert 6 <= len(stu["access_code"]) <= 8
    assert stu["locked"] is False

    # Duplicate student_id rejected
    dup_resp = client.post(
        "/api/students",
        json={"student_id": "22CS100", "name": "Duplicate", "question_set_id": "dbms-quick"},
    )
    assert dup_resp.status_code == 409

    # Edit allowed before start
    edit_resp = client.put(
        "/api/students/22CS100",
        json={"name": "Priya K Menon", "question_set_id": "dbms-quick"},
    )
    assert edit_resp.status_code == 200
    assert edit_resp.json()["name"] == "Priya K Menon"
    assert edit_resp.json()["question_set_id"] == "dbms-quick"

    # CSV bulk import creates new students and updates unlocked ones
    csv_payload = "student_id,name,question_set_id\n22CS201,Ravi Kumar,dbms-core\n22CS202,Meena S,dbms-quick\n"
    imp_resp = client.post(
        "/api/students/import",
        files={"file": ("roster.csv", csv_payload.encode("utf-8"), "text/csv")},
    )
    assert imp_resp.status_code == 200
    assert imp_resp.json()["created"] == 2

    # Delete allowed before session start
    del_resp = client.delete("/api/students/22CS202")
    assert del_resp.status_code == 200

    # Start session for 22CS100 -> assignment locks
    start_resp = client.post("/session/start", json={"access_code": stu["access_code"]})
    assert start_resp.status_code == 200

    locked_edit = client.put(
        "/api/students/22CS100",
        json={"name": "Changed Name", "question_set_id": "dbms"},
    )
    assert locked_edit.status_code == 409
    assert locked_edit.json()["detail"]["code"] == "assignment_locked"

    locked_del = client.delete("/api/students/22CS100")
    assert locked_del.status_code == 409

    rows = {r["student_id"]: r for r in client.get("/api/students").json()}
    assert rows["22CS100"]["locked"] is True


def test_access_code_lifecycle_valid_used_expired_and_regenerated(
    assign_client: tuple[TestClient, IdentityConfig, MonitorConfig],
) -> None:
    """Validate 404 unknown, 409 used, 410 expired (window & ended session), and code regeneration."""
    client, _, _ = assign_client
    now = datetime.now(timezone.utc)

    # Unknown code -> 404
    assert client.get("/session/code/BADCODE1").status_code == 404
    assert client.post("/session/start", json={"access_code": "BADCODE1"}).status_code == 404

    # Expired window -> 410
    exp_stu = client.post(
        "/api/students",
        json={
            "student_id": "22EXP01",
            "name": "Expired Student",
            "question_set_id": "dbms-quick",
            "window_start": (now - timedelta(hours=2)).isoformat(),
            "window_end": (now - timedelta(minutes=5)).isoformat(),
        },
    ).json()
    assert client.get(f"/session/code/{exp_stu['access_code']}").status_code == 410
    assert client.post("/session/start", json={"access_code": exp_stu["access_code"]}).status_code == 410

    # Valid code lookup -> 200 read-only metadata, start -> 200, reuse while active -> 409
    valid_stu = client.post(
        "/api/students",
        json={
            "student_id": "22VAL01",
            "name": "Valid Student",
            "question_set_id": "dbms-quick",
            "window_start": (now - timedelta(minutes=10)).isoformat(),
            "window_end": (now + timedelta(hours=1)).isoformat(),
        },
    ).json()
    code_1 = valid_stu["access_code"]

    lookup = client.get(f"/session/code/{code_1}")
    assert lookup.status_code == 200
    assert lookup.json()["student_id"] == "22VAL01"
    assert lookup.json()["name"] == "Valid Student"
    assert lookup.json()["question_set_id"] == "dbms-quick"

    s1 = client.post("/session/start", json={"access_code": code_1})
    assert s1.status_code == 200
    sid = s1.json()["session_id"]

    # Reuse while active -> 409
    assert client.post("/session/start", json={"access_code": code_1}).status_code == 409

    # Regenerate blocked while active -> 409
    assert client.post("/api/students/22VAL01/regenerate-code").status_code == 409

    # End session -> code expired -> 410
    client.post(f"/session/{sid}/end")
    assert client.post("/session/start", json={"access_code": code_1}).status_code == 410

    # Regenerate after end issues new unused code; old code becomes 404, new code becomes 200
    regen = client.post("/api/students/22VAL01/regenerate-code")
    assert regen.status_code == 200
    code_2 = regen.json()["access_code"]
    assert code_2 != code_1
    assert client.post("/session/start", json={"access_code": code_1}).status_code == 404
    assert client.post("/session/start", json={"access_code": code_2}).status_code == 200


def test_tampered_student_id_or_question_set_ignored_and_logged(
    assign_client: tuple[TestClient, IdentityConfig, MonitorConfig],
) -> None:
    """Browser overrides for student_id/question_set_id are ignored and recorded as tamper_attempt."""
    client, id_cfg, mon_cfg = assign_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with patch("app.routers.students.load_identity_config", return_value=id_cfg):
        stu = client.post(
            "/api/students",
            data={
                "student_id": "22REAL01",
                "name": "Real Assigned Student",
                "question_set_id": "dbms-quick",
            },
            files={"enrollment_photo": ("real.jpg", face_bytes, "image/jpeg")},
        ).json()

    with patch("app.routers.session.load_identity_config", return_value=id_cfg), patch(
        "app.routers.session.load_monitor_config", return_value=mon_cfg
    ):
        start_resp = client.post(
            "/session/start",
            data={
                "access_code": stu["access_code"],
                "student_id": "SPOOFED-999",
                "name": "Fake Name",
                "question_set_id": "dbms",
            },
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )

    assert start_resp.status_code == 200
    body = start_resp.json()
    assert body["student_id"] == "22REAL01"
    assert body["student_name"] == "Real Assigned Student"
    assert body["question_set_id"] == "dbms-quick"

    rep = client.get(f"/session/{body['session_id']}/report").json()
    assert rep["student"]["id"] == "22REAL01"
    assert rep["student"]["name"] == "Real Assigned Student"
    tamper_incidents = [inc for inc in rep["incidents"] if inc["type"] == "tamper_attempt"]
    assert len(tamper_incidents) == 1
    assert tamper_incidents[0]["data"]["student_id"]["sent"] == "SPOOFED-999"
    assert tamper_incidents[0]["data"]["question_set_id"]["sent"] == "dbms"
    assert Path(tamper_incidents[0]["frame_path"]).is_file()


def test_fixed_paper_order_rejects_skip_and_seeded_shuffle_is_stable(
    assign_client: tuple[TestClient, IdentityConfig, MonitorConfig],
) -> None:
    """Out-of-order question submission is rejected with 409; optional seeded shuffle is repeatable."""
    client, _, _ = assign_client
    stu = client.post(
        "/api/students",
        json={"student_id": "22ORD01", "name": "Order Student", "question_set_id": "dbms-set-1"},
    ).json()

    sid = client.post("/session/start", json={"access_code": stu["access_code"]}).json()["session_id"]

    # Trying to jump directly to DBMS-03 when DBMS-01 is expected must fail with 409.
    skip_resp = client.post(
        f"/session/{sid}/answer",
        json={"question_id": "DBMS-03", "transcript": "Skipping ahead.", "duration_seconds": 6.0},
    )
    assert skip_resp.status_code == 409
    assert skip_resp.json()["detail"]["code"] == "wrong_question_order"

    # Seeded shuffle unit check: same seed gives identical order, default off preserves set order.
    unshuffled = [q["q_id"] for q in load_questions_for_set("dbms-core", shuffle=False)]
    assert unshuffled == ["DBMS-01", "DBMS-02", "DBMS-03", "DBMS-04", "DBMS-05"]
    shuf_a = [q["q_id"] for q in load_questions_for_set("dbms-core", shuffle=True, seed="sess-seed-1")]
    shuf_b = [q["q_id"] for q in load_questions_for_set("dbms-core", shuffle=True, seed="sess-seed-1")]
    assert shuf_a == shuf_b
    assert set(shuf_a) == set(unshuffled)
