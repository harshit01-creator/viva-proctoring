"""Tests for Part 1: hard deletion of locked students, active-session block, audit logs, and bulk delete."""

from __future__ import annotations

from collections.abc import Generator
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.flow import reset_flow_state
from app.identity import IdentityConfig
from app.main import create_app
from app.models import (
    Answer,
    AttemptGrant,
    DeletionAuditLog,
    Incident,
    Session as VivaSession,
    Student,
)
from app.monitor import MonitorConfig, reset_session_state
from app.report import ReportConfig
from tests.conftest import ASSETS_DIR, login_instructor, seed_fixture_question_bank, student_post_start


@pytest.fixture()
def del_client(
    tmp_path: Path,
) -> Generator[tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig], None, None]:
    """Isolated TestClient with dedicated uploads and incidents folders."""
    reset_session_state()
    reset_flow_state()
    db_file = tmp_path / "test_delete.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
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
    risk_cfg = ReportConfig(max_violations=2, warn_at=1, contract_mode=True)
    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    with patch("app.routers.students.load_identity_config", return_value=id_cfg), patch(
        "app.routers.students.load_monitor_config", return_value=mon_cfg
    ), patch("app.routers.session.load_identity_config", return_value=id_cfg), patch(
        "app.routers.session.load_monitor_config", return_value=mon_cfg
    ), patch("app.routers.session.load_report_config", return_value=risk_cfg), patch(
        "app.report.load_report_config", return_value=risk_cfg
    ), patch(
        "app.routers.dashboard.load_report_config", return_value=risk_cfg
    ), TestClient(test_app) as client:
        login_instructor(client)
        yield client, TestingSessionLocal, id_cfg, mon_cfg
    reset_session_state()
    reset_flow_state()


def test_delete_locked_student_blocked_while_active_then_hard_deleted_with_audit(
    del_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Active session blocks delete (409) until ended; terminated locked student hard-deletes files/rows + PII-free audit."""
    client, SessionLocalTest, id_cfg, mon_cfg = del_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()
    wav_bytes = (ASSETS_DIR / "sample_answer.wav").read_bytes()

    # Check UI hooks on students, student detail, and tools pages.
    for url, needle in (
        ("/dashboard/students", "Delete selected students"),
        ("/dashboard/students", "Download report first:"),
        ("/dashboard/student/DEL-001", "Delete student"),
        ("/dashboard/tools", "Student Deletion Audit Log"),
    ):
        assert needle in client.get(url).text

    # 1. Create student with private name that must NEVER appear in audit log.
    secret_name = "Confidential Candidate Name"
    r_create = client.post(
        "/api/students",
        data={"student_id": "DEL-001", "name": secret_name, "question_set_id": "dbms-quick"},
        files={"enrollment_photo": ("enroll.jpg", face_bytes, "image/jpeg")},
    )
    assert r_create.status_code == 201
    enroll_path = Path(r_create.json()["enrollment_photo_path"])
    assert enroll_path.is_file()

    # 2. Start session -> while in progress, delete is blocked with clear message.
    s_start = student_post_start(
        client,
        "DEL-001",
        data={"student_id": "DEL-001"},
        files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
    ).json()
    sid = s_start["session_id"]
    stu_hdr = {"X-Session-Token": s_start["session_token"]}

    # Unauthenticated and student-token delete calls are refused with 401.
    anon = TestClient(client.app)
    assert anon.delete("/api/students/DEL-001?confirm_student_id=DEL-001").status_code == 401
    assert (
        anon.delete(
            "/api/students/DEL-001?confirm_student_id=DEL-001",
            headers=stu_hdr,
        ).status_code
        == 401
    )
    assert anon.post("/api/students/DEL-001/end-active-session", headers=stu_hdr).status_code == 401

    # Instructor delete blocked while session active.
    summ_active = client.get("/api/students/DEL-001/delete-summary").json()
    assert summ_active["can_delete"] is False
    assert summ_active["active_session_id"] == sid

    blocked_del = client.request(
        "DELETE",
        "/api/students/DEL-001",
        json={"confirm_student_id": "DEL-001"},
    )
    assert blocked_del.status_code == 409
    assert blocked_del.json()["detail"]["message"] == "Session in progress. End it first."

    # 3. Submit an audio answer + 2 browser events with snapshots -> triggers terminated_violations (lock!).
    r_ans = client.post(
        f"/session/{sid}/answer",
        headers=stu_hdr,
        data={"question_id": "DBMS-01"},
        files={"audio": ("ans.wav", wav_bytes, "audio/wav")},
    )
    assert r_ans.status_code == 200

    for idx, ev_type in enumerate(("tab_switch", "fullscreen_exit")):
        client.post(
            f"/session/{sid}/event",
            headers=stu_hdr,
            data={"type": ev_type, "timestamp": f"2026-12-20T22:30:0{idx}Z", "data": json.dumps({"seconds_away": 2.0})},
            files={"snapshot": (f"snap{idx}.jpg", face_bytes, "image/jpeg")},
        )

    # Confirm terminated_violations lock state and presence of files on disk.
    stu_row = next(s for s in client.get("/api/students").json() if s["student_id"] == "DEL-001")
    assert stu_row["locked"] is True
    assert stu_row["session_status"] == "terminated_violations"

    summ_locked = client.get("/api/students/DEL-001/delete-summary").json()
    assert summ_locked["can_delete"] is True
    assert summ_locked["sessions_count"] == 1
    assert summ_locked["incidents_count"] == 2
    assert summ_locked["files_count"] >= 4  # enrollment photo + answer audio + 2 incident snapshots (+ any clips)

    # "Download report first" links work (CSV + HTML).
    assert client.get(summ_locked["csv_report_url"]).status_code == 200
    assert client.get(summ_locked["html_report_url"]).status_code == 200

    with SessionLocalTest() as db:
        inc_paths = [
            Path(p)
            for row in db.query(Incident).filter(Incident.session_id == sid).all()
            for p in (row.frame_path, getattr(row, "clip_path", None))
            if p
        ]
        aud_paths = [
            Path(a.audio_path)
            for a in db.query(Answer).filter(Answer.session_id == sid).all()
            if getattr(a, "audio_path", None)
        ]
    assert len(inc_paths) >= 2 and all(p.is_file() for p in inc_paths)
    assert len(aud_paths) == 1 and aud_paths[0].is_file()

    # 4. Typed-ID confirmation mismatch returns 422 and leaves student untouched.
    bad_confirm = client.request(
        "DELETE",
        "/api/students/DEL-001",
        json={"confirm_student_id": "WRONG-ID"},
    )
    assert bad_confirm.status_code == 422
    assert any(s["student_id"] == "DEL-001" for s in client.get("/api/students").json())

    # 5. Exact typed-ID deletes locked student cleanly, removing ALL files & DB rows and writing PII-free audit.
    ok_del = client.request(
        "DELETE",
        "/api/students/DEL-001",
        json={"confirm_student_id": "DEL-001"},
    )
    assert ok_del.status_code == 200, ok_del.text
    d_body = ok_del.json()
    assert d_body["status"] == "deleted"
    assert d_body["sessions_deleted"] == 1
    assert d_body["incidents_deleted"] == 2
    assert d_body["files_deleted"] >= 4
    assert "violation" in (d_body["termination_reason"] or "").lower()

    # Verify files on disk are completely removed.
    assert not enroll_path.exists()
    for p in inc_paths + aud_paths:
        assert not p.exists()
    inc_remaining = [p for p in Path(mon_cfg.incidents_dir).glob("*") if p.name != ".gitkeep"]
    up_remaining = [p for p in Path(id_cfg.uploads_dir).glob("*") if p.name != ".gitkeep"]
    assert inc_remaining == []
    assert up_remaining == []

    # Verify DB rows are completely removed.
    with SessionLocalTest() as db:
        assert db.get(Student, "DEL-001") is None
        assert db.query(VivaSession).filter(VivaSession.student_id == "DEL-001").count() == 0
        assert db.query(Answer).filter(Answer.session_id == sid).count() == 0
        assert db.query(Incident).filter((Incident.session_id == sid) | (Incident.student_id == "DEL-001")).count() == 0
        assert db.query(AttemptGrant).filter(AttemptGrant.student_id == "DEL-001").count() == 0
        audits = db.query(DeletionAuditLog).all()
        assert len(audits) == 1

    # Verify audit API contains metadata only and zero PII.
    audit_list = client.get("/api/audit/deletions").json()
    assert len(audit_list) == 1
    entry = audit_list[0]
    assert entry["student_id"] == "DEL-001"
    assert entry["instructor"] == "instructor"
    assert entry["sessions_deleted"] == 1
    assert entry["incidents_deleted"] == 2
    assert entry["files_deleted"] >= 4
    assert entry["timestamp"]
    serialized = json.dumps(entry)
    assert secret_name not in serialized
    assert "DBMS" not in serialized
    assert "enroll" not in serialized

    # 6. Same student ID can be added again cleanly as a brand-new student.
    r_readd = client.post(
        "/api/students",
        data={"student_id": "DEL-001", "name": "Re-added Student", "question_set_id": "dbms-quick"},
        files={"enrollment_photo": ("enroll2.jpg", face_bytes, "image/jpeg")},
    )
    assert r_readd.status_code == 201
    assert r_readd.json()["current_attempt_number"] == 1
    assert r_readd.json()["locked"] is False


def test_instructor_end_active_session_and_bulk_delete(
    del_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Instructor can end an active session via /end-active-session and bulk-delete multiple locked students."""
    client, SessionLocalTest, id_cfg, mon_cfg = del_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    for sid in ("BULK-1", "BULK-2"):
        assert client.post(
            "/api/students",
            data={"student_id": sid, "name": f"Student {sid}", "question_set_id": "dbms-quick"},
            files={"enrollment_photo": (f"{sid}.jpg", face_bytes, "image/jpeg")},
        ).status_code == 201

    # Start active sessions for both; grant re-access after ending BULK-1 to verify AttemptGrant cleanup too.
    s1 = student_post_start(client, "BULK-1", data={"student_id": "BULK-1"}, files={"frame": ("1.jpg", face_bytes, "image/jpeg")}).json()
    s2 = student_post_start(client, "BULK-2", data={"student_id": "BULK-2"}, files={"frame": ("2.jpg", face_bytes, "image/jpeg")}).json()
    client.post(f"/session/{s1['session_id']}/end", headers={"X-Session-Token": s1["session_token"]})
    client.post("/api/students/BULK-1/grant-reaccess", json={"reason": "Retry check"})

    # Wrong bulk confirmation -> 422.
    assert (
        client.post(
            "/api/students/bulk-delete",
            json={"student_ids": ["BULK-1", "BULK-2"], "confirm_text": "BULK-1"},
        ).status_code
        == 422
    )

    # BULK-2 is still active -> bulk delete refuses atomically and does NOT delete BULK-1 either.
    r_conflict = client.post(
        "/api/students/bulk-delete",
        json={"student_ids": ["BULK-1", "BULK-2"], "confirm_text": "BULK-1, BULK-2"},
    )
    assert r_conflict.status_code == 409
    assert r_conflict.json()["detail"]["message"] == "Session in progress. End it first."
    with SessionLocalTest() as db:
        assert db.get(Student, "BULK-1") is not None
        assert db.get(Student, "BULK-2") is not None

    # Instructor ends BULK-2's active session, then bulk delete removes both cleanly.
    r_end = client.post("/api/students/BULK-2/end-active-session")
    assert r_end.status_code == 200
    assert r_end.json()["session_id"] == s2["session_id"]

    r_bulk = client.post(
        "/api/students/bulk-delete",
        json={"student_ids": ["BULK-1", "BULK-2"], "confirm_text": "BULK-2 BULK-1"},
    )
    assert r_bulk.status_code == 200, r_bulk.text
    b = r_bulk.json()
    assert b["deleted_count"] == 2
    assert b["sessions_deleted"] == 2
    assert b["files_deleted"] >= 2

    with SessionLocalTest() as db:
        assert db.query(Student).count() == 0
        assert db.query(VivaSession).count() == 0
        assert db.query(AttemptGrant).count() == 0
        assert db.query(DeletionAuditLog).count() == 2

    assert [p for p in Path(mon_cfg.incidents_dir).glob("*") if p.name != ".gitkeep"] == []
    assert [p for p in Path(id_cfg.uploads_dir).glob("*") if p.name != ".gitkeep"] == []
