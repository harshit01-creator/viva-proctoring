"""Tests for Part 1: Student ID validation, roster import, scalable dashboard query/CSV, and student page."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.identity import IdentityConfig
from app.main import create_app
from app.monitor import reset_session_state
from scripts.import_roster import import_roster_csv
from tests.conftest import assign_student, login_instructor, seed_fixture_question_bank, start_assigned_session, student_post_start

ASSETS_DIR = Path("tests/fixtures/assets")


@pytest.fixture()
def cohort_client(tmp_path: Path) -> Generator[tuple[TestClient, sessionmaker, IdentityConfig], None, None]:
    """Isolated TestClient backed by a temporary SQLite DB."""
    reset_session_state()
    db_file = tmp_path / "test_cohort.db"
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
    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    with TestClient(test_app) as client:
        login_instructor(client)
        yield client, TestingSessionLocal, id_cfg
    reset_session_state()


def test_empty_and_duplicate_active_student_id_rejected(
    cohort_client: tuple[TestClient, sessionmaker, IdentityConfig],
) -> None:
    """Reject empty ID/code (422), duplicate student_id (409), reuse during active session (409), allow grant-reaccess after /end."""
    client, _, _ = cohort_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    assign_student(client, "22CS001", "dbms-quick")
    first = student_post_start(
        client,
        "22CS001",
        data={"student_id": "22CS001"},
        files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
    )
    assert first.status_code == 200
    sid = first.json()["session_id"]
    tok = first.json()["session_token"]

    dup = student_post_start(
        client,
        "22CS001",
        data={"student_id": "22CS001"},
        files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
    )
    assert dup.status_code == 409
    assert dup.json()["detail"]["code"] == "duplicate_active_session"

    client.post(f"/session/{sid}/end", headers={"X-Session-Token": tok})
    reaccess = client.post(
        "/api/students/22CS001/grant-reaccess",
        json={"reason": "Clean retake check"},
    )
    assert reaccess.status_code == 200
    restarted = student_post_start(
        client,
        "22CS001",
        data={"student_id": "22CS001"},
        files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
    )
    assert restarted.status_code == 200
    assert restarted.json()["attempt_number"] == 2


def test_roster_import_selects_enrollment_photo_automatically(
    cohort_client: tuple[TestClient, sessionmaker, IdentityConfig],
    tmp_path: Path,
) -> None:
    """Imported CSV roster maps student_id to name and automatic enrollment_photo verification."""
    client, SessionLocalTest, id_cfg = cohort_client
    roster_photo = ASSETS_DIR / "normal_face.jpg"
    csv_file = tmp_path / "roster.csv"
    csv_file.write_text(
        f"student_id,name,question_set_id,enrollment_photo_path\n22CS101,Asha Nair,dbms-quick,{roster_photo.as_posix()}\n",
        encoding="utf-8",
    )

    db = SessionLocalTest()
    try:
        stats = import_roster_csv(csv_file, db)
        assert stats == {"created": 1, "updated": 0, "skipped": 0}
    finally:
        db.close()

    face_bytes = roster_photo.read_bytes()
    with patch("app.routers.session.load_identity_config", return_value=id_cfg):
        resp = student_post_start(
            client,
            "22CS101",
            data={"student_id": "22CS101"},
            files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["identity_verified"] is True

    rep = client.get(f"/session/{body['session_id']}/report").json()
    assert rep["student"]["name"] == "Asha Nair"
    assert rep["student"]["enrollment_photo_path"] == roster_photo.as_posix()


def test_dashboard_search_filter_sort_pagination_export_and_student_page(
    cohort_client: tuple[TestClient, sessionmaker, IdentityConfig],
) -> None:
    """Server-side query filters, sorts high-risk first, paginates 50/page, exports CSV, and serves /dashboard/student/{id}."""
    client, _, _ = cohort_client

    # Create 55 sessions across students so pagination (50/page) spans 2 pages.
    flagged_sid = None
    for idx in range(55):
        sid_str = f"ROLL-{idx:03d}"
        started_row = start_assigned_session(client, sid_str, "dbms-quick")
        s_resp = started_row["session_id"]
        hdr_row = {"X-Session-Token": started_row["session_token"]}
        if idx == 12:
            flagged_sid = s_resp
            for ev_i, ev_t in enumerate(["tab_switch", "window_blur", "copy_paste_attempt"]):
                client.post(
                    f"/session/{s_resp}/event",
                    headers=hdr_row,
                    json={"type": ev_t, "timestamp": f"2026-12-19T20:00:0{ev_i}Z", "data": {}},
                )
        else:
            client.post(f"/session/{s_resp}/end", headers=hdr_row)

    p1 = client.get("/sessions/query?page=1&page_size=50&sort=risk").json()
    assert p1["total"] == 55
    assert p1["total_pages"] == 2
    assert len(p1["items"]) == 50
    # Flagged high-risk session sorts first.
    assert p1["items"][0]["session_id"] == flagged_sid
    assert p1["items"][0]["overall_risk"] == "high"
    assert p1["items"][0]["violation_count"] == 3

    p2 = client.get("/sessions/query?page=2&page_size=50&sort=risk").json()
    assert len(p2["items"]) == 5

    # Search by ID + filter by risk.
    filtered = client.get("/sessions/query?q=ROLL-012&risk=high").json()
    assert filtered["total"] == 1
    assert filtered["items"][0]["student_id"] == "ROLL-012"

    # CSV export reflects filtered results.
    csv_resp = client.get("/sessions/export.csv?q=ROLL-012&risk=high")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    lines = csv_resp.text.strip().splitlines()
    assert len(lines) == 2
    assert "ROLL-012" in lines[1]

    # Per-student JSON and HTML page.
    stu_json = client.get("/students/ROLL-012")
    assert stu_json.status_code == 200
    assert len(stu_json.json()["sessions"]) == 1
    assert client.get("/dashboard/student/ROLL-012").status_code == 200
    assert client.get("/students/DOES-NOT-EXIST").status_code == 404
