"""Tests for Module 7: consolidated JSON/HTML report and full end-to-end viva flow."""

from collections.abc import Generator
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
from app.monitor import MonitorConfig, reset_session_state
from app.report import ReportConfig, compute_overall_risk, render_report_html
from tests.conftest import assign_student_code, login_instructor, seed_fixture_question_bank, start_assigned_session, student_post_start

ASSETS_DIR = Path("tests/fixtures/assets")


def test_compute_overall_risk_thresholds() -> None:
    """Risk classification obeys configurable medium and high incident thresholds."""
    cfg = ReportConfig(medium_risk_min_incidents=1, high_risk_min_incidents=3)
    assert compute_overall_risk(0, cfg) == "low"
    assert compute_overall_risk(1, cfg) == "medium"
    assert compute_overall_risk(2, cfg) == "medium"
    assert compute_overall_risk(3, cfg) == "high"
    assert compute_overall_risk(5, cfg) == "high"


@pytest.fixture()
def e2e_client(tmp_path: Path) -> Generator[tuple[TestClient, IdentityConfig, MonitorConfig], None, None]:
    """Isolated FastAPI TestClient wired with temp SQLite DB, uploads, and incidents dirs."""
    reset_flow_state()
    reset_session_state()
    db_file = tmp_path / "test_e2e.db"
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
        yield client, id_cfg, mon_cfg
    reset_flow_state()
    reset_session_state()


def test_end_to_end_viva_session_report_and_html(
    e2e_client: tuple[TestClient, IdentityConfig, MonitorConfig],
) -> None:
    """E2E: start with photos -> answer 2 questions -> send clean + phone frames -> check report & HTML."""
    client, id_cfg, mon_cfg = e2e_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()
    phone_bytes = (ASSETS_DIR / "phone.jpg").read_bytes()

    # 1. Start session with real InsightFace photo verification by Student ID.
    assign_student_code(client, "stu-e2e-1", "dbms-quick", name="Student stu-e2e-1")
    with patch("app.routers.session.load_identity_config", return_value=id_cfg):
        start_resp = student_post_start(
            client,
            "stu-e2e-1",
            data={"student_id": "stu-e2e-1"},
            files={"frame": ("webcam.jpg", face_bytes, "image/jpeg")},
        )
    assert start_resp.status_code == 200
    start_body = start_resp.json()
    session_id = start_body["session_id"]
    hdr = {"X-Session-Token": start_body["session_token"]}
    assert start_body["identity_verified"] is True
    assert "normalization" in start_body["first_question"].lower()

    # 2. Answer 2 questions by text.
    ans1_resp = client.post(
        f"/session/{session_id}/answer",
        headers=hdr,
        json={
            "question_id": "DBMS-01",
            "transcript": (
                "Normalization reduces data redundancy and organizes data into related tables. "
                "It removes insertion, update, and deletion anomalies using normal forms like 1NF, 2NF, and 3NF."
            ),
            "duration_seconds": 18.0,
        },
    )
    assert ans1_resp.status_code == 200
    ans1 = ans1_resp.json()
    assert ans1["subject_score"] == 5.0
    assert ans1["next_question_id"] == "DBMS-02"
    assert ans1["finished"] is False

    ans2_resp = client.post(
        f"/session/{session_id}/answer",
        headers=hdr,
        json={
            "question_id": "DBMS-02",
            "transcript": (
                "ACID stands for atomicity where all operations succeed or rollback, "
                "consistency preserving valid constraints, "
                "isolation so concurrent transactions do not interfere, "
                "and durability so committed changes survive crashes."
            ),
            "duration_seconds": 22.0,
        },
    )
    assert ans2_resp.status_code == 200
    ans2 = ans2_resp.json()
    assert ans2["subject_score"] == 5.0
    assert ans2["finished"] is True
    assert ans2["next_question"] is None

    # 3. Send frames: clean frame first, then phone frames (2 consecutive detections trigger cell_phone).
    with patch("app.routers.session.load_monitor_config", return_value=mon_cfg):
        clean_frame_resp = client.post(
            f"/session/{session_id}/frame",
            headers=hdr,
            files={"frame": ("normal.jpg", face_bytes, "image/jpeg")},
        )
        assert clean_frame_resp.status_code == 200
        assert clean_frame_resp.json()["flags"] == []

        phone_frame_1 = client.post(
            f"/session/{session_id}/frame",
            headers=hdr,
            files={"frame": ("phone1.jpg", phone_bytes, "image/jpeg")},
        )
        assert phone_frame_1.status_code == 200
        assert "cell_phone" not in [f["type"] for f in phone_frame_1.json()["flags"]]

        phone_frame_2 = client.post(
            f"/session/{session_id}/frame",
            headers=hdr,
            files={"frame": ("phone2.jpg", phone_bytes, "image/jpeg")},
        )
        assert phone_frame_2.status_code == 200
        assert "cell_phone" in [f["type"] for f in phone_frame_2.json()["flags"]]

    # 4. Get consolidated JSON report and assert every field.
    report_resp = client.get(f"/session/{session_id}/report")
    assert report_resp.status_code == 200
    report = report_resp.json()

    assert report["student"]["id"] == "stu-e2e-1"
    assert report["student"]["name"] == "Student stu-e2e-1"
    assert Path(report["student"]["enrollment_photo_path"]).is_file()
    assert report["identity_verified"] is True
    assert report["subject_score_total"] == round(ans1["subject_score"] + ans2["subject_score"], 2)
    expected_comm_avg = round(
        (ans1["communication"]["score_out_of_10"] + ans2["communication"]["score_out_of_10"]) / 2.0,
        2,
    )
    assert report["communication_score_avg"] == expected_comm_avg
    assert report["status"] == "completed"
    assert isinstance(report["duration"], float) and report["duration"] >= 0.0

    assert len(report["per_question"]) == 2
    for pq in report["per_question"]:
        assert isinstance(pq["question"], str) and len(pq["question"]) > 0
        assert isinstance(pq["transcript"], str) and len(pq["transcript"]) > 0
        assert pq["marks"] == 5.0
        assert pq["concepts_covered"] == ["c1", "c2", "c3", "c4"]
        assert pq["concepts_missed"] == []
        assert pq["comm_score"] > 0.0

    assert len(report["incidents"]) >= 1
    phone_incidents = [inc for inc in report["incidents"] if inc["type"] == "cell_phone"]
    assert len(phone_incidents) == 1
    assert phone_incidents[0]["category"] == "unauthorized_object"
    assert "unauthorized_object" in report["grouped_flags"]
    assert phone_incidents[0]["confidence"] >= 0.45
    assert isinstance(phone_incidents[0]["timestamp"], str)
    assert Path(phone_incidents[0]["frame_path"]).is_file()
    assert report["overall_risk"] == "medium"

    # 5. Get HTML version of the report.
    html_resp = client.get(f"/session/{session_id}/report.html")
    assert html_resp.status_code == 200
    assert "text/html" in html_resp.headers["content-type"]
    html_body = html_resp.text
    assert "stu-e2e-1" in html_body
    assert "What is normalization?" in html_body
    assert "unauthorized_object (cell_phone)" in html_body
    assert "MEDIUM" in html_body


def test_render_report_html_escapes_user_content() -> None:
    """render_report_html escapes HTML characters in transcript and student fields."""
    sample = {
        "student": {"id": "stu-<1>", "name": "Alice <script>alert(1)</script>"},
        "identity_verified": True,
        "subject_score_total": 3.0,
        "communication_score_avg": 8.5,
        "per_question": [
            {
                "question": "Q1",
                "transcript": "<b>bold</b>",
                "marks": 3.0,
                "concepts_covered": ["c1"],
                "concepts_missed": ["c2"],
                "comm_score": 8.5,
            }
        ],
        "incidents": [],
        "overall_risk": "low",
        "duration": 12.5,
        "status": "active",
    }
    rendered = render_report_html(sample)
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "&lt;b&gt;bold&lt;/b&gt;" in rendered


def test_unauthorized_object_grouping_for_phone_laptop_and_book(
    e2e_client: tuple[TestClient, IdentityConfig, MonitorConfig],
) -> None:
    """cell_phone, laptop, and book preserve raw type while grouping under unauthorized_object."""
    client, _, _ = e2e_client
    started_grp = start_assigned_session(client, "stu-grp-1", "dbms-quick")
    session_id = started_grp["session_id"]

    for idx, flag_type in enumerate(("cell_phone", "laptop", "book", "gaze_away")):
        ev_resp = client.post(
            f"/session/{session_id}/event",
            headers={"X-Session-Token": started_grp["session_token"]},
            json={
                "type": flag_type,
                "timestamp": f"2026-12-19T15:50:0{idx}Z",
                "data": {"confidence": 0.72},
            },
        )
        assert ev_resp.status_code == 200

    report = client.get(f"/session/{session_id}/report").json()
    assert report["grouped_flags"] == ["unauthorized_object", "gaze_away"]
    assert [(i["type"], i["category"]) for i in report["incidents"]] == [
        ("cell_phone", "unauthorized_object"),
        ("laptop", "unauthorized_object"),
        ("book", "unauthorized_object"),
        ("gaze_away", "gaze_away"),
    ]
    sessions = client.get("/sessions").json()
    assert sessions[0]["grouped_flags"] == ["unauthorized_object", "gaze_away"]
