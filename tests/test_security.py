"""Security basics tests: 404 unknown session, 413 (>10 MB) upload, 415 media type."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.main import create_app
from tests.conftest import (
    ASSETS_DIR,
    assign_student_code,
    login_instructor,
    seed_fixture_question_bank,
    start_assigned_session,
    student_post_start,
)


@pytest.fixture()
def sec_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Isolated FastAPI TestClient backed by a temporary SQLite database."""
    db_file = tmp_path / "test_security.db"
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


def test_unknown_session_ids_return_404(sec_client: TestClient) -> None:
    """All session endpoints reject unknown session IDs with HTTP 404."""
    unknown = "non-existent-session-999"
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    r_event = sec_client.post(
        f"/session/{unknown}/event",
        headers={"X-Session-Token": "dummy-token"},
        json={"type": "gaze_away", "timestamp": "2026-12-19T14:00:00Z", "data": {}},
    )
    r_frame = sec_client.post(
        f"/session/{unknown}/frame",
        headers={"X-Session-Token": "dummy-token"},
        files={"frame": ("face.jpg", face_bytes, "image/jpeg")},
    )
    r_answer = sec_client.post(
        f"/session/{unknown}/answer",
        headers={"X-Session-Token": "dummy-token"},
        json={"question_id": "DBMS-01", "transcript": "test", "duration_seconds": 5.0},
    )
    r_report = sec_client.get(f"/session/{unknown}/report")
    r_html = sec_client.get(f"/session/{unknown}/report.html")

    assert r_event.status_code == 404
    assert r_frame.status_code == 404
    assert r_answer.status_code == 404
    assert r_report.status_code == 404
    assert r_html.status_code == 404


def test_oversized_uploads_return_413(sec_client: TestClient) -> None:
    """Uploads exceeding 10 MB return HTTP 413 on start, frame, and answer endpoints."""
    oversized = b"\x00" * (10 * 1024 * 1024 + 1024)
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    assign_student_code(sec_client, "stu-big", "dbms-quick")
    r_start = student_post_start(
        sec_client,
        "stu-big",
        data={"student_id": "stu-big"},
        files={
            "enrollment_photo": ("big.jpg", oversized, "image/jpeg"),
            "frame": ("face.jpg", face_bytes, "image/jpeg"),
        },
    )
    assert r_start.status_code == 413

    started = start_assigned_session(sec_client, "stu-sec-1", "dbms-quick")
    sid = started["session_id"]
    hdr = {"X-Session-Token": started["session_token"]}

    r_frame = sec_client.post(
        f"/session/{sid}/frame",
        headers=hdr,
        files={"frame": ("big.jpg", oversized, "image/jpeg")},
    )
    assert r_frame.status_code == 413

    r_audio = sec_client.post(
        f"/session/{sid}/answer",
        headers=hdr,
        data={"question_id": "DBMS-01"},
        files={"audio": ("big.wav", oversized, "audio/wav")},
    )
    assert r_audio.status_code == 413


def test_non_image_and_non_audio_uploads_return_415(sec_client: TestClient) -> None:
    """Non-image and non-audio uploads (by MIME, ext, or spoofed bytes) return HTTP 415."""
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()
    txt_bytes = b"this is plain text, not media"

    # Non-image on /session/start
    assign_student_code(sec_client, "stu-mime", "dbms-quick")
    r_start_txt = student_post_start(
        sec_client,
        "stu-mime",
        data={"student_id": "stu-mime"},
        files={
            "enrollment_photo": ("notes.txt", txt_bytes, "text/plain"),
            "frame": ("face.jpg", face_bytes, "image/jpeg"),
        },
    )
    assert r_start_txt.status_code == 415

    # Spoofed .jpg containing plain text
    assign_student_code(sec_client, "stu-spoof", "dbms-quick")
    r_start_spoof = student_post_start(
        sec_client,
        "stu-spoof",
        data={"student_id": "stu-spoof"},
        files={
            "enrollment_photo": ("face.jpg", face_bytes, "image/jpeg"),
            "frame": ("fake.jpg", txt_bytes, "image/jpeg"),
        },
    )
    assert r_start_spoof.status_code == 415

    started2 = start_assigned_session(sec_client, "stu-sec-2", "dbms-quick")
    sid = started2["session_id"]
    hdr2 = {"X-Session-Token": started2["session_token"]}

    # Non-image on /frame
    r_frame_txt = sec_client.post(
        f"/session/{sid}/frame",
        headers=hdr2,
        files={"frame": ("payload.txt", txt_bytes, "text/plain")},
    )
    assert r_frame_txt.status_code == 415

    # Non-audio on /answer
    r_audio_txt = sec_client.post(
        f"/session/{sid}/answer",
        headers=hdr2,
        data={"question_id": "DBMS-01"},
        files={"audio": ("notes.txt", txt_bytes, "text/plain")},
    )
    assert r_audio_txt.status_code == 415

    # Spoofed .wav containing plain text
    r_audio_spoof = sec_client.post(
        f"/session/{sid}/answer",
        headers=hdr2,
        data={"question_id": "DBMS-01"},
        files={"audio": ("fake.wav", txt_bytes, "audio/wav")},
    )
    assert r_audio_spoof.status_code == 415
