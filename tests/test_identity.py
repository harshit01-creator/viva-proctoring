"""Tests for Module 1: offline InsightFace identity verification and session gating."""

from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.identity import IdentityConfig, verify_identity
from app.main import create_app
from tests.conftest import assign_student_code, login_instructor
from app.models import Session as SessionModel


def _make_blank_jpg_bytes(width: int = 240, height: int = 240) -> bytes:
    """Encode a valid blank BGR image as JPEG bytes."""
    img = np.full((height, width, 3), 180, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _fake_face(vec: list[float]) -> SimpleNamespace:
    """Create a minimal InsightFace face object with a normalized embedding."""
    arr = np.asarray(vec, dtype=np.float32)
    arr = arr / np.linalg.norm(arr)
    return SimpleNamespace(normed_embedding=arr)


def test_verify_identity_unreadable_and_no_face(tmp_path: Path) -> None:
    """verify_identity handles missing/corrupt images and real blank no-face images."""
    blank_bytes = _make_blank_jpg_bytes()
    enroll_path = tmp_path / "enroll_blank.jpg"
    enroll_path.write_bytes(blank_bytes)

    missing_res = verify_identity(blank_bytes, tmp_path / "does_not_exist.jpg")
    assert missing_res["verified"] is False
    assert missing_res["reason"] == "unreadable_image"

    corrupt_res = verify_identity(b"not-an-image", enroll_path)
    assert corrupt_res["verified"] is False
    assert corrupt_res["reason"] == "unreadable_image"

    no_face_res = verify_identity(blank_bytes, enroll_path)
    assert no_face_res["verified"] is False
    assert no_face_res["reason"] == "enrollment_no_face"


def test_verify_identity_match_mismatch_and_multiple_faces(tmp_path: Path) -> None:
    """verify_identity validates matching, mismatched, and multi-face frames."""
    enroll_path = tmp_path / "enroll.jpg"
    enroll_path.write_bytes(_make_blank_jpg_bytes())
    frame = np.zeros((240, 240, 3), dtype=np.uint8)

    cfg = IdentityConfig(cosine_distance_threshold=0.55)
    same_vec = [1.0, 0.0, 0.0, 0.0]
    close_vec = [0.95, 0.31, 0.0, 0.0]
    other_vec = [0.0, 1.0, 0.0, 0.0]

    fake_analyzer = SimpleNamespace(
        get=lambda img: [_fake_face(same_vec)]
    )
    with patch("app.identity._get_face_analyzer", return_value=fake_analyzer):
        # Match: enroll same_vec, frame close_vec
        fake_analyzer.get = (
            lambda img: [_fake_face(same_vec)] if img is not frame else [_fake_face(close_vec)]
        )
        res_ok = verify_identity(frame, enroll_path, config=cfg)
        assert res_ok["verified"] is True
        assert res_ok["distance"] <= 0.55
        assert res_ok["threshold"] == 0.55

        # Mismatch: enroll same_vec, frame other_vec
        fake_analyzer.get = (
            lambda img: [_fake_face(same_vec)] if img is not frame else [_fake_face(other_vec)]
        )
        res_diff = verify_identity(frame, enroll_path, config=cfg)
        assert res_diff["verified"] is False
        assert res_diff["distance"] > 0.55

        # Multiple faces in frame
        fake_analyzer.get = (
            lambda img: (
                [_fake_face(same_vec)]
                if img is not frame
                else [_fake_face(same_vec), _fake_face(other_vec)]
            )
        )
        res_multi = verify_identity(frame, enroll_path, config=cfg)
        assert res_multi["verified"] is False
        assert res_multi["reason"] == "multiple_faces"


@pytest.fixture()
def identity_client(tmp_path: Path) -> Generator[tuple[TestClient, sessionmaker], None, None]:
    """Isolated FastAPI TestClient and sessionmaker backed by temporary SQLite DB."""
    db_file = tmp_path / "test_identity.db"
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

    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    with TestClient(test_app) as client:
        login_instructor(client)
        yield client, TestingSessionLocal


def test_session_start_multipart_verified_and_blocked(
    identity_client: tuple[TestClient, sessionmaker],
    tmp_path: Path,
) -> None:
    """POST /session/start verifies multipart photos and blocks session on failure."""
    client, SessionMaker = identity_client
    img_bytes = _make_blank_jpg_bytes()
    cfg = IdentityConfig(uploads_dir=str(tmp_path / "uploads"))

    code1 = assign_student_code(client, "stu-id-1", "dbms")
    code2 = assign_student_code(client, "stu-id-2", "dbms")

    with patch("app.routers.session.load_identity_config", return_value=cfg), patch(
        "app.routers.session.verify_identity",
        return_value={"verified": True, "distance": 0.12, "threshold": 0.60, "reason": "ok"},
    ):
        ok_resp = client.post(
            "/session/start",
            data={"access_code": code1},
            files={
                "enrollment_photo": ("enroll.jpg", img_bytes, "image/jpeg"),
                "frame": ("frame.jpg", img_bytes, "image/jpeg"),
            },
        )
    assert ok_resp.status_code == 200
    ok_body = ok_resp.json()
    assert ok_body["identity_verified"] is True
    assert ok_body["status"] == "active"
    assert ok_body["distance"] == 0.12

    with patch("app.routers.session.load_identity_config", return_value=cfg), patch(
        "app.routers.session.verify_identity",
        return_value={"verified": False, "distance": 0.92, "threshold": 0.60, "reason": "mismatch"},
    ):
        blocked_resp = client.post(
            "/session/start",
            data={"access_code": code2},
            files={
                "enrollment_photo": ("enroll.jpg", img_bytes, "image/jpeg"),
                "frame": ("frame.jpg", img_bytes, "image/jpeg"),
            },
        )
    assert blocked_resp.status_code == 403
    detail = blocked_resp.json()["detail"]
    assert detail["identity_verified"] is False
    assert detail["status"] == "blocked"
    blocked_session_id = detail["session_id"]

    db = SessionMaker()
    try:
        stored = db.get(SessionModel, blocked_session_id)
        assert stored is not None
        assert stored.identity_verified is False
        assert stored.status == "blocked"
    finally:
        db.close()

    # Blocked session rejects subsequent events and answers.
    ev_resp = client.post(
        f"/session/{blocked_session_id}/event",
        json={"type": "test", "timestamp": "2026-12-18T20:00:00Z", "data": {}},
    )
    assert ev_resp.status_code == 403

    ans_resp = client.post(
        f"/session/{blocked_session_id}/answer",
        json={"question_id": "DBMS-01", "transcript": "Normalization reduces redundancy.", "duration_seconds": 5.0},
    )
    assert ans_resp.status_code == 403


def test_real_identity_photos_and_threshold_margin() -> None:
    """Verify real same-person vs different-person identity distances when local assets exist."""
    identity_dir = Path("tests/assets/identity")
    me_1 = identity_dir / "me_1.jpg"
    me_2 = identity_dir / "me_2.jpg"
    other = identity_dir / "other.jpg"
    missing = [p.name for p in (me_1, me_2, other) if not p.is_file() or p.stat().st_size == 0]
    if missing:
        pytest.skip(
            "Local privacy-excluded identity photos missing in tests/assets/identity/: "
            + ", ".join(missing)
        )

    res_same = verify_identity(me_2, me_1)
    res_diff_1 = verify_identity(other, me_1)
    res_diff_2 = verify_identity(other, me_2)

    threshold = res_same["threshold"]
    same_margin = round(threshold - res_same["distance"], 4)
    diff1_margin = round(res_diff_1["distance"] - threshold, 4)
    diff2_margin = round(res_diff_2["distance"] - threshold, 4)

    print("\n=== Real-Photo Identity Verification ===")
    print(
        f"me_1 vs me_2  -> verified={res_same['verified']} "
        f"distance={res_same['distance']:.4f} margin={same_margin:+.4f}"
    )
    print(
        f"me_1 vs other -> verified={res_diff_1['verified']} "
        f"distance={res_diff_1['distance']:.4f} margin={diff1_margin:+.4f}"
    )
    print(
        f"me_2 vs other -> verified={res_diff_2['verified']} "
        f"distance={res_diff_2['distance']:.4f} margin={diff2_margin:+.4f}"
    )

    assert res_same["verified"] is True
    assert res_same["reason"] == "ok"
    assert res_diff_1["verified"] is False
    assert res_diff_1["reason"] == "mismatch"
    assert res_diff_2["verified"] is False
    assert res_diff_2["reason"] == "mismatch"
