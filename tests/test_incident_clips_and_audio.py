"""Tests for 5s incident ring buffer, animated WebP clips, answer WAV audio, UI playback, and purge."""

from __future__ import annotations

import io
import os
import time
import wave
from collections.abc import Generator
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.flow import reset_flow_state
from app.identity import IdentityConfig
from app.main import create_app
from app.models import Answer, Incident
from app.monitor import MonitorConfig, get_ring_buffer_stats, process_frame_with_details, reset_session_state
from scripts.purge_incidents import purge_old_incident_photos
from tests.conftest import login_instructor, seed_fixture_question_bank, start_assigned_session

ASSETS_DIR = Path("tests/fixtures/assets")


@pytest.fixture()
def media_client(
    tmp_path: Path,
) -> Generator[tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig], None, None]:
    """Isolated TestClient with temp DB, uploads, and incidents dir."""
    reset_session_state()
    reset_flow_state()
    db_file = tmp_path / "test_media.db"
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


def _make_sample_wav_bytes(duration_sec: float = 1.0) -> bytes:
    sr = 16000
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(tone.tobytes())
    return buf.getvalue()


def test_ring_buffer_pre_and_post_incident_webp_clip_and_footprint(
    media_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """5s ring buffer captures 3s before + 2s after an incident as animated WebP and bounds memory."""
    _, SessionMaker, _, mon_cfg = media_client
    normal_base = cv2.imread(str(ASSETS_DIR / "normal_face.jpg"))
    two_faces_path = ASSETS_DIR / "two_faces.jpg"
    assert normal_base is not None
    sid = "sess-ring-1"

    with SessionMaker() as db:
        # Feed 11 slightly varied webcam frames across t=0.0 .. t=3.0 (spaced 0.3s)
        for step in range(11):
            frame = normal_base.copy()
            cv2.putText(frame, f"f={step}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            t_s = round(step * 0.3, 2)
            flags, _ = process_frame_with_details(sid, frame, timestamp_s=t_s, db=db, config=mon_cfg)
            assert flags == []

        stats_pre = get_ring_buffer_stats(sid)
        assert stats_pre["frame_count"] == 11
        assert stats_pre["memory_bytes"] > 0

        # Trigger multiple_faces incident at t=3.3 (pre-window 0.3..3.3 -> >= 8 frames)
        flags_inc, _ = process_frame_with_details(sid, two_faces_path, timestamp_s=3.3, db=db, config=mon_cfg)
        assert len(flags_inc) == 1
        clip_path = Path(flags_inc[0]["clip_path"])
        assert clip_path.is_file()
        with Image.open(clip_path) as im_pre:
            frames_at_trigger = getattr(im_pre, "n_frames", 1)
            assert frames_at_trigger >= 8

        # Feed +2s of post-incident frames (t=3.6 .. t=5.4) -> clip extends to include post-incident frames
        for step in range(12, 19):
            frame = normal_base.copy()
            cv2.putText(frame, f"f={step}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            process_frame_with_details(sid, frame, timestamp_s=round(step * 0.3, 2), db=db, config=mon_cfg)

        with Image.open(clip_path) as im_post:
            frames_after_post = getattr(im_post, "n_frames", 1)
            assert frames_after_post > frames_at_trigger

        # Advance well past 5s window (t=12.0..18.0) and ensure ring buffer prunes old frames
        for step in range(40, 61):
            frame = normal_base.copy()
            cv2.putText(frame, f"f={step}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            process_frame_with_details(sid, frame, timestamp_s=round(step * 0.3, 2), db=db, config=mon_cfg)
        stats_pruned = get_ring_buffer_stats(sid)
        assert stats_pruned["frame_count"] <= 18
        wav_10s = len(_make_sample_wav_bytes(10.0))
        print(
            f"[MEASURED RING/CLIP FOOTPRINT] frames_in_5s={stats_pruned['frame_count']}, "
            f"ring_ram_kb={stats_pruned['memory_bytes'] / 1024:.1f}KB, "
            f"clip_disk_kb={clip_path.stat().st_size / 1024:.1f}KB, "
            f"clip_frames={frames_after_post}, "
            f"wav_10s_disk_kb={wav_10s / 1024:.1f}KB"
        )


def test_answer_wav_saved_and_served_to_instructor_only_and_purged(
    media_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Answer audio saves WAV in data/incidents, links in report/UI, rejects students, and purges by retention."""
    client, SessionMaker, id_cfg, mon_cfg = media_client
    wav_bytes = _make_sample_wav_bytes(1.2)
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with (
        patch("app.routers.students.load_identity_config", return_value=id_cfg),
        patch("app.routers.session.load_identity_config", return_value=id_cfg),
        patch("app.routers.session.load_monitor_config", return_value=mon_cfg),
        patch("app.routers.dashboard.load_monitor_config", return_value=mon_cfg),
    ):
        started = start_assigned_session(client, "22MED01", "dbms-quick")
        sid = started["session_id"]
        s_headers = {"Authorization": f"Bearer {started['session_token']}"}
        q1 = started["first_question_id"]

        # Browser event also saves clip beside still photo
        ev = client.post(
            f"/session/{sid}/event",
            headers=s_headers,
            data={"type": "tab_switch", "timestamp": datetime.now(timezone.utc).isoformat(), "data": '{"seconds_away": 2.0}'},
            files={"snapshot": ("tab.jpg", face_bytes, "image/jpeg")},
        )
        assert ev.status_code == 200

        # Audio answer saves WAV under incidents dir
        with patch(
            "app.routers.session.transcribe_with_timing",
            return_value={
                "text": "Normalization reduces data redundancy across tables.",
                "duration_seconds": 1.2,
                "words_per_minute": 350.0,
                "speech_timing": {"leading_pause_seconds": 0.1, "segment_count": 1, "wpm_cv": 0.05},
            },
        ):
            ans = client.post(
                f"/session/{sid}/answer",
                headers=s_headers,
                data={"question_id": q1},
                files={"audio": ("ans.wav", wav_bytes, "audio/wav")},
            )
            assert ans.status_code == 200, ans.text

        rep = client.get(f"/session/{sid}/report").json()
        assert rep["per_question"][0]["audio_path"]
        audio_path = Path(rep["per_question"][0]["audio_path"])
        clip_path = Path(rep["incidents"][0]["clip_path"])
        assert audio_path.is_file() and audio_path.suffix == ".wav"
        assert clip_path.is_file() and clip_path.suffix == ".webp"

        # Served via /incidents/{filename} for instructor
        r_aud = client.get(f"/incidents/{audio_path.name}")
        r_clip = client.get(f"/incidents/{clip_path.name}")
        assert r_aud.status_code == 200 and r_aud.headers["content-type"].startswith("audio/wav")
        assert r_clip.status_code == 200 and r_clip.headers["content-type"].startswith("image/webp")

        # HTML report & dashboard contain audio/clip viewers
        rep_html = client.get(f"/session/{sid}/report.html").text
        assert "<audio controls" in rep_html
        assert "Play 5s Clip" in rep_html
        dash_html = client.get("/dashboard").text
        assert "Play 5s Clip" in dash_html and "<audio controls" in dash_html

        # Student token CANNOT access /incidents/{audio} or /incidents/{clip}
        client.cookies.clear()
        assert client.get(f"/incidents/{audio_path.name}", headers=s_headers).status_code == 401
        assert client.get(f"/incidents/{clip_path.name}", headers=s_headers).status_code == 401

        # Age files beyond 30 days and run purge_old_incident_photos
        old_ts = time.time() - (45 * 86400)
        os.utime(audio_path, (old_ts, old_ts))
        os.utime(clip_path, (old_ts, old_ts))
        with SessionMaker() as db:
            purged = purge_old_incident_photos(incidents_dir=Path(mon_cfg.incidents_dir), retention_days=30, db=db)
            assert audio_path.name in purged["deleted"]
            assert clip_path.name in purged["deleted"]
            assert not audio_path.exists()
            assert not clip_path.exists()
            assert db.query(Incident).filter(Incident.session_id == sid).one().clip_path is None
            assert db.query(Answer).filter(Answer.session_id == sid).one().audio_path is None
