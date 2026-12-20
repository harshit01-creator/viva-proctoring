"""Tests for heuristic communication confidence sub-score and STT timing extraction."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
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
from app.monitor import MonitorConfig, reset_session_state
from app.scorer import communication_score
from app.stt import transcribe_with_timing
from tests.conftest import login_instructor, start_assigned_session


def test_confidence_heuristic_distinguishes_confident_vs_hedging_and_pauses() -> None:
    """Hedging words, fillers, long pauses, pace variance, and low word prob lower heuristic confidence."""
    confident_text = (
        "Database normalization eliminates redundant tuples across relations by decomposing "
        "schemas through first, second, and third normal forms."
    )
    confident_timing = {
        "leading_pause_seconds": 0.2,
        "segment_count": 2,
        "wpm_cv": 0.08,
        "long_pause_count": 0,
        "max_pause_seconds": 0.4,
        "mean_word_probability": 0.94,
    }
    res_high = communication_score(confident_text, duration_seconds=9.5, speech_timing=confident_timing)

    hedging_text = (
        "Maybe um I think normalization, uh, like reduces duplicate stuff, I guess, "
        "probably maybe in tables."
    )
    hesitant_timing = {
        "leading_pause_seconds": 3.4,
        "segment_count": 3,
        "wpm_cv": 0.48,
        "long_pause_count": 3,
        "max_pause_seconds": 3.4,
        "mean_word_probability": 0.48,
    }
    res_low = communication_score(hedging_text, duration_seconds=14.0, speech_timing=hesitant_timing)

    assert 0.0 <= res_low["confidence"] <= 10.0
    assert 0.0 <= res_high["confidence"] <= 10.0
    assert res_high["confidence"] > res_low["confidence"] + 2.5
    assert "not validated" in res_high["confidence_note"].lower()
    assert res_low["confidence_details"]["hedge_count"] >= 3
    assert set(res_low["confidence_details"]["hedges_found"]) >= {"maybe", "i think", "i guess"}


def test_stt_transcribe_with_timing_extracts_long_pauses_and_word_probabilities(tmp_path: Path) -> None:
    """transcribe_with_timing computes long_pause_count and mean_word_probability from segments/words."""
    wav_path = tmp_path / "dummy.wav"
    wav_path.write_bytes(b"RIFFdummy")

    seg1 = SimpleNamespace(
        text="Normalization reduces redundancy",
        start=2.5,
        end=4.0,
        words=[
            SimpleNamespace(start=2.5, end=3.1, probability=0.92),
            SimpleNamespace(start=3.15, end=3.5, probability=0.88),
            SimpleNamespace(start=3.55, end=4.0, probability=0.85),
        ],
    )
    seg2 = SimpleNamespace(
        text="into smaller related tables.",
        start=6.0,  # 2.0s pause after seg1 -> counts as long pause
        end=7.5,
        words=[
            SimpleNamespace(start=6.0, end=6.3, probability=0.79),
            SimpleNamespace(start=6.35, end=6.9, probability=0.91),
            SimpleNamespace(start=6.95, end=7.5, probability=0.90),
        ],
    )

    class _FakeModel:
        def transcribe(self, _wav, **_kwargs):
            return [seg1, seg2], None

    fake_audio = np.ones(16000 * 8, dtype=np.float32) * 0.2
    with (
        patch("faster_whisper.audio.decode_audio", return_value=fake_audio),
        patch("app.stt._get_whisper_model", return_value=_FakeModel()),
    ):
        res = transcribe_with_timing(wav_path)

    timing = res["speech_timing"]
    assert timing["leading_pause_seconds"] == 2.5
    assert timing["long_pause_count"] == 2  # leading >=2.0s + 2.0s inter-word/segment gap
    assert timing["max_pause_seconds"] == 2.5
    assert timing["mean_word_probability"] == pytest.approx(0.875, abs=0.01)


def test_confidence_heuristic_displayed_separately_in_report_and_dashboard(tmp_path: Path) -> None:
    """Consolidated report, HTML report, and dashboard expose confidence separately as heuristic & unvalidated."""
    reset_session_state()
    reset_flow_state()
    db_file = tmp_path / "test_conf_report.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    import app.models  # noqa: F401
    from tests.conftest import seed_fixture_question_bank

    Base.metadata.create_all(bind=engine)
    with TestingSessionLocal() as db:
        seed_fixture_question_bank(db)

    def override_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    id_cfg = IdentityConfig(uploads_dir=str(tmp_path / "uploads"))
    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_db
    with TestClient(test_app) as client:
        login_instructor(client)
        with (
            patch("app.routers.students.load_identity_config", return_value=id_cfg),
            patch("app.routers.session.load_identity_config", return_value=id_cfg),
        ):
            started = start_assigned_session(client, "22CONF01", "dbms-quick")
            sid = started["session_id"]
            s_hdr = {"Authorization": f"Bearer {started['session_token']}"}
            q1 = started["first_question_id"]

            r_ans = client.post(
                f"/session/{sid}/answer",
                headers=s_hdr,
                json={
                    "question_id": q1,
                    "transcript": "Maybe I think normalization separates duplicate attributes into related tables.",
                    "duration_seconds": 8.0,
                },
            )
            assert r_ans.status_code == 200
            assert "confidence" in r_ans.json()["communication"]

            rep = client.get(f"/session/{sid}/report").json()
            assert "confidence_heuristic_avg" in rep
            assert "not validated" in rep["confidence_heuristic_note"].lower()
            assert rep["per_question"][0]["comm_confidence_heuristic"] is not None

            rep_html = client.get(f"/session/{sid}/report.html").text
            assert "Confidence (Heuristic, not validated)" in rep_html
            dash_html = client.get("/dashboard").text
            assert "Confidence (Heuristic, not validated)" in dash_html

    reset_session_state()
    reset_flow_state()
