"""Tests for Module 3: adaptive question flow and audio/transcript answer endpoint."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.flow import advance_flow, init_session_flow, load_questions_for_set, reset_flow_state
from app.identity import IdentityConfig
from app.main import create_app
from tests.conftest import FIXTURES_DIR, login_instructor, seed_fixture_question_bank, start_assigned_session
from app.scorer import load_question_bank


@pytest.fixture(autouse=True)
def _fixture_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.scorer.DEFAULT_QUESTION_BANK_PATH", FIXTURES_DIR / "question_bank.json")
    monkeypatch.setattr("app.flow.DEFAULT_QUESTION_BANK_PATH", FIXTURES_DIR / "question_bank.json")
    monkeypatch.setattr("app.flow.DEFAULT_QUESTION_SETS_PATH", FIXTURES_DIR / "question_sets.json")


def test_every_concept_has_followup_prompt() -> None:
    """Every concept across all 10 DBMS questions has a non-empty followup field."""
    bank = load_question_bank()
    assert len(bank) == 10
    for q in bank:
        for c in q["concepts"]:
            assert isinstance(c.get("followup"), str) and len(c["followup"].strip()) > 0


def test_flow_followup_max_one_and_progression() -> None:
    """Incomplete answer (<50%) triggers max 1 targeted follow-up before advancing."""
    reset_flow_state("sess-flow-1")
    first = init_session_flow("sess-flow-1", "dbms-quick")
    assert first is not None and first["q_id"] == "DBMS-01"

    # Score < 50% (1/5) with c1 missed first -> follow-up targets c1.
    low_score = {
        "subject_score": 1.0,
        "max_marks": 5.0,
        "concepts": [
            {"id": "c1", "covered": False, "via": "missed", "similarity": 0.1},
            {"id": "c2", "covered": True, "via": "keyword+semantic", "similarity": 0.8},
            {"id": "c3", "covered": False, "via": "missed", "similarity": 0.1},
            {"id": "c4", "covered": False, "via": "missed", "similarity": 0.1},
        ],
    }
    step1 = advance_flow("sess-flow-1", "DBMS-01", low_score, question_set_id="dbms-quick")
    assert step1["is_followup"] is True
    assert step1["finished"] is False
    assert step1["next_question_id"] == "DBMS-01"
    assert "duplicate" in step1["next_question"].lower()

    # Second low score on DBMS-01 must NOT trigger a second follow-up; moves to DBMS-02.
    step2 = advance_flow("sess-flow-1", "DBMS-01", low_score, question_set_id="dbms-quick")
    assert step2["is_followup"] is False
    assert step2["finished"] is False
    assert step2["next_question_id"] == "DBMS-02"

    # Strong score (>= 50%) on final question finishes the flow.
    high_score = {
        "subject_score": 4.0,
        "max_marks": 5.0,
        "concepts": [
            {"id": "c1", "covered": True, "via": "keyword+semantic", "similarity": 0.9},
            {"id": "c2", "covered": True, "via": "keyword+semantic", "similarity": 0.9},
            {"id": "c3", "covered": False, "via": "missed", "similarity": 0.2},
            {"id": "c4", "covered": True, "via": "keyword+semantic", "similarity": 0.9},
        ],
    }
    step3 = advance_flow("sess-flow-1", "DBMS-02", high_score, question_set_id="dbms-quick")
    assert step3 == {
        "next_question": None,
        "next_question_id": None,
        "is_followup": False,
        "finished": True,
    }
    reset_flow_state("sess-flow-1")


@pytest.fixture()
def flow_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Isolated TestClient for flow + STT answer API tests."""
    reset_flow_state()
    db_file = tmp_path / "test_flow.db"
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
    reset_flow_state()


def test_post_answer_audio_and_followup_flow(flow_client: TestClient, tmp_path: Path) -> None:
    """POST /session/{id}/answer accepts audio upload (STT) or text and returns flow state."""
    start_body = start_assigned_session(flow_client, "stu-flow-1", "dbms-quick")
    session_id = start_body["session_id"]
    hdr = {"X-Session-Token": start_body["session_token"]}
    assert "normalization" in start_body["first_question"].lower()

    # 1. Submit empty/weak text -> triggers follow-up on DBMS-01
    weak_resp = flow_client.post(
        f"/session/{session_id}/answer",
        headers=hdr,
        json={
            "question_id": "DBMS-01",
            "transcript": "I am not sure about that.",
            "duration_seconds": 4.0,
        },
    )
    assert weak_resp.status_code == 200
    weak_body = weak_resp.json()
    assert weak_body["is_followup"] is True
    assert weak_body["finished"] is False
    assert weak_body["next_question_id"] == "DBMS-01"

    # 2. Submit sample_answer.wav as multipart audio upload -> STT transcribes & advances to DBMS-02
    wav_bytes = Path("tests/fixtures/assets/sample_answer.wav").read_bytes()
    cfg = IdentityConfig(uploads_dir=str(tmp_path / "uploads"))
    with patch("app.routers.session.load_identity_config", return_value=cfg):
        audio_resp = flow_client.post(
            f"/session/{session_id}/answer",
            headers=hdr,
            data={"question_id": "DBMS-01"},
            files={"audio": ("sample_answer.wav", wav_bytes, "audio/wav")},
        )
    assert audio_resp.status_code == 200
    audio_body = audio_resp.json()
    assert "normalization" in audio_body["transcript"].lower()
    assert audio_body["subject_score"] >= 3.0
    assert audio_body["is_followup"] is False
    assert audio_body["next_question_id"] == "DBMS-02"
    assert audio_body["finished"] is False

    # 3. Answer DBMS-02 -> flow finishes
    final_resp = flow_client.post(
        f"/session/{session_id}/answer",
        headers=hdr,
        json={
            "question_id": "DBMS-02",
            "transcript": (
                "ACID means atomicity all or nothing rollback, consistency valid state, "
                "isolation keeping concurrent transactions separate, and durability surviving crashes."
            ),
            "duration_seconds": 12.0,
        },
    )
    assert final_resp.status_code == 200
    final_body = final_resp.json()
    assert final_body["finished"] is True
    assert final_body["next_question"] is None
