"""Tests for Part 2: Instructor-only possible copied/AI-read answer indicator."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.copied_indicator import (
    INDICATOR_DISCLAIMER,
    evaluate_copied_indicator,
    get_or_generate_model_answer,
    reset_model_answer_cache,
)
from app.database import Base, get_db
from app.main import create_app
from app.monitor import reset_session_state
from app.refinement import wait_for_refinements
from app.scorer import communication_score, get_question_by_id
from tests.conftest import FIXTURES_DIR, login_instructor, seed_fixture_question_bank, start_assigned_session, student_get


@pytest.fixture(autouse=True)
def _fixture_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.scorer.DEFAULT_QUESTION_BANK_PATH", FIXTURES_DIR / "question_bank.json")
    monkeypatch.setattr("app.flow.DEFAULT_QUESTION_BANK_PATH", FIXTURES_DIR / "question_bank.json")
    monkeypatch.setattr("app.flow.DEFAULT_QUESTION_SETS_PATH", FIXTURES_DIR / "question_sets.json")


@pytest.fixture()
def indicator_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Isolated TestClient backed by a temporary SQLite DB."""
    reset_session_state()
    reset_model_answer_cache()
    db_file = tmp_path / "test_indicator.db"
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
    reset_model_answer_cache()
    reset_session_state()


def test_model_answer_generation_cached_per_question(tmp_path: Path) -> None:
    """qwen2.5:3b reference answer is generated at temperature 0 and cached per question."""
    reset_model_answer_cache()
    cache_file = tmp_path / "model_cache.json"
    question = get_question_by_id("DBMS-01")
    assert question is not None

    with patch("app.copied_indicator.ollama.Client") as mock_client_cls:
        mock_client_cls.return_value.chat.return_value = {
            "message": {
                "content": (
                    "Normalization reduces data redundancy by splitting data into related tables "
                    "and eliminating insertion, update, and deletion anomalies using normal forms."
                )
            }
        }
        ans1, from_llm1 = get_or_generate_model_answer(question, allow_live_ollama=True, cache_path=cache_file)
        ans2, from_llm2 = get_or_generate_model_answer(question, allow_live_ollama=True, cache_path=cache_file)
        assert from_llm1 is True and from_llm2 is True
        assert ans1 == ans2
        assert mock_client_cls.return_value.chat.call_count == 1
        assert mock_client_cls.return_value.chat.call_args.kwargs["options"]["temperature"] == 0.0
    reset_model_answer_cache()


def test_copied_indicator_distinguishes_natural_vs_read_ai_signals(tmp_path: Path) -> None:
    """Natural hesitant answer scores low; high-alignment + verbatim + steady-pace + start pause scores high."""
    reset_model_answer_cache()
    cache_file = tmp_path / "model_cache.json"
    question = get_question_by_id("DBMS-01")
    assert question is not None

    cache_file.write_text(
        '{"DBMS-01": "Normalization reduces data redundancy and organizes data into related tables while removing insertion update and deletion anomalies using normal forms like 1NF 2NF and 3NF."}',
        encoding="utf-8",
    )

    natural_txt = "Um yeah so like normalization basically stops duplicate rows in tables and stuff."
    natural_comm = communication_score(natural_txt, 9.0)
    natural_ind = evaluate_copied_indicator(
        natural_txt,
        question,
        comm_result=natural_comm,
        speech_timing={"leading_pause_seconds": 0.3, "segment_count": 2, "wpm_cv": 0.42},
        allow_live_ollama=False,
        cache_path=cache_file,
    )
    assert natural_ind["level"] == "low"
    assert natural_ind["disclaimer"] == INDICATOR_DISCLAIMER

    read_ai_txt = (
        "Normalization reduces data redundancy and organizes data into related tables while "
        "removing insertion update and deletion anomalies across database schemas using structured normal forms like 1NF 2NF and 3NF."
    )
    read_ai_comm = communication_score(read_ai_txt, 14.0)
    read_ai_ind = evaluate_copied_indicator(
        read_ai_txt,
        question,
        comm_result=read_ai_comm,
        speech_timing={"leading_pause_seconds": 2.6, "segment_count": 3, "wpm_cv": 0.08},
        allow_live_ollama=False,
        cache_path=cache_file,
    )
    assert read_ai_ind["level"] == "high"
    assert read_ai_ind["signals"]["max_verbatim_words"] >= 7
    assert any("Verbatim" in e or "verbatim" in e for e in read_ai_ind["evidence"])
    assert any("pause" in e.lower() for e in read_ai_ind["evidence"])
    assert read_ai_ind["disclaimer"] == INDICATOR_DISCLAIMER
    reset_model_answer_cache()


def test_indicator_is_instructor_only_and_never_changes_marks_or_risk(
    indicator_client: TestClient,
) -> None:
    """Indicator appears on /report, /report.html, and /dashboard only; absent from /answer and student HTML."""
    started = start_assigned_session(indicator_client, "stu-ind-1", "dbms-quick")
    sid = started["session_id"]

    ans_resp = indicator_client.post(
        f"/session/{sid}/answer",
        headers={"X-Session-Token": started["session_token"]},
        json={
            "question_id": "DBMS-01",
            "transcript": (
                "Normalization reduces data redundancy and organizes data into related tables "
                "removing insertion update and deletion anomalies using 1NF 2NF 3NF."
            ),
            "duration_seconds": 16.0,
        },
    )
    assert ans_resp.status_code == 200
    ans_body = ans_resp.json()
    assert "copied_indicator" not in ans_body
    assert ans_body["subject_score"] == 5.0
    wait_for_refinements(timeout=10.0)

    rep = indicator_client.get(f"/session/{sid}/report").json()
    assert rep["overall_risk"] == "low"
    assert rep["status"] == "active"
    assert rep["per_question"][0]["marks"] == 5.0
    ind = rep["per_question"][0]["copied_indicator"]
    assert ind is not None
    assert ind["disclaimer"] == INDICATOR_DISCLAIMER
    assert ind["level"] in ("low", "medium", "high")

    html_report = indicator_client.get(f"/session/{sid}/report.html").text
    assert INDICATOR_DISCLAIMER in html_report

    dash_html = indicator_client.get("/dashboard").text
    assert "Experimental, not validated" in dash_html
    assert INDICATOR_DISCLAIMER in dash_html

    student_html = student_get(indicator_client, "stu-ind-1", "/exam").text
    assert "copied_indicator" not in student_html
    assert INDICATOR_DISCLAIMER not in student_html


def test_real_answer_recordings_when_available() -> None:
    """Skip cleanly when private tests/assets/answers recordings are not present."""
    answers_dir = Path("tests/assets/answers")
    if not answers_dir.is_dir() or not list(answers_dir.glob("*")):
        pytest.skip(
            "Private recordings in tests/assets/answers/ not present; "
            "copied/AI-read indicator remains Experimental, not validated."
        )
