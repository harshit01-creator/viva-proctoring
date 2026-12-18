"""Tests for Module 5: concept-based scorer, communication scorer, and API wiring."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.main import create_app
from app.scorer import (
    ScorerConfig,
    communication_score,
    get_question_by_id,
    load_question_bank,
    score_answer,
)

SAMPLE_CASES = [
    # Question 1: DBMS-01 (Normalization, max_marks=5)
    (
        "DBMS-01",
        "exact",
        "Normalization reduces data redundancy and organizes data into related tables. "
        "It removes insertion, update, and deletion anomalies using normal forms like 1NF, 2NF, and 3NF.",
        25.0,
        lambda s, m: s >= 4.0 and s <= m,
    ),
    (
        "DBMS-01",
        "paraphrased",
        "Database design organizes stored information into linked structures to avoid repeating the same facts. "
        "Splitting fields across separate entities prevents errors when adding, editing, or erasing records, "
        "following progressive structural stages.",
        24.0,
        lambda s, m: s >= 2.0 and s <= m,
    ),
    (
        "DBMS-01",
        "partial",
        "Normalization reduces duplicate data across a database.",
        10.0,
        lambda s, m: 1.0 <= s < m,
    ),
    (
        "DBMS-01",
        "wrong",
        "HTTP uses TCP three-way handshakes with SYN and ACK packets to establish browser connections.",
        12.0,
        lambda s, m: s <= 1.0,
    ),
    (
        "DBMS-01",
        "empty",
        "",
        10.0,
        lambda s, m: s == 0.0,
    ),
    # Question 2: DBMS-02 (ACID properties, max_marks=5)
    (
        "DBMS-02",
        "exact",
        "ACID stands for atomicity where all operations succeed or rollback, consistency preserving valid constraints, "
        "isolation so concurrent transactions do not interfere, and durability so committed changes survive crashes.",
        28.0,
        lambda s, m: s >= 4.0 and s <= m,
    ),
    (
        "DBMS-02",
        "paraphrased",
        "Every step in a database transaction succeeds together or nothing is saved at all. "
        "The database stays in a legal state respecting every rule. "
        "Separate running users cannot view each other's unfinished updates. "
        "Committed data survives sudden power loss or system failures.",
        25.0,
        lambda s, m: s >= 2.0 and s <= m,
    ),
    (
        "DBMS-02",
        "partial",
        "Atomicity means either all steps complete or the transaction performs a rollback.",
        12.0,
        lambda s, m: 1.0 <= s < m,
    ),
    (
        "DBMS-02",
        "wrong",
        "Photosynthesis converts sunlight and carbon dioxide into glucose inside plant chloroplasts.",
        12.0,
        lambda s, m: s <= 1.0,
    ),
    (
        "DBMS-02",
        "empty",
        "   ",
        10.0,
        lambda s, m: s == 0.0,
    ),
]


def test_question_bank_has_10_dbms_questions() -> None:
    """data/question_bank.json contains 10 DBMS questions with 3-5 concepts each."""
    bank = load_question_bank()
    assert len(bank) == 10
    for q in bank:
        assert q["q_id"].startswith("DBMS-")
        assert 3 <= len(q["concepts"]) <= 5
        assert sum(c["marks"] for c in q["concepts"]) == q["max_marks"]


def test_student_answers_matrix_and_print_table() -> None:
    """Score 5 student answers across 2 DBMS questions, assert sensible marks, and print table."""
    rows: list[tuple[str, str, str, int, int, str]] = []

    for q_id, label, transcript, duration_s, check_fn in SAMPLE_CASES:
        question = get_question_by_id(q_id)
        assert question is not None

        subj = score_answer(transcript, question)
        comm = communication_score(transcript, duration_s)

        assert check_fn(subj["subject_score"], subj["max_marks"]), (
            f"{q_id} [{label}] unexpected subject_score={subj['subject_score']} "
            f"concepts={subj['concepts']}"
        )
        covered_ids = [c["id"] for c in subj["concepts"] if c["covered"]]
        covered_str = f"{len(covered_ids)}/{len(subj['concepts'])} ({','.join(covered_ids) or '-'})"
        via_str = ", ".join(f"{c['id']}:{c['via']}({c['similarity']:.2f})" for c in subj["concepts"])
        marks_str = f"{subj['subject_score']:.1f}/{subj['max_marks']:.1f}"
        rows.append((q_id, label, marks_str, covered_str, comm["score_out_of_10"], via_str))

    print("\n=== Scorer Evaluation Results Table ===")
    header = (
        f"{'Question':<8} | {'Answer Type':<12} | {'Marks':<9} | "
        f"{'Covered Concepts':<18} | {'Comm/10':<7} | Via"
    )
    print(header)
    print("-" * 120)
    for q_id, label, marks_str, covered_str, comm_score, via_str in rows:
        print(
            f"{q_id:<8} | {label:<12} | {marks_str:<9} | "
            f"{covered_str:<18} | {comm_score:>7.2f} | {via_str}"
        )


def test_borderline_routing_and_ollama_fallback() -> None:
    """Borderline concepts route via router.route_request and handle Ollama outage cleanly."""
    question = {
        "q_id": "TEST-BL",
        "question": "What is indexing?",
        "max_marks": 2,
        "concepts": [
            {
                "id": "c1",
                "text": "speeds up query lookups",
                "keywords": ["index"],
                "marks": 2,
            }
        ],
    }
    cfg = ScorerConfig()

    # Force MiniLM similarity to 0.52 (borderline between 0.40 and 0.60).
    fake_vecs = [[1.0, 0.0], [0.52, 0.854166]]
    with patch("app.scorer._get_minilm_model", return_value=object()), patch(
        "app.scorer._encode_normalized",
        side_effect=[
            __import__("numpy").asarray([fake_vecs[0]], dtype="float32"),
            __import__("numpy").asarray([fake_vecs[1]], dtype="float32"),
        ],
    ), patch(
        "app.scorer.router.route_request",
        return_value={"routed_to": "full_llm", "reasoning": "ok", "latency_ms": 0.1},
    ), patch(
        "app.scorer.ollama.Client",
    ) as mock_client_cls:
        mock_client_cls.return_value.chat.return_value = {
            "message": {"content": '{"covered": true, "evidence": "fast retrieval"}'}
        }
        res_llm = score_answer("It accelerates database reads.", question, config=cfg)
    assert res_llm["concepts"][0]["covered"] is True
    assert res_llm["concepts"][0]["via"] == "ollama_llm"
    assert res_llm["subject_score"] == 2.0

    # When Ollama raises ConnectionError, scorer falls back to >= 0.50 without crashing.
    with patch("app.scorer._get_minilm_model", return_value=object()), patch(
        "app.scorer._encode_normalized",
        side_effect=[
            __import__("numpy").asarray([fake_vecs[0]], dtype="float32"),
            __import__("numpy").asarray([fake_vecs[1]], dtype="float32"),
        ],
    ), patch(
        "app.scorer.router.route_request",
        return_value={"routed_to": "full_llm", "reasoning": "ok", "latency_ms": 0.1},
    ), patch(
        "app.scorer.ollama.Client",
    ) as mock_client_cls:
        mock_client_cls.return_value.chat.side_effect = ConnectionError("Ollama down")
        res_down = score_answer("It accelerates database reads.", question, config=cfg)
    assert res_down["concepts"][0]["covered"] is True
    assert res_down["concepts"][0]["via"] == "ollama_fallback_similarity"

    # When router returns similarity_fallback with similarity < 0.50 (0.45), mark not covered.
    low_bl = [0.45, 0.893028]
    with patch("app.scorer._get_minilm_model", return_value=object()), patch(
        "app.scorer._encode_normalized",
        side_effect=[
            __import__("numpy").asarray([fake_vecs[0]], dtype="float32"),
            __import__("numpy").asarray([low_bl], dtype="float32"),
        ],
    ), patch(
        "app.scorer.router.route_request",
        return_value={"routed_to": "similarity_fallback", "reasoning": "busy", "latency_ms": 0.1},
    ):
        res_fb = score_answer("It accelerates database reads.", question, config=cfg)
    assert res_fb["concepts"][0]["covered"] is False
    assert res_fb["concepts"][0]["via"] == "router_similarity_fallback"
    assert res_fb["subject_score"] == 0.0


def test_grammar_fallback_rules_when_languagetool_unavailable() -> None:
    """Rule-based grammar fallback flags repeated words, lowercase starts, and short sentences."""
    with patch("app.scorer._get_language_tool", return_value=None):
        res = communication_score("the the database. ok.", duration_seconds=5.0)
    assert res["grammar_errors"] >= 3
    assert 0.0 <= res["score_out_of_10"] <= 10.0


def test_communication_score_fillers_and_pace() -> None:
    """communication_score detects filler words, WPM, and handles empty input."""
    clean = communication_score(
        "Normalization reduces redundancy by organizing fields into structured relational tables.",
        duration_seconds=5.0,
    )
    noisy = communication_score(
        "Um, like, normalization, uh, basically reduces redundancy, you know, actually.",
        duration_seconds=5.0,
    )
    empty = communication_score("", duration_seconds=5.0)

    assert clean["filler_count"] == 0
    assert clean["words_per_minute"] > 0
    assert noisy["filler_count"] == 6
    assert noisy["fillers_found"] == ["um", "like", "uh", "basically", "you know", "actually"]
    assert clean["score_out_of_10"] > noisy["score_out_of_10"]
    assert empty["score_out_of_10"] == 0.0


@pytest.fixture()
def scorer_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Isolated FastAPI TestClient backed by a temporary SQLite database."""
    db_file = tmp_path / "test_scorer.db"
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
        yield client


def test_post_answer_stores_scores_and_updates_report(scorer_client: TestClient) -> None:
    """POST /session/{id}/answer persists Answer row and GET /report reflects scores."""
    start_resp = scorer_client.post(
        "/session/start",
        json={"student_id": "stu-scorer-1", "question_set_id": "dbms"},
    )
    session_id = start_resp.json()["session_id"]

    ans_resp = scorer_client.post(
        f"/session/{session_id}/answer",
        json={
            "question_id": "DBMS-01",
            "transcript": (
                "Normalization reduces data redundancy and splits attributes into related tables "
                "to eliminate insertion and deletion anomalies using normal forms like 1NF 2NF 3NF."
            ),
            "duration_seconds": 14.0,
        },
    )
    assert ans_resp.status_code == 200
    body = ans_resp.json()
    assert body["question_id"] == "DBMS-01"
    assert body["subject_score"] >= 4.0
    assert body["max_marks"] == 5.0
    assert len(body["concepts"]) == 4
    assert body["communication"]["score_out_of_10"] > 0.0

    report_resp = scorer_client.get(f"/session/{session_id}/report")
    assert report_resp.status_code == 200
    report = report_resp.json()
    assert report["subject_score"] == body["subject_score"]
    assert report["communication_score"] == body["communication"]["score_out_of_10"]
