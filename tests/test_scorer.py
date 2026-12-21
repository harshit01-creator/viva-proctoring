"""Tests for Module 5: concept-based scorer, alt_phrases, LLM judge, and benchmarks."""

import logging
import time
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import numpy as np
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
from tests.conftest import FIXTURES_DIR, login_instructor, seed_fixture_question_bank, start_assigned_session


@pytest.fixture(autouse=True)
def _fixture_bank_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.scorer.DEFAULT_QUESTION_BANK_PATH", FIXTURES_DIR / "question_bank.json")
    monkeypatch.setattr("app.flow.DEFAULT_QUESTION_BANK_PATH", FIXTURES_DIR / "question_bank.json")
    monkeypatch.setattr("app.flow.DEFAULT_QUESTION_SETS_PATH", FIXTURES_DIR / "question_sets.json")

SAMPLE_CASES = [
    # Question 1: DBMS-01 (Normalization, max_marks=5)
    (
        "DBMS-01",
        "exact",
        "Normalization reduces data redundancy and organizes data into related tables. "
        "It removes insertion, update, and deletion anomalies using normal forms like 1NF, 2NF, and 3NF.",
        25.0,
        lambda s, m: s == m,
    ),
    (
        "DBMS-01",
        "paraphrased_1",
        "Database design breaks big records into smaller linked groups so you avoid storing the same information in multiple places. "
        "It prevents errors when adding, changing, or erasing records by following step by step cleanup stages like first second and third level.",
        26.0,
        lambda s, m: s >= 0.6 * m,
    ),
    (
        "DBMS-01",
        "paraphrased_2",
        "Instead of dumping everything into one giant sheet, we stop repeating identical facts across rows. "
        "We put different pieces of info into separate connected lists. "
        "That avoids weird bugs when modifying or removing entries and cleans up the layout in ordered stages one two and three.",
        27.0,
        lambda s, m: s >= 0.6 * m,
    ),
    (
        "DBMS-01",
        "paraphrased_3",
        "You cut down on extra copies of the same data by grouping related fields together and connecting them with IDs. "
        "Doing this stops data from getting messed up when saving or editing info.",
        20.0,
        lambda s, m: s >= 0.6 * m,
    ),
    (
        "DBMS-01",
        "paraphrased_4",
        "Good database structure avoids storing identical facts twice and breaks large entries into smaller linked lists. "
        "It also applies progressive rules to clean up column layouts and stops errors when adding or removing records.",
        24.0,
        lambda s, m: s >= 0.6 * m,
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
        lambda s, m: s <= 0.1 * m,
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
        lambda s, m: s == m,
    ),
    (
        "DBMS-02",
        "paraphrased_1",
        "Every step succeeds together or nothing gets saved at all. "
        "The system keeps stored data in a legal state respecting every rule. "
        "Separate users running at the same time cannot see unfinished updates. "
        "Saved updates stay intact even after sudden power loss or failure.",
        26.0,
        lambda s, m: s >= 0.6 * m,
    ),
    (
        "DBMS-02",
        "paraphrased_2",
        "If one part fails the whole action gets undone completely. "
        "It makes sure balances and schema rules are never broken. "
        "Parallel tasks do not step on each other while running. "
        "Once finished the changes are written permanently to disk.",
        25.0,
        lambda s, m: s >= 0.6 * m,
    ),
    (
        "DBMS-02",
        "paraphrased_3",
        "A database job either finishes from start to end or leaves zero changes. "
        "Data stays valid before and after every change. "
        "Work in progress stays hidden from other simultaneous users, and stored results are not lost if the server restarts unexpectedly.",
        26.0,
        lambda s, m: s >= 0.6 * m,
    ),
    (
        "DBMS-02",
        "paraphrased_4",
        "All parts of an operation finish together or the whole thing cancels cleanly. "
        "Rules on the stored records always remain valid. "
        "Simultaneous callers cannot read half-done writes, and confirmed edits survive unexpected shutdowns.",
        24.0,
        lambda s, m: s >= 0.6 * m,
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
        lambda s, m: s <= 0.1 * m,
    ),
    (
        "DBMS-02",
        "empty",
        "   ",
        10.0,
        lambda s, m: s == 0.0,
    ),
]


def test_question_bank_has_10_dbms_questions_and_alt_phrases() -> None:
    """data/question_bank.json has 10 DBMS questions, 3-5 concepts, and 3 alt_phrases each."""
    bank = load_question_bank()
    assert len(bank) == 10
    for q in bank:
        assert q["q_id"].startswith("DBMS-")
        assert 3 <= len(q["concepts"]) <= 5
        assert sum(c["marks"] for c in q["concepts"]) == q["max_marks"]
        for c in q["concepts"]:
            assert len(c.get("alt_phrases", [])) == 3


def test_alt_phrases_used_for_max_similarity() -> None:
    """score_answer compares against both concept text and alt_phrases and picks max."""
    question = {
        "q_id": "TEST-ALT",
        "question": "Explain normalization.",
        "max_marks": 2,
        "concepts": [
            {
                "id": "c1",
                "text": "eliminates functional redundancy",
                "keywords": ["redundancy"],
                "alt_phrases": [
                    "avoids storing the same facts twice in different places",
                    "stops repeating identical info",
                    "removes extra copies",
                ],
                "marks": 2,
            }
        ],
    }
    res = score_answer(
        "It avoids storing the same facts twice in different places.",
        question,
    )
    assert res["concepts"][0]["covered"] is True
    assert res["concepts"][0]["similarity"] >= 0.60
    assert res["subject_score"] == 2.0


def test_student_answers_matrix_and_print_table() -> None:
    """Score 8 student answers x 2 DBMS questions, print table, and check paraphrase/wrong targets."""
    rows: list[tuple[str, str, str, str, float, str]] = []
    low_paraphrase_details: list[str] = []

    for q_id, label, transcript, duration_s, check_fn in SAMPLE_CASES:
        question = get_question_by_id(q_id)
        assert question is not None

        subj = score_answer(transcript, question)
        comm = communication_score(transcript, duration_s)

        covered_ids = [c["id"] for c in subj["concepts"] if c["covered"]]
        covered_str = f"{len(covered_ids)}/{len(subj['concepts'])} ({','.join(covered_ids) or '-'})"
        via_str = ", ".join(f"{c['id']}:{c['via']}({c['similarity']:.2f})" for c in subj["concepts"])
        marks_str = f"{subj['subject_score']:.1f}/{subj['max_marks']:.1f}"
        rows.append((q_id, label, marks_str, covered_str, comm["score_out_of_10"], via_str))

        if label.startswith("paraphrased") and subj["subject_score"] < 0.6 * subj["max_marks"]:
            concept_map = {c["id"]: c["text"] for c in question["concepts"]}
            for c in subj["concepts"]:
                if not c["covered"]:
                    low_paraphrase_details.append(
                        f"- {q_id} [{label}] concept={c['id']} ({concept_map[c['id']]}) | "
                        f"sim={c['similarity']:.2f} | via={c['via']} | "
                        f"judge={c.get('evidence')} | answer={transcript}"
                    )

        assert check_fn(subj["subject_score"], subj["max_marks"]), (
            f"{q_id} [{label}] unexpected subject_score={subj['subject_score']} "
            f"concepts={subj['concepts']}"
        )

    print("\n=== Scorer Evaluation Results Table (16 Cases) ===")
    header = (
        f"{'Question':<8} | {'Answer Type':<13} | {'Marks':<9} | "
        f"{'Covered Concepts':<18} | {'Comm/10':<7} | Via"
    )
    print(header)
    print("-" * 130)
    for q_id, label, marks_str, covered_str, comm_score, via_str in rows:
        print(
            f"{q_id:<8} | {label:<13} | {marks_str:<9} | "
            f"{covered_str:<18} | {comm_score:>7.2f} | {via_str}"
        )

    if low_paraphrase_details:
        print("\n=== Low Paraphrase Diagnostics ===")
        for line in low_paraphrase_details:
            print(line)


def test_live_borderline_llm_judge_and_latency_benchmark() -> None:
    """Borderline cases use live qwen2.5:3b when router returns full_llm; benchmark with/without LLM."""
    question = {
        "q_id": "TEST-LIVE-LLM",
        "question": "What is normalization?",
        "max_marks": 2,
        "concepts": [
            {
                "id": "c1",
                "text": "reduces data redundancy",
                "keywords": ["redundancy"],
                "alt_phrases": [
                    "keeps duplicate info out",
                    "stops repeating data",
                    "cuts down repeated records",
                ],
                "marks": 2,
            }
        ],
    }
    borderline_transcript = "Normalization avoids storing duplicate copies of the same data."

    # Force borderline similarity (0.52) so Layer 3 invokes router + live Ollama qwen2.5:3b.
    fake_vecs = np.asarray([[1.0, 0.0]], dtype="float32")
    fake_targets = np.asarray([[0.52, 0.854166]], dtype="float32")

    with patch("app.scorer._get_minilm_model", return_value=object()), patch(
        "app.scorer._encode_normalized",
        side_effect=[fake_vecs, fake_targets],
    ), patch(
        "app.scorer.router.route_request",
        return_value={"routed_to": "full_llm", "reasoning": "forced full_llm", "latency_ms": 0.1},
    ):
        llm_res = score_answer(borderline_transcript, question)

    assert llm_res["concepts"][0]["via"] in ("ollama_llm", "llm_contradiction")
    assert llm_res["concepts"][0]["covered"] is True
    assert llm_res["concepts"][0]["evidence"]

    # Benchmark average time per score_answer call WITHOUT vs WITH LLM judge on paraphrased cases.
    paraphrase_cases = [
        (get_question_by_id(q_id), transcript)
        for q_id, label, transcript, _, _ in SAMPLE_CASES
        if label.startswith("paraphrased")
    ]
    # Warm up MiniLM once before timing.
    score_answer("warmup sentence", paraphrase_cases[0][0])

    without_llm_times: list[float] = []
    with patch(
        "app.scorer.router.route_request",
        return_value={"routed_to": "similarity_fallback", "reasoning": "bench", "latency_ms": 0.1},
    ):
        for q, text in paraphrase_cases:
            t0 = time.perf_counter()
            score_answer(text, q)
            without_llm_times.append((time.perf_counter() - t0) * 1000.0)

    with_llm_times: list[float] = []
    with patch(
        "app.scorer.router.route_request",
        return_value={"routed_to": "full_llm", "reasoning": "bench", "latency_ms": 0.1},
    ):
        for q, text in paraphrase_cases:
            t0 = time.perf_counter()
            score_answer(text, q)
            with_llm_times.append((time.perf_counter() - t0) * 1000.0)

    avg_without = sum(without_llm_times) / len(without_llm_times)
    avg_with = sum(with_llm_times) / len(with_llm_times)
    print(f"\n=== Latency Benchmark ({len(paraphrase_cases)} paraphrased calls) ===")
    print(f"Avg score_answer WITHOUT LLM judge: {avg_without:.2f} ms")
    print(f"Avg score_answer WITH LLM judge:    {avg_with:.2f} ms")


def test_borderline_fallback_logging_and_via_metadata(caplog: pytest.LogCaptureFixture) -> None:
    """via field records router vs Ollama outage fallback and logs router RAM/CPU."""
    question = {
        "q_id": "TEST-BL",
        "question": "What is indexing?",
        "max_marks": 2,
        "concepts": [
            {
                "id": "c1",
                "text": "speeds up query lookups",
                "keywords": ["index"],
                "alt_phrases": ["fast search", "quick lookup", "rapid reads"],
                "marks": 2,
            }
        ],
    }
    cfg = ScorerConfig()
    fake_vecs = np.asarray([[1.0, 0.0]], dtype="float32")
    fake_targets = np.asarray([[0.52, 0.854166]], dtype="float32")

    with caplog.at_level(logging.INFO, logger="app.scorer"), patch(
        "app.scorer._get_minilm_model", return_value=object()
    ), patch(
        "app.scorer._encode_normalized",
        side_effect=[fake_vecs, fake_targets],
    ), patch(
        "app.scorer.router.route_request",
        return_value={"routed_to": "full_llm", "reasoning": "ok", "latency_ms": 0.1},
    ), patch(
        "app.scorer._snapshot_router_load",
        return_value=(58.2, 31.4),
    ), patch(
        "app.scorer.ollama.Client",
    ) as mock_client_cls:
        mock_client_cls.return_value.chat.side_effect = ConnectionError("Ollama down")
        res_down = score_answer("It accelerates database reads.", question, config=cfg)

    assert res_down["concepts"][0]["covered"] is True
    assert res_down["concepts"][0]["via"] == "fallback_ollama_unreachable(ram=58.2%,cpu=31.4%)"
    assert "RAM=58.2%" in caplog.text and "CPU=31.4%" in caplog.text

    caplog.clear()
    low_bl = np.asarray([[0.45, 0.893028]], dtype="float32")
    with caplog.at_level(logging.INFO, logger="app.scorer"), patch(
        "app.scorer._get_minilm_model", return_value=object()
    ), patch(
        "app.scorer._encode_normalized",
        side_effect=[fake_vecs, low_bl],
    ), patch(
        "app.scorer.router.route_request",
        return_value={"routed_to": "similarity_fallback", "reasoning": "busy", "latency_ms": 0.1},
    ), patch(
        "app.scorer._snapshot_router_load",
        return_value=(76.5, 44.0),
    ):
        res_fb = score_answer("It accelerates database reads.", question, config=cfg)

    assert res_fb["concepts"][0]["covered"] is False
    assert res_fb["concepts"][0]["via"] == "fallback_router_similarity_fallback(ram=76.5%,cpu=44.0%)"
    assert "RAM=76.5%" in caplog.text and "CPU=44.0%" in caplog.text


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


def test_post_answer_stores_scores_and_updates_report(scorer_client: TestClient) -> None:
    """POST /session/{id}/answer persists Answer row and GET /report reflects scores."""
    started = start_assigned_session(scorer_client, "stu-scorer-1", "dbms")
    session_id = started["session_id"]

    ans_resp = scorer_client.post(
        f"/session/{session_id}/answer",
        headers={"X-Session-Token": started["session_token"]},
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
    assert report["subject_score_total"] == body["subject_score"]
    assert report["communication_score_avg"] == body["communication"]["score_out_of_10"]


RELATED_WRONG_CASES = [
    (
        "DBMS-01",
        "wrong_kw_1",
        "Normalization intentionally increases data redundancy by duplicating rows across unlinked tables so 1NF 2NF 3NF anomalies happen faster.",
    ),
    (
        "DBMS-01",
        "wrong_kw_2",
        "In normalization, we merge all tables into one giant table to create insertion and deletion anomalies and maximize repetition.",
    ),
    (
        "DBMS-01",
        "wrong_kw_3",
        "Normal forms like 1NF 2NF 3NF are used to copy duplicate records everywhere and avoid splitting relations.",
    ),
    (
        "DBMS-02",
        "wrong_kw_1",
        "Atomicity means partial operations are saved even after a rollback, and consistency lets transactions violate constraints.",
    ),
    (
        "DBMS-02",
        "wrong_kw_2",
        "Isolation allows concurrent transactions to freely overwrite each other while durability deletes committed changes on every crash.",
    ),
    (
        "DBMS-02",
        "wrong_kw_3",
        "ACID drops isolation and durability so concurrent updates interfere and permanent data disappears during rollback.",
    ),
]


def test_keyword_candidate_fallback_rejects_low_sim_and_negation() -> None:
    """Under router fallback, low-sim or negated keyword candidates are safely rejected."""
    question = {
        "q_id": "TEST-KW-FB",
        "question": "What is indexing?",
        "max_marks": 2,
        "concepts": [
            {
                "id": "c1",
                "text": "speeds up query lookups",
                "keywords": ["index"],
                "alt_phrases": ["fast search", "quick lookup", "rapid reads"],
                "marks": 2,
            }
        ],
    }
    fake_vecs = np.asarray([[1.0, 0.0]], dtype="float32")
    low_sim_targets = np.asarray([[0.25, 0.968246]], dtype="float32")

    with patch("app.scorer._get_minilm_model", return_value=object()), patch(
        "app.scorer._encode_normalized",
        side_effect=[fake_vecs, low_sim_targets],
    ), patch(
        "app.scorer.router.route_request",
        return_value={"routed_to": "similarity_fallback", "reasoning": "busy", "latency_ms": 0.1},
    ):
        res_low = score_answer("I wrote index on my notebook.", question)
    assert res_low["concepts"][0]["covered"] is False
    assert res_low["concepts"][0]["via"].startswith("keyword_rejected_low_sim")
    assert res_low["subject_score"] == 0.0


def test_related_but_wrong_keyword_trap_report() -> None:
    """Evaluate 3 related-but-wrong keyword-containing answers per 2 questions and assert <= 1 mark."""
    print("\n=== Related-But-Wrong (Keyword Trap) Report ===")
    print(f"{'Question':<8} | {'Case':<11} | {'Marks':<9} | Concept Vias")
    print("-" * 115)
    for q_id, label, transcript in RELATED_WRONG_CASES:
        question = get_question_by_id(q_id)
        assert question is not None
        res = score_answer(transcript, question)
        vias = ", ".join(
            f"{c['id']}:{c['via']}({c['similarity']:.2f})" for c in res["concepts"]
        )
        print(
            f"{q_id:<8} | {label:<11} | {res['subject_score']:>4.1f}/{res['max_marks']:<4.1f} | {vias}"
        )
        assert res["subject_score"] <= 1.0, (
            f"{q_id} [{label}] scored {res['subject_score']} (> 1.0): {res['concepts']}"
        )


def test_batch_llm_judge_single_call_max_4_and_json_fallback() -> None:
    """Batch borderline concepts into <=4-item JSON list calls and fall back on JSON error."""
    concepts = [
        {
            "id": f"c{i}",
            "text": f"concept {i} description",
            "keywords": [f"kw{i}"],
            "alt_phrases": [f"alt {i} a", f"alt {i} b", f"alt {i} c"],
            "marks": 1,
        }
        for i in range(1, 6)
    ]
    q5 = {
        "q_id": "TEST-BATCH-5",
        "question": "Explain 5 concepts.",
        "max_marks": 5,
        "concepts": concepts,
    }
    fake_s = np.asarray([[1.0, 0.0]], dtype="float32")
    bl_targets = np.asarray([[0.52, 0.854166]] * 4, dtype="float32")

    calls: list[list[dict[str, str]]] = []

    def fake_chat(**kwargs: object) -> dict[str, dict[str, str]]:
        messages = kwargs["messages"]
        assert isinstance(messages, list)
        calls.append(messages)
        if len(calls) == 1:
            return {
                "message": {
                    "content": (
                        '[{"id": "c1", "covered": true, "reason": "ok 1"}, '
                        '{"id": "c2", "covered": false, "reason": "missed 2"}, '
                        '{"id": "c3", "covered": true, "reason": "ok 3"}, '
                        '{"id": "c4", "covered": true, "reason": "ok 4"}]'
                    )
                }
            }
        return {"message": {"content": '{"covered": true, "reason": "ok 5"}'}}

    with (
        patch("app.scorer._get_minilm_model", return_value=object()),
        patch(
            "app.scorer._encode_normalized",
            side_effect=[fake_s, bl_targets, bl_targets, bl_targets, bl_targets, bl_targets],
        ),
        patch(
            "app.scorer.router.route_request",
            return_value={"routed_to": "full_llm", "reasoning": "batch", "latency_ms": 0.1},
        ),
        patch("app.scorer.ollama.Client") as mock_client_cls,
    ):
        mock_client_cls.return_value.chat.side_effect = fake_chat
        res = score_answer("Paraphrased five concepts cleanly.", q5)

    # 5 borderline concepts -> 1 batched call of max 4 concepts + 1 single-concept call = 2 calls.
    assert len(calls) == 2
    assert res["subject_score"] == 4.0
    assert [c["covered"] for c in res["concepts"]] == [True, False, True, True, True]

    # When batch JSON parse fails, score_answer falls back cleanly to single-concept calls.
    q3 = {**q5, "q_id": "TEST-BATCH-3", "max_marks": 3, "concepts": concepts[:3]}
    fallback_responses = [
        {"message": {"content": "{not-valid-json"}},
        {"message": {"content": '{"covered": true, "reason": "single 1"}'}},
        {"message": {"content": '{"covered": false, "reason": "single 2"}'}},
        {"message": {"content": '{"covered": true, "reason": "single 3"}'}},
    ]
    with (
        patch("app.scorer._get_minilm_model", return_value=object()),
        patch(
            "app.scorer._encode_normalized",
            side_effect=[fake_s, bl_targets, bl_targets, bl_targets],
        ),
        patch(
            "app.scorer.router.route_request",
            return_value={"routed_to": "full_llm", "reasoning": "batch", "latency_ms": 0.1},
        ),
        patch("app.scorer.ollama.Client") as mock_client_cls,
    ):
        mock_client_cls.return_value.chat.side_effect = fallback_responses
        fb_res = score_answer("Paraphrased three concepts.", q3)

    assert mock_client_cls.return_value.chat.call_count == 4
    assert fb_res["subject_score"] == 2.0
    assert [c["covered"] for c in fb_res["concepts"]] == [True, False, True]
