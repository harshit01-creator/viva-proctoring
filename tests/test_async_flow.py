"""Tests for non-blocking /answer immediate similarity scoring and background LLM refinement."""

from collections.abc import Generator
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.flow import reset_flow_state
from app.main import create_app
from app.models import Answer as AnswerModel, Session as SessionModel
from app.refinement import wait_for_refinements
from tests.conftest import login_instructor, seed_fixture_question_bank, start_assigned_session
from app.scorer import _get_language_tool, _get_minilm_model


@pytest.fixture()
def async_client(tmp_path: Path) -> Generator[tuple[TestClient, sessionmaker], None, None]:
    """Isolated TestClient + sessionmaker with warmed-up MiniLM and LanguageTool."""
    reset_flow_state()
    _get_minilm_model("all-MiniLM-L6-v2")
    _get_language_tool()

    db_file = tmp_path / "test_async_flow.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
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
        yield client, TestingSessionLocal
    wait_for_refinements(timeout=10.0)
    reset_flow_state()


def test_answer_returns_under_500ms_early_report_pending_and_final_marks_updated(
    async_client: tuple[TestClient, sessionmaker],
) -> None:
    """POST /answer returns <500ms with pending_llm, early report says pending, background updates marks."""
    client, SessionMaker = async_client
    started = start_assigned_session(client, "stu-async-1", "dbms-quick")
    session_id = started["session_id"]
    hdr = {"X-Session-Token": started["session_token"]}

    # First answer cleanly moves flow to DBMS-02.
    q1_resp = client.post(
        f"/session/{session_id}/answer",
        headers=hdr,
        json={
            "question_id": "DBMS-01",
            "transcript": (
                "Normalization reduces data redundancy and organizes data into related tables. "
                "It removes insertion, update, and deletion anomalies using normal forms like 1NF, 2NF, and 3NF."
            ),
            "duration_seconds": 16.0,
        },
    )
    assert q1_resp.status_code == 200
    assert q1_resp.json()["next_question_id"] == "DBMS-02"
    assert q1_resp.json()["refinement_status"] == "finalized"

    # Second answer (DBMS-02) has 3 borderline concepts (c1, c3, c4); gate LLM call cleanly.
    llm_entered = threading.Event()
    allow_llm_finish = threading.Event()

    def gated_batch_chat(**kwargs: object) -> dict[str, dict[str, str]]:
        llm_entered.set()
        allow_llm_finish.wait(timeout=10.0)
        return {
            "message": {
                "content": json.dumps(
                    [
                        {"id": "c1", "covered": True, "reason": "explains all or nothing"},
                        {"id": "c3", "covered": True, "reason": "hides uncommitted writes"},
                        {"id": "c4", "covered": True, "reason": "survives unexpected shutdown"},
                    ]
                )
            }
        }

    borderline_transcript = (
        "All parts of an operation finish together or the whole thing cancels cleanly. "
        "Rules on the stored records always remain valid. "
        "Simultaneous callers cannot read half-done writes, and confirmed edits survive unexpected shutdowns."
    )

    with (
        patch(
            "app.scorer.router.route_request",
            return_value={"routed_to": "full_llm", "reasoning": "test", "latency_ms": 0.1},
        ),
        patch("app.scorer.ollama.Client") as mock_client_cls,
    ):
        mock_client_cls.return_value.chat.side_effect = gated_batch_chat

        try:
            t0 = time.perf_counter()
            ans_resp = client.post(
                f"/session/{session_id}/answer",
                headers=hdr,
                json={
                    "question_id": "DBMS-02",
                    "transcript": borderline_transcript,
                    "duration_seconds": 24.0,
                },
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            assert ans_resp.status_code == 200
            assert elapsed_ms < 500.0, f"POST /answer took {elapsed_ms:.1f} ms (>= 500 ms)"

            ans_body = ans_resp.json()
            assert ans_body["refinement_status"] == "pending"
            assert ans_body["llm_refined"] is False
            assert ans_body["subject_score"] == 3.0
            pending_vias = {
                c["id"]: c["via"] for c in ans_body["concepts"] if c["via"] == "pending_llm"
            }
            assert set(pending_vias.keys()) == {"c1", "c3", "c4"}

            # Ensure background worker is actively in flight and early report says pending.
            assert llm_entered.wait(timeout=5.0)
            early_report = client.get(f"/session/{session_id}/report").json()
            assert early_report["refinement_status"] == "pending"
            assert early_report["llm_refined"] is False
            assert early_report["per_question"][1]["refinement_status"] == "pending"
            assert early_report["per_question"][1]["marks"] == 3.0

            early_html = client.get(f"/session/{session_id}/report.html").text
            assert "pending" in early_html.lower()
            assert "refining..." in early_html.lower()

            sessions_list = client.get("/sessions").json()
            assert sessions_list[0]["refinement_status"] == "pending"
        finally:
            allow_llm_finish.set()
            assert wait_for_refinements(timeout=10.0)

    final_report = client.get(f"/session/{session_id}/report").json()
    assert final_report["refinement_status"] == "finalized"
    assert final_report["llm_refined"] is True
    assert final_report["llm_refined_answers"] == ["DBMS-02"]
    assert final_report["per_question"][0]["llm_refined"] is False
    assert final_report["per_question"][1]["refinement_status"] == "finalized"
    assert final_report["per_question"][1]["llm_refined"] is True
    assert final_report["per_question"][1]["marks"] == 5.0
    assert final_report["subject_score_total"] == 10.0

    # Verify DB Answer row and stored Session.report_json snapshot.
    db = SessionMaker()
    try:
        stored_ans = db.get(AnswerModel, ans_body["answer_id"])
        assert stored_ans is not None
        assert stored_ans.subject_score == 5.0
        assert stored_ans.refinement_status == "finalized"
        assert stored_ans.llm_refined is True
        concepts_data = json.loads(stored_ans.concepts_json or "[]")
        for cid in ("c1", "c3", "c4"):
            matched = next(c for c in concepts_data if c["id"] == cid)
            assert matched["via"] == "llm_refined"

        stored_session = db.get(SessionModel, session_id)
        assert stored_session is not None
        assert stored_session.report_json is not None
        saved_snapshot = json.loads(stored_session.report_json)
        assert saved_snapshot["refinement_status"] == "finalized"
        assert saved_snapshot["subject_score_total"] == 10.0
    finally:
        db.close()


def test_background_refinement_fallbacks_when_router_busy_or_llm_down(
    async_client: tuple[TestClient, sessionmaker],
) -> None:
    """Router similarity_fallback or Ollama outage finalizes via similarity rules cleanly."""
    client, _ = async_client
    borderline_text = (
        "All parts of an operation finish together or the whole thing cancels cleanly. "
        "Rules on the stored records always remain valid. "
        "Simultaneous callers cannot read half-done writes, and confirmed edits survive unexpected shutdowns."
    )

    # Case A: Router forces similarity_fallback.
    s1_start = start_assigned_session(client, "stu-fb-1", "DBMS-02,DBMS-01")
    s1 = s1_start["session_id"]
    with patch(
        "app.scorer.router.route_request",
        return_value={"routed_to": "similarity_fallback", "reasoning": "high load", "latency_ms": 0.1},
    ):
        r1 = client.post(
            f"/session/{s1}/answer",
            headers={"X-Session-Token": s1_start["session_token"]},
            json={"question_id": "DBMS-02", "transcript": borderline_text, "duration_seconds": 20.0},
        )
        assert r1.status_code == 200
        assert wait_for_refinements(timeout=10.0)

    rep1 = client.get(f"/session/{s1}/report").json()
    assert rep1["refinement_status"] == "finalized"
    assert rep1["llm_refined"] is False
    assert rep1["llm_refined_answers"] == []
    assert rep1["subject_score_total"] == 3.0

    # Case B: Router says full_llm, but Ollama server raises ConnectionError.
    s2_start = start_assigned_session(client, "stu-fb-2", "DBMS-02,DBMS-01")
    s2 = s2_start["session_id"]
    with (
        patch(
            "app.scorer.router.route_request",
            return_value={"routed_to": "full_llm", "reasoning": "ok", "latency_ms": 0.1},
        ),
        patch("app.scorer.ollama.Client") as mock_client_cls,
    ):
        mock_client_cls.return_value.chat.side_effect = ConnectionError("Ollama unreachable")
        r2 = client.post(
            f"/session/{s2}/answer",
            headers={"X-Session-Token": s2_start["session_token"]},
            json={"question_id": "DBMS-02", "transcript": borderline_text, "duration_seconds": 20.0},
        )
        assert r2.status_code == 200
        assert wait_for_refinements(timeout=10.0)

    rep2 = client.get(f"/session/{s2}/report").json()
    assert rep2["refinement_status"] == "finalized"
    assert rep2["llm_refined"] is False
    assert rep2["llm_refined_answers"] == []
    assert rep2["subject_score_total"] == 3.0
