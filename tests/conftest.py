"""Shared pytest fixtures and helpers for authenticated instructor and ID-gated student sessions."""

from __future__ import annotations

import json
from collections.abc import Generator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.auth import reset_login_rate_limiter
from app.models import Question, QuestionSet

TEST_INSTRUCTOR_PASSWORD = "test-instructor-password"
FIXTURES_DIR = Path("tests/fixtures")
ASSETS_DIR = FIXTURES_DIR / "assets"
DEFAULT_FACE_BYTES = (ASSETS_DIR / "normal_face.jpg").read_bytes()


def seed_fixture_question_bank(db: Session) -> None:
    """Populate SQLite QuestionSet and Question tables from tests/fixtures/ for test suites."""
    bank = json.loads((FIXTURES_DIR / "question_bank.json").read_text(encoding="utf-8"))
    sets_cfg = json.loads((FIXTURES_DIR / "question_sets.json").read_text(encoding="utf-8"))
    by_qid = {str(item["q_id"]): item for item in bank}
    now = datetime.now(timezone.utc)

    for set_id, meta in sets_cfg.items():
        if db.get(QuestionSet, set_id) is None:
            db.add(
                QuestionSet(
                    id=set_id,
                    label=str(meta.get("label") or set_id),
                    shuffle=bool(meta.get("shuffle", False)),
                    created_at=now,
                )
            )
            db.flush()
        existing = {
            r.q_id
            for r in db.query(Question).filter(Question.question_set_id == set_id).all()
        }
        qids = meta.get("questions") or [str(item["q_id"]) for item in bank]
        for idx, qid in enumerate(qids):
            if qid in existing or qid not in by_qid:
                continue
            item = by_qid[qid]
            db.add(
                Question(
                    q_id=qid,
                    question_set_id=set_id,
                    order_index=idx,
                    question=str(item["question"]),
                    max_marks=float(item.get("max_marks", 5.0)),
                    model_answer=item.get("model_answer"),
                    concepts_json=json.dumps(item.get("concepts") or []),
                )
            )
    db.commit()


@pytest.fixture(autouse=True)
def _default_test_instructor_env(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Provide a deterministic test instructor password and clean login limiter per test."""
    monkeypatch.setenv("VIVA_INSTRUCTOR_PASSWORD", TEST_INSTRUCTOR_PASSWORD)
    reset_login_rate_limiter()
    yield
    reset_login_rate_limiter()


def login_instructor(
    client: TestClient,
    password: str = TEST_INSTRUCTOR_PASSWORD,
) -> TestClient:
    """Sign into an isolated TestClient as the instructor so its cookie jar holds the session."""
    resp = client.post("/login", json={"password": password})
    assert resp.status_code == 200, f"Instructor login failed: {resp.status_code} {resp.text}"
    return client


def assign_student(
    client: TestClient,
    student_id: str,
    question_set_id: str = "dbms-quick",
    name: str | None = None,
) -> str:
    """Create a student assignment via /api/students with valid 1-face photo and return student_id."""
    data: dict[str, str] = {
        "student_id": student_id,
        "name": name or f"Student {student_id}",
        "question_set_id": question_set_id,
    }
    resp = client.post(
        "/api/students",
        data=data,
        files={"enrollment_photo": ("enroll.jpg", DEFAULT_FACE_BYTES, "image/jpeg")},
    )
    if resp.status_code in (201, 409):
        return student_id
    raise AssertionError(f"Failed to assign student {student_id}: {resp.status_code} {resp.text}")


assign_student_code = assign_student


def start_assigned_session(
    client: TestClient,
    student_id: str,
    question_set_id: str = "dbms-quick",
    name: str | None = None,
) -> dict[str, Any]:
    """Assign student with reference photo, verify matching live frame by ID, and return session payload."""
    assign_student(
        client,
        student_id=student_id,
        question_set_id=question_set_id,
        name=name,
    )
    resp = client.post(
        "/session/start",
        data={"student_id": student_id},
        files={"frame": ("cam.jpg", DEFAULT_FACE_BYTES, "image/jpeg")},
    )
    assert resp.status_code == 200, f"Unexpected start failure: {resp.status_code} {resp.text}"
    return resp.json()
