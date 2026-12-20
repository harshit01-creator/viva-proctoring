"""Shared pytest fixtures and helpers for authenticated instructor and coded student sessions."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.auth import reset_login_rate_limiter

TEST_INSTRUCTOR_PASSWORD = "test-instructor-password"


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


def assign_student_code(
    client: TestClient,
    student_id: str,
    question_set_id: str = "dbms-quick",
    name: str | None = None,
) -> str:
    """Create a student assignment via /api/students (or return existing unused code)."""
    resp = client.post(
        "/api/students",
        json={
            "student_id": student_id,
            "name": name or f"Student {student_id}",
            "question_set_id": question_set_id,
        },
    )
    if resp.status_code == 201:
        return str(resp.json()["access_code"])
    existing = client.get("/api/students").json()
    for row in existing:
        if row["student_id"] == student_id and row.get("access_code"):
            return str(row["access_code"])
    raise AssertionError(f"Failed to assign access code for {student_id}: {resp.status_code} {resp.text}")


def start_assigned_session(
    client: TestClient,
    student_id: str,
    question_set_id: str = "dbms-quick",
    name: str | None = None,
) -> dict[str, Any]:
    """Create an assignment if needed and start a JSON session using its one-time access code."""
    code = assign_student_code(
        client,
        student_id=student_id,
        question_set_id=question_set_id,
        name=name,
    )
    resp = client.post("/session/start", json={"access_code": code})
    assert resp.status_code == 200, f"Unexpected start failure: {resp.status_code} {resp.text}"
    return resp.json()
