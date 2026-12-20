"""Shared pytest fixtures and helpers for authenticated instructor and coded student sessions."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.auth import reset_login_rate_limiter

TEST_INSTRUCTOR_PASSWORD = "test-instructor-password"
DEFAULT_FACE_BYTES = Path("tests/assets/normal_face.jpg").read_bytes()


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
    custom_code: str | None = None,
) -> str:
    """Create a student assignment via /api/students with valid 1-face photo and return issued code."""
    data: dict[str, str] = {
        "student_id": student_id,
        "name": name or f"Student {student_id}",
        "question_set_id": question_set_id,
    }
    if custom_code:
        data["access_code"] = custom_code
    resp = client.post(
        "/api/students",
        data=data,
        files={"enrollment_photo": ("enroll.jpg", DEFAULT_FACE_BYTES, "image/jpeg")},
    )
    if resp.status_code == 201:
        return str(resp.json()["issued_access_code"])
    if resp.status_code == 409:
        regen = client.post(f"/api/students/{student_id}/regenerate-code")
        if regen.status_code == 200:
            return str(regen.json()["issued_access_code"])
    raise AssertionError(f"Failed to assign access code for {student_id}: {resp.status_code} {resp.text}")


def start_assigned_session(
    client: TestClient,
    student_id: str,
    question_set_id: str = "dbms-quick",
    name: str | None = None,
) -> dict[str, Any]:
    """Assign student with reference photo, verify matching live frame, and return session payload."""
    code = assign_student_code(
        client,
        student_id=student_id,
        question_set_id=question_set_id,
        name=name,
    )
    resp = client.post(
        "/session/start",
        data={"student_id": student_id, "access_code": code},
        files={"frame": ("cam.jpg", DEFAULT_FACE_BYTES, "image/jpeg")},
    )
    assert resp.status_code == 200, f"Unexpected start failure: {resp.status_code} {resp.text}"
    return resp.json()
