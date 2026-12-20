"""Shared pytest helpers for creating student assignments and starting access-coded sessions."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient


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
