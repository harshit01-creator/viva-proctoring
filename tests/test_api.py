"""Tests for the FastAPI skeleton stub endpoints."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_start_session_stub() -> None:
    """POST /session/start returns a stub session payload with a generated ID."""
    response = client.post(
        "/session/start",
        json={"candidate_id": "cand-001", "subject": "operating_systems"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "stub"
    assert isinstance(body["session_id"], str) and len(body["session_id"]) > 0
    assert "cand-001" in body["message"]


def test_start_session_rejects_empty_candidate_id() -> None:
    """POST /session/start validates non-empty candidate_id."""
    response = client.post("/session/start", json={"candidate_id": ""})
    assert response.status_code == 422


def test_record_session_event_stub() -> None:
    """POST /session/{id}/event echoes session_id and event_type in stub mode."""
    response = client.post(
        "/session/sess-123/event",
        json={"event_type": "frame_check", "payload": {"frame_idx": 1}},
    )
    assert response.status_code == 200
    assert response.json() == {
        "session_id": "sess-123",
        "event_type": "frame_check",
        "status": "stub",
        "message": "Session event stub.",
    }


def test_get_session_report_stub() -> None:
    """GET /session/{id}/report returns the stub report payload."""
    response = client.get("/session/sess-123/report")
    assert response.status_code == 200
    assert response.json() == {
        "session_id": "sess-123",
        "status": "stub",
        "message": "Session report stub.",
    }


def test_get_router_status_stub() -> None:
    """GET /router/status returns the stub router payload."""
    response = client.get("/router/status")
    assert response.status_code == 200
    assert response.json() == {
        "status": "stub",
        "message": "Router status stub.",
    }
