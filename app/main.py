"""FastAPI application entrypoint with initial stub endpoints."""

from uuid import uuid4

from fastapi import FastAPI

from app.schemas import (
    RouterStatusResponse,
    SessionEventRequest,
    SessionEventResponse,
    SessionReportResponse,
    SessionStartRequest,
    SessionStartResponse,
)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    application = FastAPI(
        title="Offline Viva Proctoring System",
        version="0.1.0",
        description="CPU-only offline viva proctoring and automated evaluation API.",
    )

    @application.post("/session/start", response_model=SessionStartResponse)
    def start_session(request: SessionStartRequest) -> SessionStartResponse:
        """Start a new viva proctoring session (stub)."""
        return SessionStartResponse(
            session_id=str(uuid4()),
            status="stub",
            message=f"Session start stub for candidate '{request.candidate_id}'.",
        )

    @application.post("/session/{session_id}/event", response_model=SessionEventResponse)
    def record_session_event(
        session_id: str,
        request: SessionEventRequest,
    ) -> SessionEventResponse:
        """Ingest a proctoring or answer event for a session (stub)."""
        return SessionEventResponse(
            session_id=session_id,
            event_type=request.event_type,
            status="stub",
            message="Session event stub.",
        )

    @application.get("/session/{session_id}/report", response_model=SessionReportResponse)
    def get_session_report(session_id: str) -> SessionReportResponse:
        """Retrieve the consolidated viva proctoring report for a session (stub)."""
        return SessionReportResponse(
            session_id=session_id,
            status="stub",
            message="Session report stub.",
        )

    @application.get("/router/status", response_model=RouterStatusResponse)
    def get_router_status() -> RouterStatusResponse:
        """Retrieve current adaptive resource router status (stub)."""
        return RouterStatusResponse(
            status="stub",
            message="Router status stub.",
        )

    return application


app = create_app()
