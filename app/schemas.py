"""Pydantic request and response schemas for the API skeleton."""

from typing import Any

from pydantic import BaseModel, Field


class SessionStartRequest(BaseModel):
    """Request payload to start a new proctoring session."""

    candidate_id: str = Field(..., min_length=1, description="Unique candidate identifier.")
    subject: str = Field(default="general", min_length=1, description="Viva subject name.")


class SessionStartResponse(BaseModel):
    """Response payload returned when a session is initialized."""

    session_id: str
    status: str
    message: str


class SessionEventRequest(BaseModel):
    """Request payload representing a proctoring or viva event."""

    event_type: str = Field(..., min_length=1, description="Type of event submitted.")
    payload: dict[str, Any] = Field(default_factory=dict, description="Optional event metadata.")


class SessionEventResponse(BaseModel):
    """Response payload acknowledging an ingested session event."""

    session_id: str
    event_type: str
    status: str
    message: str


class SessionReportResponse(BaseModel):
    """Response payload for a consolidated session report."""

    session_id: str
    status: str
    message: str


class RouterStatusResponse(BaseModel):
    """Response payload describing adaptive resource router status."""

    status: str
    message: str
