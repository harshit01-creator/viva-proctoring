"""FastAPI application entrypoint with CORS, database setup, and routers."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.database import init_db
from app.routers.dashboard import router as dashboard_router
from app.routers.router_status import router as router_status_router
from app.routers.session import router as session_router
from app.schemas import HealthResponse


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize SQLite schema when the application starts."""
    init_db()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    application = FastAPI(
        title="Offline Viva Proctoring System",
        version="0.1.0",
        description="CPU-only offline viva proctoring and automated evaluation API.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(session_router)
    application.include_router(router_status_router)
    application.include_router(dashboard_router)

    incidents_dir = Path("data/incidents")
    incidents_dir.mkdir(parents=True, exist_ok=True)
    application.mount("/incidents", StaticFiles(directory=str(incidents_dir)), name="incidents")

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health_check() -> HealthResponse:
        """Return service health status."""
        return HealthResponse(status="ok")

    return application


app = create_app()
