"""FastAPI application entrypoint with CORS, database setup, warm-up, and routers."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import ollama

from app.database import init_db
from app.identity import _get_face_analyzer, load_identity_config
from app.monitor import _get_face_landmarker, _get_yolo_model, load_monitor_config
from app.routers.config_routes import router as config_router
from app.routers.dashboard import router as dashboard_router
from app.routers.router_status import router as router_status_router
from app.routers.session import router as session_router
from app.schemas import HealthResponse
from app.scorer import _get_language_tool, _get_minilm_model, load_scorer_config
from app.stt import _get_whisper_model

logger = logging.getLogger("viva_proctoring.startup")

_warmed_up = False


def warmup_models() -> float:
    """Pre-load all local AI models once at startup and run a tiny Ollama ping."""
    global _warmed_up
    if _warmed_up:
        return 0.0

    started = time.perf_counter()
    id_cfg = load_identity_config()
    mon_cfg = load_monitor_config()
    sco_cfg = load_scorer_config()

    _get_face_analyzer(id_cfg.model_name, id_cfg.det_size)
    _get_yolo_model(mon_cfg.yolo_model_path)
    _get_face_landmarker(mon_cfg.face_landmarker_path)
    _get_minilm_model(sco_cfg.minilm_model_name)
    _get_language_tool()
    _get_whisper_model()

    try:
        ollama_host = os.environ.get("OLLAMA_HOST", "").strip() or None
        client = ollama.Client(host=ollama_host, timeout=5.0)
        client.chat(
            model=sco_cfg.ollama_model,
            messages=[{"role": "user", "content": 'Reply JSON: {"ok": true}'}],
            format="json",
            options={"temperature": 0.0},
        )
    except Exception as exc:
        logger.warning("Startup Ollama warm-up skipped (unreachable): %s", exc)

    elapsed = round(time.perf_counter() - started, 2)
    _warmed_up = True
    logger.info("Startup model warm-up completed in %.2f s", elapsed)
    return elapsed


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize SQLite schema and warm up local models on startup."""
    logging.basicConfig(level=logging.INFO)
    init_db()
    if os.environ.get("VIVA_SKIP_WARMUP") != "1":
        warmup_models()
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
    application.include_router(config_router)

    incidents_dir = Path("data/incidents")
    incidents_dir.mkdir(parents=True, exist_ok=True)
    application.mount("/incidents", StaticFiles(directory=str(incidents_dir)), name="incidents")

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health_check() -> HealthResponse:
        """Return service health status."""
        return HealthResponse(status="ok")

    return application


app = create_app()
