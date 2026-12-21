"""FastAPI application entrypoint with CORS, database setup, warm-up, and routers."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import ollama

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from app.auth import validate_startup_security_config
from app.database import init_db
from app.identity import _get_face_analyzer, load_identity_config
from app.monitor import _get_face_landmarker, _get_yolo_model, load_monitor_config
from app.routers.auth_routes import router as auth_router
from app.routers.config_routes import router as config_router
from app.routers.dashboard import router as dashboard_router
from app.routers.questions import router as questions_router
from app.routers.router_status import router as router_status_router
from app.routers.session import router as session_router
from app.routers.student_portal import router as student_portal_router
from app.routers.students import router as students_router
from app.routers.v1 import router as v1_router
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
    """Enforce startup security config, initialize SQLite schema, and warm up local models."""
    logging.basicConfig(level=logging.INFO)
    validate_startup_security_config()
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
        docs_url=None,
        redoc_url=None,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(auth_router)
    application.include_router(student_portal_router)
    application.include_router(session_router)
    application.include_router(router_status_router)
    application.include_router(dashboard_router)
    application.include_router(students_router)
    application.include_router(questions_router)
    application.include_router(config_router)
    application.include_router(v1_router)

    static_dir = Path("app/static")
    static_dir.mkdir(parents=True, exist_ok=True)
    application.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    incidents_dir = Path("data/incidents")
    incidents_dir.mkdir(parents=True, exist_ok=True)

    @application.get("/docs", include_in_schema=False)
    def offline_swagger_ui() -> HTMLResponse:
        """Serve Swagger UI from local bundled static assets with zero external CDN requests."""
        return get_swagger_ui_html(
            openapi_url=application.openapi_url or "/openapi.json",
            title=f"{application.title} - Swagger UI",
            swagger_js_url="/static/swagger/swagger-ui-bundle.js",
            swagger_css_url="/static/swagger/swagger-ui.css",
            swagger_favicon_url="",
        )

    @application.get("/redoc", include_in_schema=False)
    def offline_redoc_redirect() -> RedirectResponse:
        """Redirect ReDoc to offline Swagger UI to avoid external Google Fonts/CDN links."""
        return RedirectResponse(url="/docs")

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health_check() -> HealthResponse:
        """Return service health status."""
        return HealthResponse(status="ok")

    return application


app = create_app()
