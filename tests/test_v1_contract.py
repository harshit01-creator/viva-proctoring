"""Tests for official PS1 and PS5 /api/v1 contract endpoints, scenarios, and benchmark."""

from __future__ import annotations

import base64
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.flow import reset_flow_state
from app.identity import IdentityConfig
from app.main import create_app
from app.monitor import MonitorConfig, reset_session_state
from app.report import ReportConfig
from app.router import AdaptiveRouter
from app.router_v1 import RouterSimConfig, get_contract_resource_status, route_contract_request
from scripts.export_openapi import export_openapi_specs
from scripts.router_benchmark import run_benchmark
from scripts.simulate_conditions import apply_scenario, build_scenario_config

from tests.conftest import seed_fixture_question_bank

ASSETS_DIR = Path("tests/fixtures/assets")


@pytest.fixture()
def v1_client(
    tmp_path: Path,
) -> Generator[tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig], None, None]:
    """Isolated TestClient without instructor login for testing public /api/v1 contract endpoints."""
    reset_session_state()
    reset_flow_state()
    db_file = tmp_path / "test_v1_contract.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    with TestingSessionLocal() as db:
        seed_fixture_question_bank(db)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    id_cfg = IdentityConfig(uploads_dir=str(tmp_path / "uploads"))
    mon_cfg = MonitorConfig(incidents_dir=str(tmp_path / "incidents"))
    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    with TestClient(test_app) as client:
        yield client, TestingSessionLocal, id_cfg, mon_cfg
    reset_session_state()
    reset_flow_state()


def test_v1_health_exact_shape(
    v1_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """GET /api/v1/health returns exact {'status': 'ok'} shape."""
    client, _, _, _ = v1_client
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_v1_ps5_start_event_and_exact_report_contract(
    v1_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """PS5 /api/v1/session/start, /event (malpractice_flag/answer/transcript), and /report match contract shapes."""
    client, _, id_cfg, mon_cfg = v1_client
    face_b64 = base64.b64encode((ASSETS_DIR / "normal_face.jpg").read_bytes()).decode("ascii")
    two_b64 = base64.b64encode((ASSETS_DIR / "two_faces.jpg").read_bytes()).decode("ascii")

    with (
        patch("app.routers.v1.load_identity_config", return_value=id_cfg),
        patch("app.routers.v1.load_monitor_config", return_value=mon_cfg),
        patch("app.routers.v1.load_report_config", return_value=ReportConfig(contract_mode=True)),
    ):
        # 1. Start without access code with matching base64 enrollment_photo + frame -> verified=true
        start_ok = client.post(
            "/api/v1/session/start",
            json={
                "student_id": "22PS5_01",
                "question_set_id": "dbms-quick",
                "enrollment_photo": face_b64,
                "frame": face_b64,
            },
        )
        assert start_ok.status_code == 200, start_ok.text
        s_body = start_ok.json()
        assert set(s_body.keys()) == {"session_id", "identity_verified"}
        assert s_body["identity_verified"] is True
        sid = s_body["session_id"]

        # 2. Mismatch / no photo returns HTTP 200 with identity_verified=false
        start_fail = client.post(
            "/api/v1/session/start",
            json={
                "student_id": "22PS5_02",
                "question_set_id": "dbms-quick",
                "enrollment_photo": face_b64,
                "frame": two_b64,
            },
        )
        assert start_fail.status_code == 200
        assert set(start_fail.json().keys()) == {"session_id", "identity_verified"}
        assert start_fail.json()["identity_verified"] is False

        # 3. Malpractice flag with image
        ev_flag = client.post(
            f"/api/v1/session/{sid}/event",
            json={
                "type": "malpractice_flag",
                "payload": {"kind": "cell_phone", "confidence": 0.78, "image": face_b64},
                "timestamp": "2026-12-20T12:00:00Z",
            },
        )
        assert ev_flag.status_code == 200, ev_flag.text

        # 4. Transcript event stores text without corrupting answer averages
        ev_tr = client.post(
            f"/api/v1/session/{sid}/event",
            json={
                "type": "transcript",
                "payload": {"text": "Preliminary partial speech note."},
                "timestamp": "2026-12-20T12:00:05Z",
            },
        )
        assert ev_tr.status_code == 200

        # 5. Answer event scores via existing scorer
        ev_ans = client.post(
            f"/api/v1/session/{sid}/event",
            json={
                "type": "answer",
                "payload": {
                    "question_id": "DBMS-01",
                    "text": "Normalization reduces data redundancy by organizing attributes into related tables using 1NF 2NF 3NF and removing insertion update deletion anomalies.",
                    "duration_seconds": 12.0,
                },
                "timestamp": "2026-12-20T12:00:20Z",
            },
        )
        assert ev_ans.status_code == 200, ev_ans.text

        # 6. GET /api/v1/session/{id}/report exact contract keys
        rep = client.get(f"/api/v1/session/{sid}/report")
        assert rep.status_code == 200
        rj = rep.json()
        assert set(rj.keys()) == {"subject_score", "communication_score", "flags", "details"}
        assert isinstance(rj["subject_score"], float) and rj["subject_score"] > 0.0
        assert isinstance(rj["communication_score"], float) and rj["communication_score"] > 0.0
        assert rj["flags"] == [{"type": "cell_phone", "timestamp": "2026-12-20T12:00:00Z"}]
        assert len(rj["details"]["transcripts"]) == 1

    # Strict mode check: contract_mode=false enforces roster ID + face verification (unknown ID -> 404)
    with patch("app.routers.v1.load_report_config", return_value=ReportConfig(contract_mode=False)):
        strict = client.post(
            "/api/v1/session/start",
            json={"student_id": "22STRICT", "question_set_id": "dbms-quick"},
        )
        assert strict.status_code == 404
        assert strict.json()["detail"]["message"] == "ID not found"


def test_v1_ps1_route_resource_status_and_scenarios(
    v1_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
    tmp_path: Path,
) -> None:
    """PS1 /api/v1/route maps routes properly, simulates cloud_api + resource-status cleanly."""
    client, _, _, _ = v1_client

    status_resp = client.get("/api/v1/resource-status")
    assert status_resp.status_code == 200
    st = status_resp.json()
    assert set(st.keys()) == {"ram_available_mb", "cpu_load_pct", "bandwidth_kbps", "api_quota_remaining", "source"}
    assert "simulated" in st["source"]

    rtr = AdaptiveRouter(session_counter=lambda: 1)
    # Normal: high complexity -> simulated cloud_api; low complexity -> local_model; repeat -> cache
    norm_cfg = build_scenario_config("normal", RouterSimConfig())
    norm_cfg = norm_cfg.model_copy(update={"simulated_ram_percent": 40.0, "simulated_cpu_load_pct": 20.0})

    res_high = route_contract_request(
        "r-high",
        "Compare B+ tree vs hash indexing architecture and deadlock trade-offs.",
        complexity_hint="high",
        router=rtr,
        sim_config=norm_cfg,
    )
    assert res_high["routed_to"] == "cloud_api"
    assert res_high["estimated_cost"] > 0.0
    assert "simulated" in res_high["reasoning"].lower()

    res_low = route_contract_request(
        "r-low",
        "What is 1NF?",
        complexity_hint="low",
        router=rtr,
        sim_config=norm_cfg,
    )
    assert res_low["routed_to"] == "local_model"
    assert res_low["estimated_cost"] == 0.0

    res_cache = route_contract_request(
        "r-low-2",
        "What is 1NF?",
        complexity_hint="low",
        router=rtr,
        sim_config=norm_cfg,
    )
    assert res_cache["routed_to"] == "cache"

    # Offline / quota exhausted -> high complexity falls back to local_model
    off_cfg = build_scenario_config("offline", RouterSimConfig()).model_copy(
        update={"simulated_ram_percent": 40.0, "simulated_cpu_load_pct": 20.0}
    )
    res_off = route_contract_request(
        "r-off",
        "Compare MVCC isolation levels across distributed transactions.",
        complexity_hint="high",
        router=AdaptiveRouter(session_counter=lambda: 1),
        sim_config=off_cfg,
    )
    assert res_off["routed_to"] == "local_model"

    # Critical load (>85% RAM/CPU) maps internal queue -> offline_fallback with explanation
    crit_cfg = norm_cfg.model_copy(update={"simulated_ram_percent": 92.0, "simulated_cpu_load_pct": 88.0})
    res_crit = route_contract_request(
        "r-crit",
        "What is a foreign key?",
        complexity_hint="low",
        router=AdaptiveRouter(session_counter=lambda: 1),
        sim_config=crit_cfg,
    )
    assert res_crit["routed_to"] == "offline_fallback"
    assert "queue" in res_crit["reasoning"].lower()

    # Scenario script writes cleanly to custom config path
    cfg_file = tmp_path / "sim.json"
    out = apply_scenario("bandwidth_drop", config_path=cfg_file, dry_run=False)
    assert out["resource_status"]["bandwidth_kbps"] == 180.0
    assert "simulated" in get_contract_resource_status(sim_config=build_scenario_config("quota_exhausted"))["source"]

    # HTTP /api/v1/route exact shape
    http_route = client.post(
        "/api/v1/route",
        json={"request_id": "http-1", "query": "Define normalization", "complexity_hint": "low"},
    )
    assert http_route.status_code == 200
    assert set(http_route.json().keys()) == {"request_id", "routed_to", "reasoning", "latency_ms", "estimated_cost"}


def test_router_benchmark_and_openapi_yaml_export(tmp_path: Path) -> None:
    """Router benchmark runs >=100 prompts across scenarios and OpenAPI YAML covers /api/v1."""
    bench = run_benchmark()
    assert bench["workload_size"] >= 100
    assert len(bench["scenarios"]) == 5
    for row in bench["scenarios"]:
        assert row["oracle_agreement_pct"] == 100.0
        assert sum(row["route_distribution"].values()) == bench["workload_size"]

    jp, yp = export_openapi_specs(docs_dir=tmp_path)
    assert jp.is_file() and yp.is_file()
    parsed = yaml.safe_load(yp.read_text(encoding="utf-8"))
    assert "/api/v1/health" in parsed["paths"]
    assert "/api/v1/route" in parsed["paths"]
    assert "/api/v1/session/start" in parsed["paths"]
