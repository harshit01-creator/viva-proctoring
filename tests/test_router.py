"""Load-simulation and API tests for the Adaptive Resource Router (Module 6)."""

import asyncio
import json
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.router import (
    AdaptiveRouter,
    RouterConfig,
    default_router,
    load_router_config,
    route_request,
)
from tests.conftest import login_instructor


def _mock_psutil(ram_percent: float, cpu_percent: float):
    """Context manager mocking psutil RAM and CPU readings."""
    vm_patch = patch(
        "app.router.psutil.virtual_memory",
        return_value=SimpleNamespace(percent=ram_percent),
    )
    cpu_patch = patch(
        "app.router.psutil.cpu_percent",
        return_value=cpu_percent,
    )
    return vm_patch, cpu_patch


@pytest.mark.parametrize(
    ("ram", "cpu", "expected_route"),
    [
        (35.0, 25.0, "full_llm"),
        (69.9, 69.9, "full_llm"),
        (70.0, 40.0, "similarity_fallback"),
        (50.0, 78.5, "similarity_fallback"),
        (85.0, 85.0, "similarity_fallback"),
        (85.1, 40.0, "queue"),
        (55.0, 91.0, "queue"),
    ],
)
def test_load_simulation_routes_correctly(
    ram: float,
    cpu: float,
    expected_route: str,
) -> None:
    """Mocked psutil load levels select full_llm, similarity_fallback, or queue."""
    router = AdaptiveRouter(config=RouterConfig(), session_counter=lambda: 2)
    vm_patch, cpu_patch = _mock_psutil(ram, cpu)
    with vm_patch, cpu_patch:
        result = router.route_request("answer_scoring")

    assert result["routed_to"] == expected_route
    assert isinstance(result["reasoning"], str) and len(result["reasoning"]) > 0
    assert isinstance(result["latency_ms"], float) and result["latency_ms"] >= 0.0


def test_module_level_route_request_signature() -> None:
    """Module-level route_request(task_type) returns expected keys and valid route."""
    vm_patch, cpu_patch = _mock_psutil(42.0, 30.0)
    with vm_patch, cpu_patch, patch("app.router._count_active_sessions", return_value=1):
        result = route_request("llm_judge")

    assert set(result.keys()) == {"routed_to", "reasoning", "latency_ms"}
    assert result["routed_to"] == "full_llm"


def test_cache_route_and_lru_eviction() -> None:
    """Same question with similar answer hits LRU cache and respects max_size eviction."""
    cfg = RouterConfig(cache_max_size=2, cache_similarity_threshold=0.85)
    router = AdaptiveRouter(config=cfg, session_counter=lambda: 1)

    q1 = "What is a deadlock?"
    a1 = "A deadlock occurs when processes wait forever for resources held by each other."
    q2 = "What is paging?"
    a2 = "Paging divides memory into fixed size frames and pages."
    q3 = "What is a semaphore?"
    a3 = "A semaphore is a synchronization primitive using a counter."

    router.cache.put(q1, a1, {"score": 5})
    router.cache.put(q2, a2, {"score": 4})

    # Even under high CPU/RAM load, a similar answer for q1 should hit cache
    # and refresh q1 to MRU so q2 becomes the LRU entry.
    vm_patch, cpu_patch = _mock_psutil(95.0, 95.0)
    with vm_patch, cpu_patch:
        hit_result = router.route_request(
            "answer_scoring",
            question=q1,
            answer="A deadlock happens when processes wait forever for resources held by each other.",
        )
    assert hit_result["routed_to"] == "cache"

    # Adding q3 evicts q2 (LRU), keeping q1 and q3.
    router.cache.put(q3, a3, {"score": 5})
    assert len(router.cache) == 2
    hit_q1, _, _ = router.cache.lookup(q1, a1)
    hit_q2, _, _ = router.cache.lookup(q2, a2)
    assert hit_q1 is True
    assert hit_q2 is False


def test_custom_config_file_overrides_thresholds(tmp_path: Path) -> None:
    """Router reads thresholds and queue settings from a JSON config file."""
    cfg_path = tmp_path / "router_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "full_llm_max_ram_percent": 50.0,
                "full_llm_max_cpu_percent": 50.0,
                "fallback_max_ram_percent": 65.0,
                "fallback_max_cpu_percent": 65.0,
                "queue_max_wait_seconds": 0.25,
                "decision_history_limit": 5,
            }
        ),
        encoding="utf-8",
    )

    loaded = load_router_config(cfg_path)
    router = AdaptiveRouter(config=loaded, session_counter=lambda: 0)

    vm_patch, cpu_patch = _mock_psutil(60.0, 40.0)
    with vm_patch, cpu_patch:
        result = router.route_request("answer_scoring")
    assert result["routed_to"] == "similarity_fallback"

    vm_patch_hi, cpu_patch_hi = _mock_psutil(66.0, 40.0)
    with vm_patch_hi, cpu_patch_hi:
        hi_result = router.route_request("answer_scoring")
    assert hi_result["routed_to"] == "queue"


def test_async_queue_respects_max_wait() -> None:
    """enqueue_task executes fast work and times out if work exceeds max wait."""
    cfg = RouterConfig(queue_max_wait_seconds=0.05, queue_max_size=2)
    router = AdaptiveRouter(config=cfg, session_counter=lambda: 1)

    async def fast_work() -> str:
        await asyncio.sleep(0.005)
        return "done"

    async def slow_work() -> str:
        await asyncio.sleep(0.2)
        return "too_late"

    assert asyncio.run(router.enqueue_task(fast_work)) == "done"
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(router.enqueue_task(slow_work))
    assert router.get_queue_length() == 0


@pytest.fixture()
def router_client() -> Generator[TestClient, None, None]:
    """Provide TestClient with a clean router history before each test."""
    with default_router._history_lock:
        default_router._history.clear()
    app = create_app()
    with TestClient(app) as client:
        login_instructor(client)
        yield client


def test_get_router_status_returns_metrics_and_last_20_decisions(
    router_client: TestClient,
) -> None:
    """GET /router/status returns live psutil metrics and at most 20 recent decisions."""
    vm_patch, cpu_patch = _mock_psutil(48.5, 32.0)
    with vm_patch, cpu_patch, patch("app.router._count_active_sessions", return_value=3):
        for idx in range(25):
            route_request(f"task-{idx}")

        response = router_client.get("/router/status")

    assert response.status_code == 200
    body = response.json()
    assert body["metrics"]["ram_percent"] == 48.5
    assert body["metrics"]["cpu_percent"] == 32.0
    assert body["metrics"]["active_sessions"] == 3
    assert body["metrics"]["queue_length"] == 0

    decisions = body["recent_decisions"]
    assert len(decisions) == 20
    assert decisions[0]["task_type"] == "task-5"
    assert decisions[-1]["task_type"] == "task-24"
    assert decisions[-1]["routed_to"] == "full_llm"
