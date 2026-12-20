"""Thin PS1 contract router wrapper supporting simulated cloud/network/quota conditions."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Literal

import psutil
from pydantic import BaseModel, Field

from app.router import AdaptiveRouter, default_router

DEFAULT_ROUTER_SIM_CONFIG_PATH = Path("data/router_sim_config.json")
ContractRouteTarget = Literal["local_model", "cloud_api", "offline_fallback", "cache"]
ComplexityLevel = Literal["low", "medium", "high"]

HIGH_COMPLEXITY_HINTS = frozenset(
    {
        "compare",
        "contrast",
        "architecture",
        "derive",
        "prove",
        "analyze",
        "trade-off",
        "tradeoff",
        "distributed",
        "deadlock",
        "concurrency",
        "serializability",
        "normalization",
        "explain",
    }
)


class RouterSimConfig(BaseModel):
    """Configuration for PS1 simulated bandwidth, API quota, and cloud pricing/latency."""

    active_scenario: str = Field(default="normal")
    bandwidth_kbps: float = Field(default=2500.0, ge=0.0)
    min_cloud_bandwidth_kbps: float = Field(default=500.0, ge=0.0)
    api_quota_remaining: int = Field(default=1000, ge=0)
    simulated_ram_available_mb: float | None = Field(default=None, ge=0.0)
    simulated_ram_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    simulated_cpu_load_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    cloud_model_name: str = Field(default="simulated-cloud-llm")
    cloud_base_cost_usd: float = Field(default=0.0002, ge=0.0)
    cloud_cost_per_1k_tokens_usd: float = Field(default=0.0015, ge=0.0)
    local_cost_per_request_usd: float = Field(default=0.0, ge=0.0)
    cloud_base_latency_ms: float = Field(default=380.0, ge=0.0)
    cloud_per_token_latency_ms: float = Field(default=1.4, ge=0.0)
    local_base_latency_ms: float = Field(default=140.0, ge=0.0)
    local_per_token_latency_ms: float = Field(default=3.2, ge=0.0)
    offline_fallback_latency_ms: float = Field(default=38.0, ge=0.0)
    cache_latency_ms: float = Field(default=1.8, ge=0.0)


def load_router_sim_config(
    config_path: Path = DEFAULT_ROUTER_SIM_CONFIG_PATH,
) -> RouterSimConfig:
    """Load PS1 simulated network/quota configuration from JSON."""
    if not config_path.exists():
        return RouterSimConfig()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return RouterSimConfig.model_validate(raw)


def save_router_sim_config(
    config: RouterSimConfig,
    config_path: Path = DEFAULT_ROUTER_SIM_CONFIG_PATH,
) -> RouterSimConfig:
    """Persist PS1 simulated network/quota configuration to JSON."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config.model_dump(), indent=2) + "\n", encoding="utf-8")
    return config


def estimate_query_complexity(
    query: str,
    complexity_hint: str | None = None,
) -> ComplexityLevel:
    """Classify query complexity from explicit hint or lightweight token/keyword heuristics."""
    if complexity_hint is not None:
        normalized = complexity_hint.strip().lower()
        if normalized in ("low", "medium", "high"):
            return normalized  # type: ignore[return-value]
    tokens = re.findall(r"[A-Za-z0-9'-]+", query.lower())
    hint_hits = sum(1 for tok in tokens if tok in HIGH_COMPLEXITY_HINTS)
    if len(tokens) >= 16 or hint_hits >= 2 or (hint_hits >= 1 and len(tokens) >= 8):
        return "high"
    if len(tokens) >= 6 or hint_hits >= 1:
        return "medium"
    return "low"


def estimate_tokens(query: str, complexity: ComplexityLevel) -> int:
    """Estimate combined prompt + completion token count for simulated cost/latency accounting."""
    prompt_tokens = max(8, int(len(query.split()) * 1.35))
    completion_tokens = {"low": 40, "medium": 95, "high": 180}[complexity]
    return prompt_tokens + completion_tokens


def compute_simulated_cloud_cost(tokens: int, sim_cfg: RouterSimConfig) -> float:
    """Compute simulated USD API cost from the configurable price table."""
    return round(
        sim_cfg.cloud_base_cost_usd + (tokens / 1000.0) * sim_cfg.cloud_cost_per_1k_tokens_usd,
        6,
    )


def get_contract_resource_status(
    router: AdaptiveRouter | None = None,
    sim_config: RouterSimConfig | None = None,
) -> dict[str, Any]:
    """Return RAM/CPU from psutil (or simulated override) alongside simulated bandwidth/quota."""
    rtr = router or default_router
    sim_cfg = sim_config or load_router_sim_config()
    vm = psutil.virtual_memory()
    live_metrics = rtr.collect_metrics()

    ram_available_mb = (
        float(sim_cfg.simulated_ram_available_mb)
        if sim_cfg.simulated_ram_available_mb is not None
        else round(float(vm.available) / (1024.0 * 1024.0), 2)
    )
    cpu_load_pct = (
        float(sim_cfg.simulated_cpu_load_pct)
        if sim_cfg.simulated_cpu_load_pct is not None
        else float(live_metrics["cpu_percent"])
    )
    return {
        "ram_available_mb": round(ram_available_mb, 2),
        "cpu_load_pct": round(cpu_load_pct, 2),
        "bandwidth_kbps": round(float(sim_cfg.bandwidth_kbps), 2),
        "api_quota_remaining": int(sim_cfg.api_quota_remaining),
        "source": f"simulated:{sim_cfg.active_scenario}",
    }


def route_contract_request(
    request_id: str,
    query: str,
    complexity_hint: str | None = None,
    *,
    router: AdaptiveRouter | None = None,
    sim_config: RouterSimConfig | None = None,
    populate_cache: bool = True,
    simulate_model_latency: bool = False,
) -> dict[str, Any]:
    """Route a PS1 contract query cleanly using the existing AdaptiveRouter + simulated cloud rules."""
    started = time.perf_counter()
    rtr = router or default_router
    sim_cfg = sim_config or load_router_sim_config()
    complexity = estimate_query_complexity(query, complexity_hint)
    tokens = estimate_tokens(query, complexity)

    metrics = rtr.collect_metrics()
    if sim_cfg.simulated_ram_percent is not None:
        metrics["ram_percent"] = float(sim_cfg.simulated_ram_percent)
    if sim_cfg.simulated_cpu_load_pct is not None:
        metrics["cpu_percent"] = float(sim_cfg.simulated_cpu_load_pct)

    cache_hit, _, similarity = rtr.cache.lookup("contract_route", query)
    if cache_hit:
        measured_ms = round((time.perf_counter() - started) * 1000.0, 3)
        latency_ms = round(sim_cfg.cache_latency_ms, 3) if simulate_model_latency else measured_ms
        reasoning = (
            f"AdaptiveRouter LRU cache hit (similarity {similarity:.2f} >= "
            f"{rtr.config.cache_similarity_threshold:.2f}); mapped cache -> cache."
        )
        rtr._record_decision("contract_route", "cache", reasoning, latency_ms, metrics)
        return {
            "request_id": request_id,
            "routed_to": "cache",
            "reasoning": reasoning,
            "latency_ms": latency_ms,
            "estimated_cost": 0.0,
        }

    can_use_cloud = (
        complexity == "high"
        and sim_cfg.bandwidth_kbps >= sim_cfg.min_cloud_bandwidth_kbps
        and sim_cfg.api_quota_remaining > 0
    )
    if can_use_cloud:
        est_cost = compute_simulated_cloud_cost(tokens, sim_cfg)
        bw_factor = 1000.0 / max(sim_cfg.bandwidth_kbps, 100.0)
        sim_latency = round(
            sim_cfg.cloud_base_latency_ms + tokens * sim_cfg.cloud_per_token_latency_ms * min(bw_factor, 4.0),
            3,
        )
        measured_ms = round((time.perf_counter() - started) * 1000.0, 3)
        latency_ms = sim_latency if simulate_model_latency else max(measured_ms, sim_latency)
        reasoning = (
            f"Simulated cloud_api path selected (no real network call): complexity='{complexity}', "
            f"bandwidth={sim_cfg.bandwidth_kbps:.0f} kbps >= {sim_cfg.min_cloud_bandwidth_kbps:.0f} kbps, "
            f"quota={sim_cfg.api_quota_remaining}; cost (${est_cost:.6f}) and latency ({sim_latency:.1f} ms) are simulated."
        )
        rtr._record_decision("contract_route", "full_llm", reasoning, latency_ms, metrics)
        if populate_cache:
            rtr.cache.put("contract_route", query, "cloud_api")
        return {
            "request_id": request_id,
            "routed_to": "cloud_api",
            "reasoning": reasoning,
            "latency_ms": latency_ms,
            "estimated_cost": est_cost,
        }

    internal_route, internal_reason = rtr._select_route_from_metrics(metrics)
    if internal_route == "full_llm":
        routed_to: ContractRouteTarget = "local_model"
        est_cost = round(sim_cfg.local_cost_per_request_usd, 6)
        reasoning = (
            f"Mapped full_llm -> local_model ({internal_reason}) "
            f"[complexity={complexity}, simulated bandwidth={sim_cfg.bandwidth_kbps:.0f} kbps, "
            f"quota={sim_cfg.api_quota_remaining}]."
        )
        sim_latency = round(sim_cfg.local_base_latency_ms + tokens * sim_cfg.local_per_token_latency_ms, 3)
    elif internal_route == "queue":
        routed_to = "offline_fallback"
        est_cost = 0.0
        reasoning = (
            f"Mapped queue -> offline_fallback because overload triggered bounded queue ({internal_reason})."
        )
        sim_latency = round(sim_cfg.offline_fallback_latency_ms, 3)
    else:
        routed_to = "offline_fallback"
        est_cost = 0.0
        reasoning = f"Mapped similarity_fallback -> offline_fallback ({internal_reason})."
        sim_latency = round(sim_cfg.offline_fallback_latency_ms, 3)

    measured_ms = round((time.perf_counter() - started) * 1000.0, 3)
    latency_ms = sim_latency if simulate_model_latency else measured_ms
    rtr._record_decision("contract_route", internal_route, reasoning, latency_ms, metrics)
    if populate_cache:
        rtr.cache.put("contract_route", query, routed_to)
    return {
        "request_id": request_id,
        "routed_to": routed_to,
        "reasoning": reasoning,
        "latency_ms": latency_ms,
        "estimated_cost": est_cost,
    }
