"""Scenario runner to apply simulated PS1 resource/network/quota conditions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.router_v1 import (  # noqa: E402
    RouterSimConfig,
    get_contract_resource_status,
    load_router_sim_config,
    route_contract_request,
    save_router_sim_config,
)

SCENARIOS: dict[str, dict[str, Any]] = {
    "normal": {
        "active_scenario": "normal",
        "bandwidth_kbps": 2500.0,
        "api_quota_remaining": 1000,
        "simulated_ram_available_mb": None,
        "simulated_ram_percent": None,
        "simulated_cpu_load_pct": None,
    },
    "ram_pressure": {
        "active_scenario": "ram_pressure",
        "bandwidth_kbps": 2500.0,
        "api_quota_remaining": 1000,
        "simulated_ram_available_mb": 620.0,
        "simulated_ram_percent": 78.0,
        "simulated_cpu_load_pct": 65.0,
    },
    "bandwidth_drop": {
        "active_scenario": "bandwidth_drop",
        "bandwidth_kbps": 180.0,
        "api_quota_remaining": 1000,
        "simulated_ram_available_mb": 4200.0,
        "simulated_ram_percent": 42.0,
        "simulated_cpu_load_pct": 25.0,
    },
    "quota_exhausted": {
        "active_scenario": "quota_exhausted",
        "bandwidth_kbps": 2500.0,
        "api_quota_remaining": 0,
        "simulated_ram_available_mb": 4200.0,
        "simulated_ram_percent": 42.0,
        "simulated_cpu_load_pct": 25.0,
    },
    "offline": {
        "active_scenario": "offline",
        "bandwidth_kbps": 0.0,
        "api_quota_remaining": 1000,
        "simulated_ram_available_mb": 4200.0,
        "simulated_ram_percent": 42.0,
        "simulated_cpu_load_pct": 25.0,
    },
}


def build_scenario_config(
    scenario_name: str,
    base_config: RouterSimConfig | None = None,
) -> RouterSimConfig:
    """Create a RouterSimConfig updated for the requested simulated condition."""
    key = scenario_name.strip().lower()
    if key == "reset":
        key = "normal"
    if key not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario_name}'. Valid options: {sorted(SCENARIOS)}")
    base = base_config or load_router_sim_config()
    return base.model_copy(update=SCENARIOS[key])


def apply_scenario(
    scenario_name: str,
    config_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Apply a simulated scenario to data/router_sim_config.json and sample contract routes."""
    base = load_router_sim_config(config_path) if config_path else load_router_sim_config()
    updated = build_scenario_config(scenario_name, base_config=base)
    if not dry_run:
        if config_path:
            save_router_sim_config(updated, config_path=config_path)
        else:
            save_router_sim_config(updated)

    status_payload = get_contract_resource_status(sim_config=updated)
    sample_low = route_contract_request(
        "sim-low",
        "What is 1NF?",
        complexity_hint="low",
        sim_config=updated,
        populate_cache=False,
    )
    sample_high = route_contract_request(
        "sim-high",
        "Compare B+ tree indexing and hash indexing trade-offs under concurrent OLTP updates.",
        complexity_hint="high",
        sim_config=updated,
        populate_cache=False,
    )
    return {
        "scenario": updated.active_scenario,
        "resource_status": status_payload,
        "sample_low_route": sample_low["routed_to"],
        "sample_high_route": sample_high["routed_to"],
    }


def main() -> None:
    """CLI entrypoint for PS1 condition simulation."""
    parser = argparse.ArgumentParser(description="Simulate PS1 network/RAM/quota conditions.")
    parser.add_argument(
        "--scenario",
        choices=[*SCENARIOS.keys(), "reset"],
        default="normal",
        help="Simulated scenario to apply (or 'reset' back to live host psutil + normal network).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview scenario without saving config.")
    args = parser.parse_args()
    out = apply_scenario(args.scenario, dry_run=args.dry_run)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
