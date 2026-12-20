"""Benchmark >=100 mixed prompts across PS1 scenarios vs always-cloud and always-local baselines."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.router import AdaptiveRouter  # noqa: E402
from app.router_v1 import (  # noqa: E402
    RouterSimConfig,
    compute_simulated_cloud_cost,
    estimate_tokens,
    route_contract_request,
)
from scripts.simulate_conditions import build_scenario_config  # noqa: E402

LOW_TOPICS = [
    ("SQL primary keys", "uniqueness and not-null"),
    ("foreign keys", "referential integrity"),
    ("first normal form", "atomic column values"),
    ("tuples and rows", "relational schema storage"),
    ("SELECT DISTINCT", "duplicate filtering"),
    ("DROP vs DELETE", "DDL vs DML semantics"),
    ("SQL COUNT", "null handling in aggregates"),
    ("CHECK constraints", "domain validation"),
    ("views in SQL", "virtual relations"),
    ("AUTOINCREMENT", "surrogate key generation"),
    ("ORDER BY", "result sorting"),
    ("GROUP BY", "aggregation buckets"),
    ("UNION vs UNION ALL", "duplicate retention"),
    ("IS NULL", "three-valued logic"),
    ("UNIQUE index", "duplicate prevention"),
    ("TRUNCATE TABLE", "fast deallocation"),
    ("HAVING clause", "post-grouping predicates"),
    ("INNER JOIN", "matching tuples"),
    ("CROSS JOIN", "Cartesian product"),
    ("VARCHAR vs CHAR", "variable vs fixed length"),
    ("COMMIT statement", "persisting transaction edits"),
    ("ROLLBACK command", "undoing uncommitted changes"),
    ("candidate keys", "minimal superkeys"),
    ("composite keys", "multi-attribute identifiers"),
    ("natural join", "shared-column matching"),
    ("alias AS", "projection renaming"),
    ("LIKE operator", "wildcard pattern matching"),
    ("LIMIT and OFFSET", "query pagination"),
    ("schema namespace", "object organization"),
    ("NOT NULL constraint", "mandatory attribute enforcement"),
]
MED_TOPICS = [
    ("second vs third normal form", "partial vs transitive dependency removal", "payroll database"),
    ("LEFT OUTER JOIN vs RIGHT JOIN", "unmatched row preservation", "student enrollment"),
    ("dirty reads vs non-repeatable reads", "transaction isolation hazards", "banking ledger"),
    ("clustered vs non-clustered B-tree index", "physical row ordering impact", "order history"),
    ("stored procedures vs inline SQL", "execution plan reuse and security", "inventory microservice"),
    ("EXISTS vs IN subqueries", "short-circuit evaluation with NULLs", "customer analytics"),
    ("functional dependency closure", "computing candidate keys", "library catalog"),
    ("phantom read anomaly", "range predicate locking", "ticket reservation"),
    ("materialized views vs standard views", "refresh cost vs query speedup", "reporting warehouse"),
    ("CASCADE vs RESTRICT on delete", "foreign key maintenance overhead", "HR directory"),
    ("hash join vs sort-merge join", "memory pressure and pre-sorted inputs", "log join pipeline"),
    ("entity-relationship cardinalities", "many-to-many junction table design", "course registration"),
    ("read committed isolation", "statement-level snapshot visibility", "checkout API"),
    ("surrogate vs natural keys", "join width and index locality", "healthcare records"),
    ("composite index column order", "leftmost prefix rule", "multi-tenant events"),
    ("triggers for audit trails", "write latency amplification", "compliance ledger"),
    ("NULL propagation in outer joins", "predicate placement in ON vs WHERE", "invoice reconciliation"),
    ("table partitioning by date", "partition pruning for range scans", "telemetry metrics"),
    ("upsert via ON CONFLICT", "idempotent ingestion handling", "sensor stream"),
    ("connection pooling limits", "context switching under concurrency", "FastAPI backend"),
    ("EXPLAIN ANALYZE output", "sequential scan vs index scan cost", "slow search endpoint"),
    ("write amplification in B+ trees", "page splits on random UUID keys", "user session store"),
    ("denormalization for dashboards", "read throughput vs update consistency", "analytics portal"),
    ("check constraints vs app validation", "guaranteeing invariants across clients", "billing engine"),
    ("covering indexes", "index-only scans avoiding heap fetches", "product search"),
    ("lock escalation", "row locks promoted to table locks", "bulk batch job"),
    ("SAVEPOINT rollbacks", "partial transaction recovery", "multi-step onboarding"),
    ("character collations", "case sensitivity and index comparisons", "user directory"),
    ("prepared statement caching", "parsing overhead reduction", "high-QPS lookup"),
    ("dead tuple bloat", "MVCC vacuum scheduling", "update-heavy queue"),
]
HIGH_TOPICS = [
    ("B+ tree indexing vs extendable hash indexing", "concurrent range scans and mixed OLTP updates", "financial ledger"),
    ("strict two-phase locking vs optimistic concurrency", "conflict serializability and deadlock graphs", "distributed stock exchange"),
    ("ARIES write-ahead logging and fuzzy checkpoints", "redo-undo recovery preserving ACID durability", "crash recovery engine"),
    ("MVCC snapshot isolation vs serializable SSI", "write-skew detection under high contention", "seat allocation system"),
    ("lossless-join BCNF decomposition vs 3NF synthesis", "dependency preservation trade-offs", "university ERP"),
    ("two-phase commit vs Raft consensus replication", "coordinator blocking during partitions", "multi-region catalog"),
    ("LSM-tree compaction strategies vs B+ trees", "write throughput vs read and space amplification", "time-series store"),
    ("deadlock detection wait-for graph vs wait-die", "starvation avoidance vs abort rate", "high-contention OLTP"),
    ("cost-based query optimizer join ordering", "histograms and cardinality misestimation", "star-schema analytics"),
    ("predicate pushdown and projection pruning", "distributed shuffle bandwidth reduction", "federated SQL engine"),
    ("shadow paging vs write-ahead logging", "page-table fragmentation on random writes", "embedded SQLite"),
    ("row-oriented vs columnar storage layouts", "SIMD vectorization and cache locality", "OLAP telemetry"),
    ("serializability via timestamp ordering", "Thomas write rule and cascading aborts", "realtime bidding"),
    ("shared-nothing sharding vs consistent hashing", "rebalancing skew on hot tenant keys", "SaaS multi-tenancy"),
    ("fuzzy vs exact semantic caching", "false-hit invalidation vs LLM latency savings", "adaptive router"),
    ("buffer pool clock sweep vs LRU-K replacement", "sequential scan pollution resistance", "hybrid HTAP server"),
    ("group commit batching in WAL", "fsync amortization vs tail latency", "payment gateway"),
    ("index-organized tables vs heap storage", "secondary index pointer maintenance", "user graph store"),
    ("deterministic database execution like Calvin", "eliminating distributed lock round-trips", "geo-replicated KV"),
    ("hybrid logical clocks vs TrueTime", "external consistency for snapshots", "global transaction log"),
    ("bloom filters on SSTables", "point-lookup disk I/O elimination", "key-value storage"),
    ("adaptive hash indexing inside buffer pools", "latch contention under skewed lookups", "session auth cache"),
    ("multidimensional R-tree vs Z-order curve", "nearest-neighbor and bounding-box pruning", "geospatial dispatch"),
    ("zero-downtime schema evolution expand-contract", "backfill throttling and lock timeouts", "production Postgres"),
    ("read-replica lag vs monotonic read sessions", "routing stale queries safely", "live exam portal"),
    ("columnar dictionary and RLE encoding", "operating directly on compressed vectors", "clickstream engine"),
    ("lock-free skip lists vs Bw-tree pages", "atomic CAS delta chains on multi-core CPUs", "in-memory index"),
    ("fine-grained intent locks IS and IX", "concurrent hierarchy traversal", "hierarchical permissions"),
    ("idempotent consumer outbox pattern", "atomic DB state plus message publishing", "microservices viva"),
    ("adaptive CPU/RAM degradation vs hard queuing", "protecting p95 response SLOs on 8GB hardware", "edge AI proctor"),
]


def build_prompt_workload() -> list[dict[str, str]]:
    """Build 120 deterministic mixed-complexity prompts (90 unique + 30 repeated cache queries)."""
    items: list[dict[str, str]] = []
    for i in range(30):
        lt, ld = LOW_TOPICS[i]
        mt, md, mc = MED_TOPICS[i]
        ht, hd, hc = HIGH_TOPICS[i]
        items.append({"query": f"Define {lt} focusing on {ld}.", "complexity": "low"})
        items.append({"query": f"Explain {mt} regarding {md} in a {mc}.", "complexity": "medium"})
        items.append(
            {
                "query": f"Compare and analyze {ht} with respect to {hd} for a {hc} architecture.",
                "complexity": "high",
            }
        )
    # Append 30 exact repeats (10 low, 10 medium, 10 high) -> total 120 prompts
    for i in range(10):
        items.append(dict(items[i * 3]))
        items.append(dict(items[i * 3 + 1]))
        items.append(dict(items[i * 3 + 2]))
    return items


def optimal_rule_oracle(
    query: str,
    complexity: str,
    seen_queries: set[str],
    sim_cfg: RouterSimConfig,
) -> str:
    """Documented optimal rule decision table:
    1. Exact repeated query -> 'cache'
    2. High complexity + bandwidth >= min_cloud_bandwidth_kbps + quota > 0 -> 'cloud_api'
    3. RAM >= 70% or CPU >= 70% (when not cache/cloud_api) -> 'offline_fallback'
    4. Otherwise -> 'local_model'
    """
    norm = " ".join(query.lower().split())
    if norm in seen_queries:
        return "cache"
    if (
        complexity == "high"
        and sim_cfg.bandwidth_kbps >= sim_cfg.min_cloud_bandwidth_kbps
        and sim_cfg.api_quota_remaining > 0
    ):
        return "cloud_api"
    ram_pct = float(sim_cfg.simulated_ram_percent if sim_cfg.simulated_ram_percent is not None else 42.0)
    cpu_pct = float(sim_cfg.simulated_cpu_load_pct if sim_cfg.simulated_cpu_load_pct is not None else 25.0)
    if ram_pct >= 70.0 or cpu_pct >= 70.0:
        return "offline_fallback"
    return "local_model"


def run_benchmark() -> dict[str, Any]:
    """Run 120-prompt PS1 routing benchmark across all scenarios and compare baselines."""
    workload = build_prompt_workload()
    scenario_order = ["normal", "ram_pressure", "bandwidth_drop", "quota_exhausted", "offline"]
    results: list[dict[str, Any]] = []

    for scen in scenario_order:
        sim_cfg = build_scenario_config(scen)
        if sim_cfg.simulated_ram_percent is None:
            sim_cfg = sim_cfg.model_copy(update={"simulated_ram_percent": 42.0, "simulated_cpu_load_pct": 25.0})

        isolated_router = AdaptiveRouter(session_counter=lambda: 1)
        seen: set[str] = set()
        route_counts: Counter[str] = Counter()
        sim_latencies: list[float] = []
        decision_overheads_ms: list[float] = []
        total_cost = 0.0
        agreements = 0

        cloud_baseline_cost = 0.0
        cloud_baseline_latencies: list[float] = []
        cloud_blocked = 0
        local_baseline_latencies: list[float] = []

        for idx, item in enumerate(workload):
            q = item["query"]
            comp = item["complexity"]
            expected = optimal_rule_oracle(q, comp, seen, sim_cfg)
            seen.add(" ".join(q.lower().split()))

            t0 = time.perf_counter()
            decision = route_contract_request(
                request_id=f"{scen}-{idx:03d}",
                query=q,
                complexity_hint=comp,
                router=isolated_router,
                sim_config=sim_cfg,
                populate_cache=True,
                simulate_model_latency=True,
            )
            decision_overheads_ms.append((time.perf_counter() - t0) * 1000.0)

            routed = decision["routed_to"]
            route_counts[routed] += 1
            sim_latencies.append(float(decision["latency_ms"]))
            total_cost += float(decision["estimated_cost"])
            if routed == expected:
                agreements += 1

            toks = estimate_tokens(q, comp)  # type: ignore[arg-type]
            # Always-cloud baseline: blocked if offline/bw<min/quota==0, else pays simulated cost+latency
            if sim_cfg.bandwidth_kbps < sim_cfg.min_cloud_bandwidth_kbps or sim_cfg.api_quota_remaining <= 0:
                cloud_blocked += 1
            cloud_baseline_cost += compute_simulated_cloud_cost(toks, sim_cfg)
            bw_factor = min(1000.0 / max(sim_cfg.bandwidth_kbps, 100.0), 4.0)
            cloud_baseline_latencies.append(
                sim_cfg.cloud_base_latency_ms + toks * sim_cfg.cloud_per_token_latency_ms * bw_factor
            )

            # Always-local baseline: $0 API cost, local latency inflated by 1.6x under ram_pressure
            load_mult = 1.6 if (sim_cfg.simulated_ram_percent or 0.0) >= 70.0 else 1.0
            local_baseline_latencies.append(
                (sim_cfg.local_base_latency_ms + toks * sim_cfg.local_per_token_latency_ms) * load_mult
            )

        n = len(workload)
        results.append(
            {
                "scenario": scen,
                "prompts": n,
                "router_total_cost_usd": round(total_cost, 4),
                "router_avg_ms": round(float(np.mean(sim_latencies)), 2),
                "router_p95_ms": round(float(np.percentile(sim_latencies, 95)), 2),
                "router_overhead_avg_ms": round(float(np.mean(decision_overheads_ms)), 3),
                "route_distribution": dict(route_counts),
                "oracle_agreement_pct": round(100.0 * agreements / n, 1),
                "always_cloud_cost_usd": round(cloud_baseline_cost, 4),
                "always_cloud_avg_ms": round(float(np.mean(cloud_baseline_latencies)), 2),
                "always_cloud_p95_ms": round(float(np.percentile(cloud_baseline_latencies, 95)), 2),
                "always_cloud_blocked": cloud_blocked,
                "always_local_cost_usd": 0.0,
                "always_local_avg_ms": round(float(np.mean(local_baseline_latencies)), 2),
                "always_local_p95_ms": round(float(np.percentile(local_baseline_latencies, 95)), 2),
            }
        )

    return {"workload_size": len(workload), "scenarios": results}


def main() -> None:
    """Run benchmark and print structured Markdown + JSON summary."""
    summary = run_benchmark()
    print(f"Workload size: {summary['workload_size']} mixed prompts (90 unique + 30 repeated cache queries)")
    print()
    print(
        "| Scenario | Router Cost | Router Avg/p95 ms | Always-Cloud Cost | Always-Cloud Blocked | Always-Local Avg/p95 ms | Route Mix | Oracle Agreement |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for row in summary["scenarios"]:
        mix = ", ".join(f"{k}:{v}" for k, v in sorted(row["route_distribution"].items()))
        print(
            f"| `{row['scenario']}` | `${row['router_total_cost_usd']:.4f}` | "
            f"{row['router_avg_ms']} / {row['router_p95_ms']} ms | "
            f"`${row['always_cloud_cost_usd']:.4f}` | {row['always_cloud_blocked']}/{row['prompts']} | "
            f"{row['always_local_avg_ms']} / {row['always_local_p95_ms']} ms | "
            f"`{mix}` | **{row['oracle_agreement_pct']}%** |"
        )
    print()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
