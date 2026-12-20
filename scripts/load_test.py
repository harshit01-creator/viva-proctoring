"""Concurrent load test simulating N=1,5,10,20 live viva sessions (frames @ 300 ms, answers @ 20 s)."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any
from uuid import uuid4

import httpx
import psutil

ASSETS_DIR = Path("tests/fixtures/assets")

SAMPLE_ANSWERS: list[tuple[str, str]] = [
    (
        "DBMS-01",
        "Normalization reduces data redundancy and organizes data into related tables. "
        "It removes insertion, update, and deletion anomalies using normal forms like 1NF, 2NF, and 3NF.",
    ),
    (
        "DBMS-02",
        "ACID stands for atomicity where transactions are all-or-nothing, "
        "and durability so committed data persists after crashes.",
    ),
    (
        "DBMS-03",
        "A primary key uniquely identifies each row in a table and cannot be null.",
    ),
    (
        "DBMS-04",
        "A foreign key references a primary key in another table to enforce referential integrity.",
    ),
    (
        "DBMS-05",
        "Indexing uses data structures like B+ trees to speed up lookup queries at the cost of extra write overhead.",
    ),
]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a pre-sorted list."""
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


async def _run_single_student(
    client: httpx.AsyncClient,
    n_level: int,
    worker_idx: int,
    face_bytes: bytes,
    duration_s: float,
    frame_interval_s: float,
    answer_interval_s: float,
    frame_latencies: list[float],
    errors: Counter[str],
    session_ids: list[str],
) -> None:
    """Simulate one concurrent student for duration_s."""
    student_id = f"load-n{n_level}-w{worker_idx}-{uuid4().hex[:6]}"
    try:
        start_res = await client.post(
            "/session/start",
            data={"student_id": student_id, "question_set_id": "dbms"},
            files={
                "enrollment_photo": ("enroll.jpg", face_bytes, "image/jpeg"),
                "frame": ("cam.jpg", face_bytes, "image/jpeg"),
            },
        )
        if start_res.status_code != 200:
            errors[f"start_{start_res.status_code}"] += 1
            return
        sid = start_res.json()["session_id"]
        session_ids.append(sid)
    except Exception as exc:
        errors[f"start_{type(exc).__name__}"] += 1
        return

    deadline = time.perf_counter() + duration_s
    next_answer_at = time.perf_counter() + min(answer_interval_s, 5.0 + (worker_idx % 5))
    ans_idx = 0

    try:
        while time.perf_counter() < deadline:
            tick_start = time.perf_counter()
            try:
                f_res = await client.post(
                    f"/session/{sid}/frame",
                    data={"jpeg_quality": "0.88"},
                    files={"frame": ("frame.jpg", face_bytes, "image/jpeg")},
                )
                elapsed_ms = (time.perf_counter() - tick_start) * 1000.0
                if f_res.status_code == 200:
                    frame_latencies.append(elapsed_ms)
                else:
                    errors[f"frame_{f_res.status_code}"] += 1
            except Exception as exc:
                errors[f"frame_{type(exc).__name__}"] += 1

            now = time.perf_counter()
            if now >= next_answer_at and now < deadline:
                q_id, transcript = SAMPLE_ANSWERS[ans_idx % len(SAMPLE_ANSWERS)]
                ans_idx += 1
                next_answer_at = now + answer_interval_s
                try:
                    a_res = await client.post(
                        f"/session/{sid}/answer",
                        json={"question_id": q_id, "transcript": transcript, "duration_seconds": 12.0},
                    )
                    if a_res.status_code != 200:
                        errors[f"answer_{a_res.status_code}"] += 1
                except Exception as exc:
                    errors[f"answer_{type(exc).__name__}"] += 1

            sleep_for = frame_interval_s - (time.perf_counter() - tick_start)
            if sleep_for > 0:
                await asyncio.sleep(min(sleep_for, max(0.0, deadline - time.perf_counter())))
    finally:
        try:
            await client.post(f"/session/{sid}/end")
        except Exception:
            pass


async def _poll_system_and_router(
    client: httpx.AsyncClient,
    duration_s: float,
    cpu_samples: list[float],
    ram_samples: list[float],
    seen_decisions: dict[tuple[str, str, str], str],
    stop_event: asyncio.Event,
) -> None:
    """Poll host CPU/RAM and /router/status decisions every 1.0 s during a load tier."""
    psutil.cpu_percent(interval=None)
    end_at = time.perf_counter() + duration_s + 2.0
    while not stop_event.is_set() and time.perf_counter() < end_at:
        cpu_samples.append(psutil.cpu_percent(interval=None))
        ram_samples.append(psutil.virtual_memory().percent)
        try:
            r = await client.get("/router/status")
            if r.status_code == 200:
                for dec in r.json().get("recent_decisions", []):
                    key = (
                        str(dec.get("timestamp", "")),
                        str(dec.get("task_type", "")),
                        str(dec.get("routed_to", "")),
                    )
                    seen_decisions[key] = str(dec.get("routed_to", "unknown"))
        except Exception:
            pass
        await asyncio.sleep(1.0)


async def run_tier(
    base_url: str,
    n_sessions: int,
    duration_s: float,
    frame_interval_s: float,
    answer_interval_s: float,
) -> dict[str, Any]:
    """Run one N-concurrency load tier and return measured latency, router, and CPU/RAM stats."""
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()
    frame_latencies: list[float] = []
    errors: Counter[str] = Counter()
    session_ids: list[str] = []
    cpu_samples: list[float] = []
    ram_samples: list[float] = []
    seen_decisions: dict[tuple[str, str, str], str] = {}
    stop_event = asyncio.Event()

    limits = httpx.Limits(max_connections=max(50, n_sessions * 3), max_keepalive_connections=max(20, n_sessions * 2))
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0, limits=limits) as client:
        # Warm up health before starting timer
        await client.get("/health")
        poller = asyncio.create_task(
            _poll_system_and_router(client, duration_s, cpu_samples, ram_samples, seen_decisions, stop_event)
        )
        workers = [
            asyncio.create_task(
                _run_single_student(
                    client,
                    n_sessions,
                    idx,
                    face_bytes,
                    duration_s,
                    frame_interval_s,
                    answer_interval_s,
                    frame_latencies,
                    errors,
                    session_ids,
                )
            )
            for idx in range(n_sessions)
        ]
        await asyncio.gather(*workers)
        stop_event.set()
        await poller

    sorted_lats = sorted(frame_latencies)
    route_counts = Counter(seen_decisions.values())
    return {
        "n": n_sessions,
        "sessions_started": len(session_ids),
        "frames_ok": len(frame_latencies),
        "avg_frame_ms": round(statistics.mean(sorted_lats), 2) if sorted_lats else 0.0,
        "p95_frame_ms": round(_percentile(sorted_lats, 95.0), 2),
        "max_frame_ms": round(sorted_lats[-1], 2) if sorted_lats else 0.0,
        "router_decisions": dict(route_counts),
        "avg_cpu_pct": round(statistics.mean(cpu_samples), 1) if cpu_samples else 0.0,
        "max_cpu_pct": round(max(cpu_samples), 1) if cpu_samples else 0.0,
        "avg_ram_pct": round(statistics.mean(ram_samples), 1) if ram_samples else 0.0,
        "max_ram_pct": round(max(ram_samples), 1) if ram_samples else 0.0,
        "errors": dict(errors),
        "total_errors": sum(errors.values()),
    }


async def run_suite(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Execute all requested concurrency tiers sequentially."""
    results: list[dict[str, Any]] = []
    for n in args.concurrencies:
        print(f"Running N={n} concurrent sessions for {args.duration:.0f}s...", flush=True)
        res = await run_tier(
            base_url=args.base_url,
            n_sessions=n,
            duration_s=args.duration,
            frame_interval_s=args.frame_interval,
            answer_interval_s=args.answer_interval,
        )
        print(json.dumps(res), flush=True)
        results.append(res)
        await asyncio.sleep(2.0)
    return results


def main() -> None:
    """CLI entrypoint for load testing."""
    parser = argparse.ArgumentParser(description="Simulate concurrent viva sessions against FastAPI server.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Target server base URL")
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 5, 10, 20], help="N session counts")
    parser.add_argument("--duration", type=float, default=120.0, help="Duration in seconds per N")
    parser.add_argument("--frame-interval", type=float, default=0.30, help="Seconds between frames per session")
    parser.add_argument("--answer-interval", type=float, default=20.0, help="Seconds between answers per session")
    parser.add_argument("--json-out", default="", help="Optional path to write JSON summary")
    args = parser.parse_args()

    results = asyncio.run(run_suite(args))
    print("\n=== Load Test Summary ===")
    print(f"{'N':>3} | {'Frames':>7} | {'Avg ms':>8} | {'P95 ms':>8} | {'CPU%':>6} | {'RAM%':>6} | {'Errors':>6} | Router Decisions")
    print("-" * 88)
    highest_ok = 0
    for r in results:
        if r["p95_frame_ms"] < 2000.0 and r["total_errors"] == 0:
            highest_ok = max(highest_ok, r["n"])
        print(
            f"{r['n']:3d} | {r['frames_ok']:7d} | {r['avg_frame_ms']:8.1f} | {r['p95_frame_ms']:8.1f} | "
            f"{r['avg_cpu_pct']:5.1f}% | {r['avg_ram_pct']:5.1f}% | {r['total_errors']:6d} | {r['router_decisions']}"
        )
    print(f"\nHighest N with p95 < 2000 ms (0 errors): {highest_ok}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
