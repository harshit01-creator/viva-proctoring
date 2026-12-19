"""Webcam calibration experiment comparing MonitorConfig presets A/B/C/D."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.monitor import (  # noqa: E402
    MonitorConfig,
    inspect_frame,
    load_monitor_config,
    reset_session_state,
    save_monitor_config,
)

SCENARIOS: list[tuple[str, str | None, str]] = [
    ("normal_1", None, "Sit normally facing camera (trial 1/3)"),
    ("normal_2", None, "Sit normally facing camera (trial 2/3)"),
    ("normal_3", None, "Sit normally facing camera (trial 3/3)"),
    ("phone", "cell_phone", "Hold or use a cell phone visibly in frame"),
    ("book", "book", "Hold or read from a book/notebook in frame"),
    ("second_person", "multiple_faces", "Have a second person enter frame"),
    ("leave_frame", "no_face", "Step completely out of camera view"),
    ("look_sideways", "gaze_away", "Turn head sideways away from screen (>25 deg)"),
]

OBJECT_SCENARIOS: list[tuple[str, str | None, str]] = [
    ("phone_held", "cell_phone", "Hold phone in hand visibly in frame"),
    ("phone_ear", "cell_phone", "Hold phone near ear"),
    ("phone_desk", "cell_phone", "Place phone visible on desk in view"),
    ("phone_lap", "cell_phone", "Hold phone low near lap/chest"),
    ("notebook_closed", "book", "Show a closed notebook in frame"),
    ("notebook_open", "book", "Show an open notebook in frame"),
    ("book_open", "book", "Show an open printed book in frame"),
    ("normal_1", None, "Sit normally facing camera with no objects (trial 1/2)"),
    ("normal_2", None, "Sit normally facing camera with no objects (trial 2/2)"),
]

SCENARIO_SETS: dict[str, list[tuple[str, str | None, str]]] = {
    "default": SCENARIOS,
    "objects": OBJECT_SCENARIOS,
}


@dataclass
class PresetResult:
    """Measured scenario summary for one calibration preset."""

    key: str
    description: str
    config: MonitorConfig
    detected: int
    total_malpractice: int
    missed: list[str]
    false_alarms: int
    avg_latency_ms: float
    max_latency_ms: float


def build_presets(base_cfg: MonitorConfig) -> list[tuple[str, str, MonitorConfig]]:
    """Build evaluation presets A, B, C, and D from the active monitor config."""
    preset_a = base_cfg.model_copy(deep=True)

    b_cls = dict(base_cfg.yolo_class_conf)
    b_cls["cell phone"] = 0.30
    preset_b = base_cfg.model_copy(
        update={
            "yolo_model_path": "data/models/yolov8n.pt",
            "yolo_imgsz": 640,
            "yolo_class_conf": b_cls,
            "consecutive_object_detections": 2,
        },
        deep=True,
    )

    preset_c = preset_b.model_copy(
        update={"yolo_model_path": "data/models/yolov8s.pt"},
        deep=True,
    )

    preset_d = preset_b.model_copy(
        update={"gaze_yaw_threshold_degrees": 20.0},
        deep=True,
    )

    return [
        ("A", "Current monitor_config.json", preset_a),
        ("B", "imgsz=640, phone conf=0.30, consec=2", preset_b),
        ("C", "imgsz=640, phone conf=0.30, yolov8s.pt", preset_c),
        ("D", "B + yaw threshold=20 deg", preset_d),
    ]


def record_scenarios(
    output_dir: Path,
    seconds: float = 10.0,
    fps: float = 2.5,
    camera_index: int = 0,
    scenarios: list[tuple[str, str | None, str]] = SCENARIOS,
) -> None:
    """Capture 10-second webcam clips for every scenario in the selected set."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_index}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    interval = 1.0 / max(fps, 0.5)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        for name, expected_flag, instruction in scenarios:
            print(f"\n--- Scenario '{name}' (expect={expected_flag or 'NO_FLAG'}) ---")
            print(f"Instruction: {instruction}")
            input(f"Press ENTER to start {seconds:.0f}s recording for '{name}'...")

            scen_dir = output_dir / name
            scen_dir.mkdir(parents=True, exist_ok=True)
            for old in scen_dir.glob("*.jpg"):
                old.unlink()

            frames_meta: list[dict[str, Any]] = []
            t_start = time.monotonic()
            idx = 0
            while True:
                now = time.monotonic()
                rel_t = now - t_start
                if rel_t >= seconds:
                    break
                ok, frame = cap.read()
                if not ok:
                    continue
                fname = f"frame_{idx:04d}.jpg"
                cv2.imwrite(str(scen_dir / fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                frames_meta.append({"file": fname, "timestamp_s": round(rel_t, 3)})
                idx += 1

                preview = frame.copy()
                cv2.putText(
                    preview,
                    f"REC [{name}] {rel_t:.1f}/{seconds:.0f}s",
                    (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
                cv2.imshow("Calibration Recorder", preview)
                cv2.waitKey(1)
                sleep_s = interval - (time.monotonic() - now)
                if sleep_s > 0:
                    time.sleep(sleep_s)

            (scen_dir / "meta.json").write_text(
                json.dumps({"scenario": name, "expected": expected_flag, "frames": frames_meta}, indent=2),
                encoding="utf-8",
            )
            print(f"Saved {len(frames_meta)} frames for '{name}'.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _load_scenario_frames(scen_dir: Path) -> list[tuple[Path, float]]:
    """Load recorded frames and timestamps from meta.json (or ordered JPEGs)."""
    meta_path = scen_dir / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return [(scen_dir / item["file"], float(item["timestamp_s"])) for item in meta["frames"]]
    files = sorted(scen_dir.glob("*.jpg"))
    return [(path, round(i * 0.5, 3)) for i, path in enumerate(files)]


def evaluate_presets(
    scenarios_dir: Path,
    base_cfg: MonitorConfig | None = None,
    dump_frames: bool = False,
    scenarios: list[tuple[str, str | None, str]] = SCENARIOS,
) -> tuple[list[PresetResult], PresetResult | None]:
    """Run all presets A/B/C/D across recorded scenarios and pick the best recommendation."""
    cfg0 = base_cfg or load_monitor_config()
    presets = build_presets(cfg0)
    results: list[PresetResult] = []

    for key, desc, cfg in presets:
        detected = 0
        total_mal = 0
        missed: list[str] = []
        false_alarms = 0
        latencies: list[float] = []

        # Warm up YOLO model once per preset so cold load does not skew avg latency.
        first_frame_pair: tuple[Path, float] | None = None
        for scen_name, _, _ in scenarios:
            pairs = _load_scenario_frames(scenarios_dir / scen_name)
            if pairs:
                first_frame_pair = pairs[0]
                break
        if first_frame_pair is not None:
            inspect_frame(f"cal-warm-{key}", first_frame_pair[0], timestamp_s=0.0, config=cfg)
            reset_session_state(f"cal-warm-{key}")

        for scen_name, expected_flag, _ in scenarios:
            scen_dir = scenarios_dir / scen_name
            if not scen_dir.is_dir():
                continue
            frames = _load_scenario_frames(scen_dir)
            if not frames:
                continue

            sess_id = f"cal-{key}-{scen_name}"
            reset_session_state(sess_id)
            emitted_types: set[str] = set()
            dump_rows: list[str] = []
            for f_idx, (img_path, ts) in enumerate(frames):
                insp = inspect_frame(sess_id, img_path, timestamp_s=ts, config=cfg)
                latencies.append(float(insp["latency_ms"]))
                for flag in insp["flags"]:
                    emitted_types.add(flag["type"])
                if dump_frames and key == "A":
                    fi = insp["face_info"]
                    yolo_str = (
                        ", ".join(
                            f"{d['label']}:{d['confidence']:.2f}"
                            + ("" if d.get("above_threshold", True) else "*")
                            for d in insp["object_detections"]
                        )
                        or "-"
                    )
                    flags_str = ", ".join(f["type"] for f in insp["flags"]) or "-"
                    yaw_val = f"{fi['yaw_degrees']:.1f}" if fi["yaw_degrees"] is not None else "None"
                    dump_rows.append(
                        f"{f_idx:02d} ({ts:>5.2f}s) | faces={fi['face_count']} | "
                        f"yaw={yaw_val:>6} | no_face={insp['seconds_since_last_face']:>4.2f}s | "
                        f"yolo=[{yolo_str}] | flags=[{flags_str}]"
                    )
            reset_session_state(sess_id)
            if dump_frames and key == "A":
                print(f"\n--- Per-Frame Dump [{scen_name}] (expect={expected_flag or 'NONE'}) ---")
                for row in dump_rows:
                    print(row)

            if expected_flag is None:
                if emitted_types:
                    false_alarms += len(emitted_types)
            else:
                total_mal += 1
                if expected_flag in emitted_types:
                    detected += 1
                else:
                    missed.append(scen_name)

        avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        max_lat = round(max(latencies), 2) if latencies else 0.0
        results.append(
            PresetResult(
                key=key,
                description=desc,
                config=cfg,
                detected=detected,
                total_malpractice=total_mal,
                missed=missed,
                false_alarms=false_alarms,
                avg_latency_ms=avg_lat,
                max_latency_ms=max_lat,
            )
        )

    eligible = [r for r in results if r.avg_latency_ms < 500.0 and r.false_alarms == 0]
    recommended = (
        max(eligible, key=lambda r: (r.detected, -r.avg_latency_ms))
        if eligible
        else None
    )
    return results, recommended


def print_results_table(results: list[PresetResult], recommended: PresetResult | None) -> None:
    """Print calibration results comparison table and recommendation."""
    print("\n=== Calibration Tuning Experiment ===")
    print(f"{'Preset':<6} | {'Detected':<8} | {'Missed':<24} | {'False Alarms':<12} | {'Avg Lat (ms)':<12} | {'Max Lat (ms)':<12} | Settings")
    print("-" * 120)
    for r in results:
        det_str = f"{r.detected}/{r.total_malpractice}"
        missed_str = ", ".join(r.missed) if r.missed else "-"
        print(
            f"{r.key:<6} | {det_str:<8} | {missed_str:<24} | {r.false_alarms:<12} | "
            f"{r.avg_latency_ms:<12.2f} | {r.max_latency_ms:<12.2f} | {r.description}"
        )
    if recommended is not None:
        print(
            f"\nRecommended Preset: {recommended.key} ({recommended.description}) — "
            f"detected={recommended.detected}/{recommended.total_malpractice}, "
            f"false_alarms={recommended.false_alarms}, avg_latency={recommended.avg_latency_ms:.2f} ms"
        )
    else:
        print("\nNo preset met both criteria (avg_latency < 500 ms and false_alarms == 0).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam monitor calibration & threshold tuning.")
    parser.add_argument("--dir", type=Path, default=Path("data/calibration"), help="Calibration clip folder.")
    parser.add_argument("--replay", action="store_true", help="Skip webcam capture and evaluate existing clips.")
    parser.add_argument("--dump", action="store_true", help="Print per-frame diagnostic dump for each clip.")
    parser.add_argument("--seconds", type=float, default=10.0, help="Seconds to record per scenario.")
    parser.add_argument("--fps", type=float, default=2.5, help="Recording FPS.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument(
        "--scenario-set",
        choices=sorted(SCENARIO_SETS.keys()),
        default="default",
        help="Scenario set to record or replay (default or objects).",
    )
    parser.add_argument("--apply", action="store_true", help="Save recommended preset to data/monitor_config.json.")
    args = parser.parse_args()

    selected_scenarios = SCENARIO_SETS[args.scenario_set]
    if not args.replay:
        record_scenarios(
            args.dir,
            seconds=args.seconds,
            fps=args.fps,
            camera_index=args.camera,
            scenarios=selected_scenarios,
        )

    results, recommended = evaluate_presets(args.dir, dump_frames=args.dump, scenarios=selected_scenarios)
    print_results_table(results, recommended)
    if args.apply and recommended is not None:
        save_monitor_config(recommended.config)
        print("Saved recommended config to data/monitor_config.json.")


if __name__ == "__main__":
    main()
