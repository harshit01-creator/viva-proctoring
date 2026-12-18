"""Real-time webcam demo for Module 2 (monitor.py) running at 2-3 FPS."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

# Ensure repository root is importable when running `python scripts/webcam_demo.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import init_db  # noqa: E402
from app.monitor import load_monitor_config, process_frame_with_details  # noqa: E402


def _draw_overlays(frame_bgr, inspection: dict, flags: list[dict]) -> None:
    """Draw YOLO object boxes, face boxes, yaw estimate, and active flags onto frame."""
    for det in inspection["object_detections"]:
        x1, y1, x2, y2 = det["bbox"]
        label = f"{det['label']} {det['confidence']:.2f}"
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            frame_bgr,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )

    face_info = inspection["face_info"]
    for idx, (x1, y1, x2, y2) in enumerate(face_info["face_boxes"]):
        color = (0, 200, 0) if face_info["face_count"] == 1 else (0, 165, 255)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
        if idx == 0 and face_info["yaw_degrees"] is not None:
            cv2.putText(
                frame_bgr,
                f"yaw: {face_info['yaw_degrees']:.1f} deg",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

    status_y = 30
    cv2.putText(
        frame_bgr,
        f"Latency: {inspection['latency_ms']:.1f} ms | Faces: {face_info['face_count']}",
        (10, status_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    for flag in flags:
        status_y += 28
        cv2.putText(
            frame_bgr,
            f"FLAG: {flag['type']} ({flag['confidence']:.2f})",
            (10, status_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )


def run_demo(session_id: str, fps: float, camera_index: int) -> None:
    """Capture webcam frames at target FPS, run malpractice monitor, and display overlays."""
    init_db()
    cfg = load_monitor_config()
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    frame_interval = 1.0 / max(fps, 0.5)
    print(f"Starting webcam demo for session '{session_id}' at {fps:.1f} FPS. Press 'q' to quit.")

    try:
        while True:
            loop_start = time.monotonic()
            ok, frame = cap.read()
            if not ok:
                print("Failed to grab frame from webcam.")
                break

            flags, inspection = process_frame_with_details(
                session_id, frame, timestamp_s=loop_start, config=cfg
            )
            if flags:
                print(
                    f"[{time.strftime('%H:%M:%S')}] FLAGS ({inspection['latency_ms']:.1f} ms):",
                    [(f["type"], f["confidence"], f["frame_path"]) for f in flags],
                )

            _draw_overlays(frame, inspection, flags)
            cv2.imshow("Offline Viva Proctoring - Live Monitor", frame)

            elapsed = time.monotonic() - loop_start
            wait_ms = max(1, int((frame_interval - elapsed) * 1000))
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    """CLI entrypoint for webcam proctoring monitor demo."""
    parser = argparse.ArgumentParser(description="Live webcam proctoring demo.")
    parser.add_argument("--session-id", default="demo-webcam", help="Session ID for logs.")
    parser.add_argument("--fps", type=float, default=2.5, help="Target FPS (2-3 recommended).")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV VideoCapture device index.")
    args = parser.parse_args()
    run_demo(args.session_id, args.fps, args.camera)


if __name__ == "__main__":
    main()
