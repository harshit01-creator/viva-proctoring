"""Live malpractice monitor combining YOLOv8n object detection and MediaPipe face/gaze tracking."""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session as OrmSession

from app.database import SessionLocal
from app.identity import decode_image
from app.models import Incident

DEFAULT_MONITOR_CONFIG_PATH = Path("data/monitor_config.json")
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


class MonitorConfig(BaseModel):
    """Configurable thresholds and model settings for malpractice monitoring."""

    yolo_model_path: str = Field(default="data/models/yolov8n.pt")
    yolo_imgsz: int = Field(default=480, ge=160)
    yolo_conf: float = Field(default=0.45, ge=0.05, le=1.0)
    target_objects: list[str] = Field(
        default_factory=lambda: ["cell phone", "laptop", "book"]
    )
    consecutive_object_detections: int = Field(default=2, ge=1)
    face_landmarker_path: str = Field(default="data/models/face_landmarker.task")
    no_face_seconds: float = Field(default=3.0, gt=0.0)
    gaze_away_seconds: float = Field(default=3.0, gt=0.0)
    gaze_yaw_threshold_degrees: float = Field(default=25.0, gt=0.0, le=90.0)
    incidents_dir: str = Field(default="data/incidents")


@dataclass
class SessionMonitorState:
    """Per-session temporal tracking for consecutive object and gaze/absence timers."""

    consecutive_counts: dict[str, int] = field(default_factory=dict)
    no_face_since: float | None = None
    gaze_away_since: float | None = None


_model_lock = threading.Lock()
_yolo_cache: dict[str, Any] = {}
_landmarker_lock = threading.Lock()
_landmarker_cache: dict[str, vision.FaceLandmarker] = {}
_state_lock = threading.Lock()
_session_states: dict[str, SessionMonitorState] = {}


def load_monitor_config(config_path: Path = DEFAULT_MONITOR_CONFIG_PATH) -> MonitorConfig:
    """Load monitor configuration from JSON or fall back to defaults."""
    if not config_path.exists():
        return MonitorConfig()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return MonitorConfig.model_validate(raw)


def reset_session_state(session_id: str | None = None) -> None:
    """Reset temporal monitor tracking for one session or all sessions."""
    with _state_lock:
        if session_id is None:
            _session_states.clear()
        else:
            _session_states.pop(session_id, None)


def _get_session_state(session_id: str) -> SessionMonitorState:
    """Fetch or create temporal monitor state for a session."""
    with _state_lock:
        if session_id not in _session_states:
            _session_states[session_id] = SessionMonitorState()
        return _session_states[session_id]


def _get_yolo_model(model_path: str) -> Any:
    """Lazily load and cache YOLOv8n on CPU."""
    with _model_lock:
        if model_path not in _yolo_cache:
            from ultralytics import YOLO

            path = Path(model_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            _yolo_cache[model_path] = YOLO(str(path))
        return _yolo_cache[model_path]


def _get_face_landmarker(task_path: str) -> vision.FaceLandmarker:
    """Lazily load and cache MediaPipe FaceLandmarker."""
    with _model_lock:
        if task_path not in _landmarker_cache:
            path = Path(task_path)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(FACE_LANDMARKER_URL, path)
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(path)),
                num_faces=4,
                output_facial_transformation_matrixes=True,
            )
            _landmarker_cache[task_path] = vision.FaceLandmarker.create_from_options(opts)
        return _landmarker_cache[task_path]


def _detect_objects(
    frame_bgr: np.ndarray,
    config: MonitorConfig,
) -> list[dict[str, Any]]:
    """Run YOLOv8n on a BGR frame and return matching target object detections."""
    model = _get_yolo_model(config.yolo_model_path)
    results = model.predict(
        frame_bgr,
        imgsz=config.yolo_imgsz,
        conf=config.yolo_conf,
        device="cpu",
        verbose=False,
    )
    target_set = {label.lower() for label in config.target_objects}
    detections: list[dict[str, Any]] = []
    if not results:
        return detections

    for box in results[0].boxes:
        cls_idx = int(box.cls[0])
        label = str(model.names[cls_idx]).lower()
        if label not in target_set:
            continue
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        detections.append(
            {
                "label": label,
                "confidence": round(float(box.conf[0]), 4),
                "bbox": [x1, y1, x2, y2],
            }
        )
    return detections


def _estimate_yaw_degrees(mp_result: Any, face_idx: int = 0) -> float:
    """Estimate head yaw angle in degrees from MediaPipe transformation matrix or landmarks."""
    matrices = getattr(mp_result, "facial_transformation_matrixes", None) or []
    if face_idx < len(matrices):
        rot = matrices[face_idx][:3, :3]
        return float(math.degrees(math.atan2(rot[0, 2], rot[2, 2])))

    landmarks = mp_result.face_landmarks[face_idx]
    # Geometric fallback using nose tip (1) relative to outer eye corners (33, 263).
    left_x = float(landmarks[33].x)
    right_x = float(landmarks[263].x)
    nose_x = float(landmarks[1].x)
    eye_span = max(abs(right_x - left_x), 1e-4)
    midpoint = 0.5 * (left_x + right_x)
    return float(((nose_x - midpoint) / eye_span) * 90.0)


def _detect_faces_and_yaw(
    frame_bgr: np.ndarray,
    config: MonitorConfig,
) -> dict[str, Any]:
    """Run MediaPipe FaceLandmarker to count faces, extract boxes, and measure head yaw."""
    landmarker = _get_face_landmarker(config.face_landmarker_path)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    with _landmarker_lock:
        result = landmarker.detect(mp_image)

    h, w = frame_bgr.shape[:2]
    face_boxes: list[list[int]] = []
    for landmarks in result.face_landmarks:
        xs = [int(lm.x * w) for lm in landmarks]
        ys = [int(lm.y * h) for lm in landmarks]
        face_boxes.append([max(0, min(xs)), max(0, min(ys)), min(w, max(xs)), min(h, max(ys))])

    face_count = len(result.face_landmarks)
    yaw_degrees = _estimate_yaw_degrees(result, 0) if face_count == 1 else None
    return {
        "face_count": face_count,
        "face_boxes": face_boxes,
        "yaw_degrees": round(yaw_degrees, 2) if yaw_degrees is not None else None,
    }


def _evaluate_object_flags(
    state: SessionMonitorState,
    detections: list[dict[str, Any]],
    config: MonitorConfig,
) -> list[dict[str, Any]]:
    """Update consecutive-detection counters and emit flags when threshold is reached."""
    best_conf: dict[str, float] = {}
    for det in detections:
        label = det["label"]
        if det["confidence"] > best_conf.get(label, 0.0):
            best_conf[label] = det["confidence"]

    flags: list[dict[str, Any]] = []
    for label in config.target_objects:
        key = label.lower()
        if key in best_conf:
            count = state.consecutive_counts.get(key, 0) + 1
            state.consecutive_counts[key] = count
            if count >= config.consecutive_object_detections:
                flags.append({"type": key.replace(" ", "_"), "confidence": best_conf[key]})
        else:
            state.consecutive_counts[key] = 0
    return flags


def _evaluate_face_flags(
    state: SessionMonitorState,
    face_info: dict[str, Any],
    now_s: float,
    config: MonitorConfig,
) -> list[dict[str, Any]]:
    """Evaluate multiple_faces, no_face (>3s), and gaze_away (>3s) temporal rules."""
    face_count = face_info["face_count"]
    yaw = face_info["yaw_degrees"]
    flags: list[dict[str, Any]] = []

    if face_count > 1:
        state.no_face_since = None
        state.gaze_away_since = None
        flags.append({"type": "multiple_faces", "confidence": 1.0})
        return flags

    if face_count == 0:
        state.gaze_away_since = None
        if state.no_face_since is None:
            state.no_face_since = now_s
        elif (now_s - state.no_face_since) > config.no_face_seconds:
            flags.append({"type": "no_face", "confidence": 1.0})
        return flags

    # Single face present: reset absence timer and check yaw threshold.
    state.no_face_since = None
    if yaw is not None and abs(yaw) > config.gaze_yaw_threshold_degrees:
        if state.gaze_away_since is None:
            state.gaze_away_since = now_s
        elif (now_s - state.gaze_away_since) > config.gaze_away_seconds:
            conf = min(1.0, round(abs(yaw) / 90.0, 4))
            flags.append({"type": "gaze_away", "confidence": conf})
    else:
        state.gaze_away_since = None
    return flags


def inspect_frame(
    session_id: str,
    frame: np.ndarray | bytes | str | Path,
    timestamp_s: float | None = None,
    config: MonitorConfig | None = None,
) -> dict[str, Any]:
    """Run YOLO + MediaPipe inspection on a frame without writing to disk/DB."""
    cfg = config or load_monitor_config()
    frame_bgr = decode_image(frame)
    if frame_bgr is None:
        raise ValueError("Unreadable frame image.")

    t0 = time.perf_counter()
    now_s = timestamp_s if timestamp_s is not None else time.monotonic()

    object_detections = _detect_objects(frame_bgr, cfg)
    face_info = _detect_faces_and_yaw(frame_bgr, cfg)

    state = _get_session_state(session_id)
    with _state_lock:
        raw_flags = _evaluate_object_flags(state, object_detections, cfg)
        raw_flags.extend(_evaluate_face_flags(state, face_info, now_s, cfg))

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "frame_bgr": frame_bgr,
        "flags": raw_flags,
        "object_detections": object_detections,
        "face_info": face_info,
        "latency_ms": latency_ms,
    }


def _save_incident_frame(frame_bgr: np.ndarray, session_id: str, incidents_dir: str) -> str:
    """Persist a flagged frame JPEG under data/incidents/ and return its path."""
    target_dir = Path(incidents_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{session_id}_{stamp}_{uuid4().hex[:6]}.jpg"
    dest = target_dir / filename
    cv2.imwrite(str(dest), frame_bgr)
    return dest.as_posix()


def _persist_incidents(
    db: OrmSession | None,
    session_id: str,
    emitted_flags: list[dict[str, Any]],
) -> None:
    """Store emitted malpractice flags in the SQLite Incident table."""
    if not emitted_flags:
        return
    owns_session = db is None
    session_db = db or SessionLocal()
    try:
        for flag in emitted_flags:
            session_db.add(
                Incident(
                    session_id=session_id,
                    type=flag["type"],
                    timestamp=flag["timestamp"],
                    frame_path=flag["frame_path"],
                    confidence=flag["confidence"],
                    latency_ms=flag["latency_ms"],
                )
            )
        session_db.commit()
    finally:
        if owns_session:
            session_db.close()


def process_frame_with_details(
    session_id: str,
    frame: np.ndarray | bytes | str | Path,
    timestamp_s: float | None = None,
    db: OrmSession | None = None,
    config: MonitorConfig | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Inspect a frame, save flagged frames, log Incident rows, and return (flags, details)."""
    cfg = config or load_monitor_config()
    inspection = inspect_frame(session_id, frame, timestamp_s=timestamp_s, config=cfg)
    raw_flags = inspection["flags"]
    if not raw_flags:
        return [], inspection

    iso_ts = datetime.now(timezone.utc).isoformat()
    frame_path = _save_incident_frame(inspection["frame_bgr"], session_id, cfg.incidents_dir)
    latency_ms = inspection["latency_ms"]

    emitted_flags = [
        {
            "type": item["type"],
            "timestamp": iso_ts,
            "confidence": float(item["confidence"]),
            "frame_path": frame_path,
            "latency_ms": latency_ms,
        }
        for item in raw_flags
    ]
    _persist_incidents(db, session_id, emitted_flags)
    return emitted_flags, inspection


def process_frame(
    session_id: str,
    frame: np.ndarray | bytes | str | Path,
    timestamp_s: float | None = None,
    db: OrmSession | None = None,
    config: MonitorConfig | None = None,
) -> list[dict[str, Any]]:
    """Inspect a frame, save flagged frames to data/incidents/, and log Incident rows."""
    flags, _ = process_frame_with_details(
        session_id=session_id,
        frame=frame,
        timestamp_s=timestamp_s,
        db=db,
        config=config,
    )
    return flags
