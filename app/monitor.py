"""Live malpractice monitor combining YOLOv8n object detection and MediaPipe face/gaze tracking."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import statistics
from typing import Any
from uuid import uuid4

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from PIL import Image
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
    yolo_class_conf: dict[str, float] = Field(
        default_factory=lambda: {"cell phone": 0.45, "laptop": 0.45, "book": 0.45}
    )
    yolo_debug_min_conf: float = Field(default=0.15, ge=0.05, le=0.95)
    target_objects: list[str] = Field(
        default_factory=lambda: ["cell phone", "laptop", "book"]
    )
    consecutive_object_detections: int = Field(default=2, ge=1)
    object_window_size: int = Field(default=3, ge=1, le=10)
    lower_half_upscale_2x: bool = Field(default=False)
    phone_face_overlap_conf: float = Field(default=0.60, ge=0.05, le=1.0)
    phone_face_min_height_ratio: float = Field(default=0.35, ge=0.0, le=5.0)
    phone_face_overlap_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    phone_face_expand_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    frame_interval_ms: int = Field(default=300, ge=100, le=5000)
    face_landmarker_path: str = Field(default="data/models/face_landmarker.task")
    no_face_seconds: float = Field(default=3.0, gt=0.0)
    gaze_away_seconds: float = Field(default=3.0, gt=0.0)
    gaze_yaw_threshold_degrees: float = Field(default=20.0, gt=0.0, le=90.0)
    gaze_hysteresis_degrees: float = Field(default=5.0, ge=0.0, le=30.0)
    gaze_baseline_seconds: float = Field(default=3.0, ge=0.0, le=15.0)
    gaze_baseline_max_neutral_degrees: float = Field(default=25.0, gt=0.0, le=60.0)
    gaze_yaw_smoothing_window: int = Field(default=5, ge=1, le=15)
    gaze_pitch_down_threshold_degrees: float = Field(default=12.0, gt=0.0, le=60.0)
    gaze_pitch_yaw_tolerance_degrees: float = Field(default=8.0, ge=0.0, le=30.0)
    multiple_faces_confirm_frames: int = Field(default=1, ge=1)
    incidents_dir: str = Field(default="data/incidents")


@dataclass
class SessionMonitorState:
    """Per-session temporal tracking for consecutive object and gaze/absence timers."""

    consecutive_counts: dict[str, int] = field(default_factory=dict)
    object_history: dict[str, deque[bool]] = field(default_factory=dict)
    active_flag_episodes: dict[str, float] = field(default_factory=dict)
    last_browser_event_ts: dict[str, float] = field(default_factory=dict)
    multiple_faces_count: int = 0
    no_face_since: float | None = None
    gaze_away_since: float | None = None
    last_face_seen_at: float | None = None
    baseline_started_at: float | None = None
    baseline_yaw_samples: list[float] = field(default_factory=list)
    baseline_pitch_samples: list[float] = field(default_factory=list)
    baseline_yaw_degrees: float | None = None
    baseline_pitch_degrees: float | None = None
    yaw_history: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    gaze_hysteresis_active: bool = False
    last_identity_recheck_at: float | None = None
    identity_recheck_failures: int = 0
    frame_ring: deque[tuple[float, bytes]] = field(default_factory=lambda: deque(maxlen=30))
    pending_clips: list[dict[str, Any]] = field(default_factory=list)


_model_lock = threading.Lock()
_yolo_cache: dict[str, Any] = {}
_yolo_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo-worker")
_landmarker_lock = threading.Lock()
_landmarker_cache: dict[str, vision.FaceLandmarker] = {}
_state_lock = threading.RLock()
_session_states: dict[str, SessionMonitorState] = {}

PHONE_LIKE_CLASSES = frozenset({"cell phone", "remote"})
PHONE_LIKE_MIN_CONF = 0.15


def load_monitor_config(config_path: Path = DEFAULT_MONITOR_CONFIG_PATH) -> MonitorConfig:
    """Load monitor configuration from JSON or fall back to defaults."""
    if not config_path.exists():
        return MonitorConfig()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return MonitorConfig.model_validate(raw)


def save_monitor_config(
    config: MonitorConfig,
    config_path: Path = DEFAULT_MONITOR_CONFIG_PATH,
) -> MonitorConfig:
    """Persist validated monitor configuration to JSON."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config.model_dump(), indent=2) + "\n", encoding="utf-8")
    return config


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
    """Lazily load and cache YOLO detector offline on CPU."""
    with _model_lock:
        if model_path not in _yolo_cache:
            os.environ.setdefault("YOLO_OFFLINE", "true")
            path = Path(model_path)
            if not path.exists() and os.environ.get("VIVA_ALLOW_RUNTIME_DOWNLOAD") != "1":
                raise FileNotFoundError(
                    f"Offline mode: YOLO weights not found at '{path}'. Pre-download during setup."
                )
            from ultralytics import YOLO

            path.parent.mkdir(parents=True, exist_ok=True)
            _yolo_cache[model_path] = YOLO(str(path))
        return _yolo_cache[model_path]


def _get_face_landmarker(task_path: str) -> vision.FaceLandmarker:
    """Lazily load and cache MediaPipe FaceLandmarker."""
    with _model_lock:
        if task_path not in _landmarker_cache:
            path = Path(task_path)
            if not path.exists():
                if os.environ.get("VIVA_ALLOW_RUNTIME_DOWNLOAD") != "1":
                    raise FileNotFoundError(
                        f"Offline mode: FaceLandmarker model not found at '{path}'. Pre-download during setup."
                    )
                path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(FACE_LANDMARKER_URL, path)
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(path)),
                num_faces=4,
                min_face_detection_confidence=0.30,
                min_face_presence_confidence=0.30,
                output_facial_transformation_matrixes=True,
            )
            _landmarker_cache[task_path] = vision.FaceLandmarker.create_from_options(opts)
        return _landmarker_cache[task_path]


def _class_threshold(config: MonitorConfig, label: str) -> float:
    """Return the configured YOLO confidence threshold for a target class."""
    lower_map = {k.lower(): float(v) for k, v in config.yolo_class_conf.items()}
    return lower_map.get(label.lower(), float(config.yolo_conf))


def _extract_yolo_boxes(
    results: Any,
    model: Any,
    target_set: set[str],
    config: MonitorConfig,
    scale_inv: float = 1.0,
    y_offset: int = 0,
) -> list[dict[str, Any]]:
    """Extract target detections from Ultralytics results, rescaling cropped coords if needed."""
    detections: list[dict[str, Any]] = []
    if not results:
        return detections
    for box in results[0].boxes:
        cls_idx = int(box.cls[0])
        label = str(model.names[cls_idx]).lower()
        if label not in target_set:
            continue
        conf = round(float(box.conf[0]), 4)
        threshold = _class_threshold(config, label)
        rx1, ry1, rx2, ry2 = [float(v) for v in box.xyxy[0].tolist()]
        bbox = [
            int(rx1 * scale_inv),
            int(ry1 * scale_inv) + y_offset,
            int(rx2 * scale_inv),
            int(ry2 * scale_inv) + y_offset,
        ]
        detections.append(
            {
                "label": label,
                "confidence": conf,
                "bbox": bbox,
                "threshold": threshold,
                "above_threshold": conf >= threshold,
            }
        )
    return detections


def _merge_nms_detections(
    primary: list[dict[str, Any]],
    secondary: list[dict[str, Any]],
    iou_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Merge primary and secondary YOLO detections, suppressing duplicate boxes per class."""
    combined = sorted(
        primary + secondary,
        key=lambda d: (str(d["label"]), float(d["confidence"])),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    for det in combined:
        if any(
            det["label"] == prev["label"]
            and _box_overlap_metrics(det["bbox"], prev["bbox"])[0] >= iou_threshold
            for prev in kept
        ):
            continue
        kept.append(det)
    return kept


def _has_phone_like_candidate(results: Any, model: Any, min_conf: float = PHONE_LIKE_MIN_CONF) -> bool:
    """Return True if raw YOLO results include a phone-like class above min_conf."""
    if not results:
        return False
    for box in results[0].boxes:
        cls_idx = int(box.cls[0])
        label = str(model.names[cls_idx]).lower()
        if label in PHONE_LIKE_CLASSES and float(box.conf[0]) >= min_conf:
            return True
    return False


def _detect_objects(
    frame_bgr: np.ndarray,
    config: MonitorConfig,
    include_below_threshold: bool = True,
) -> list[dict[str, Any]]:
    """Run YOLO on full frame and conditional 2x lower-half pass (only if no phone-like hit >=0.15)."""
    model = _get_yolo_model(config.yolo_model_path)
    target_set = {label.lower() for label in config.target_objects}
    active_thresholds = [_class_threshold(config, lbl) for lbl in target_set] or [config.yolo_conf]
    min_active = min(active_thresholds)
    predict_conf = min(min_active, config.yolo_debug_min_conf, PHONE_LIKE_MIN_CONF) if include_below_threshold else min(min_active, PHONE_LIKE_MIN_CONF)

    results = model.predict(
        frame_bgr,
        imgsz=config.yolo_imgsz,
        conf=predict_conf,
        device="cpu",
        verbose=False,
    )
    detections = _extract_yolo_boxes(results, model, target_set, config)
    found_phone_like = _has_phone_like_candidate(results, model, PHONE_LIKE_MIN_CONF)

    if config.lower_half_upscale_2x and not found_phone_like and frame_bgr.shape[0] >= 4:
        h, w = frame_bgr.shape[:2]
        y_off = h // 2
        lower_crop = frame_bgr[y_off:, :]
        upscaled = cv2.resize(lower_crop, (w * 2, (h - y_off) * 2), interpolation=cv2.INTER_LINEAR)
        low_results = model.predict(
            upscaled,
            imgsz=config.yolo_imgsz,
            conf=predict_conf,
            device="cpu",
            verbose=False,
        )
        low_dets = _extract_yolo_boxes(
            low_results,
            model,
            target_set,
            config,
            scale_inv=0.5,
            y_offset=y_off,
        )
        detections = _merge_nms_detections(detections, low_dets)

    return detections


def _apply_phone_face_overlap_guard(
    detections: list[dict[str, Any]],
    face_boxes: list[list[int]],
    config: MonitorConfig,
) -> None:
    """Require higher confidence and min height ratio when a phone box overlaps the face region."""
    if not face_boxes:
        return
    for det in detections:
        if det.get("label") != "cell phone":
            continue
        pb = det["bbox"]
        pw = max(0, pb[2] - pb[0])
        ph = max(0, pb[3] - pb[1])
        p_area = float(pw * ph)
        if p_area <= 0.0:
            continue

        overlaps_face = False
        height_ok = True
        for fb in face_boxes:
            fw = max(1, fb[2] - fb[0])
            fh = max(1, fb[3] - fb[1])
            dx = int(fw * config.phone_face_expand_ratio)
            dy = int(fh * config.phone_face_expand_ratio)
            exp_fb = [max(0, fb[0] - dx), max(0, fb[1] - dy), fb[2] + dx, fb[3] + dy]
            ix1, iy1 = max(pb[0], exp_fb[0]), max(pb[1], exp_fb[1])
            ix2, iy2 = min(pb[2], exp_fb[2]), min(pb[3], exp_fb[3])
            inter = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
            if inter / p_area >= config.phone_face_overlap_threshold:
                overlaps_face = True
                if (ph / fh) < config.phone_face_min_height_ratio:
                    height_ok = False

        if overlaps_face:
            eff_thresh = max(float(det["threshold"]), config.phone_face_overlap_conf)
            det["threshold"] = eff_thresh
            det["above_threshold"] = bool(float(det["confidence"]) >= eff_thresh and height_ok)


def _estimate_yaw_and_pitch_degrees(mp_result: Any, face_idx: int = 0) -> tuple[float, float | None]:
    """Estimate head yaw and pitch angles in degrees from MediaPipe matrix or landmarks."""
    matrices = getattr(mp_result, "facial_transformation_matrixes", None) or []
    if face_idx < len(matrices):
        rot = matrices[face_idx][:3, :3]
        yaw = float(math.degrees(math.atan2(rot[0, 2], rot[2, 2])))
        pitch = float(math.degrees(math.atan2(-rot[1, 2], math.hypot(rot[0, 2], rot[2, 2]))))
        return yaw, pitch

    landmarks = mp_result.face_landmarks[face_idx]
    # Geometric fallback using nose tip (1) relative to outer eye corners (33, 263).
    left_x = float(landmarks[33].x)
    right_x = float(landmarks[263].x)
    nose_x = float(landmarks[1].x)
    eye_span = max(abs(right_x - left_x), 1e-4)
    midpoint = 0.5 * (left_x + right_x)
    return float(((nose_x - midpoint) / eye_span) * 90.0), None


def _estimate_yaw_degrees(mp_result: Any, face_idx: int = 0) -> float:
    """Estimate head yaw angle in degrees from MediaPipe transformation matrix or landmarks."""
    yaw, _ = _estimate_yaw_and_pitch_degrees(mp_result, face_idx=face_idx)
    return yaw


def _estimate_scrfd_yaw_degrees(kps: np.ndarray) -> float:
    """Estimate yaw in [-90, 90] degrees from 5 SCRFD facial keypoints (eyes + nose)."""
    lx, rx, nx = float(kps[0][0]), float(kps[1][0]), float(kps[2][0])
    eye_span = max(abs(rx - lx), 1e-4)
    midpoint = 0.5 * (lx + rx)
    raw = ((nx - midpoint) / eye_span) * 90.0
    return max(-90.0, min(90.0, float(raw)))


def _detect_faces_via_scrfd(frame_bgr: np.ndarray) -> dict[str, Any] | None:
    """Run InsightFace SCRFD at (640, 640), det_thresh=0.35 as secondary/profile backup."""
    try:
        from app.identity import _get_face_analyzer

        analyzer = _get_face_analyzer("buffalo_s", (320, 320))
        bboxes, kpss = analyzer.det_model.detect(
            frame_bgr,
            input_size=(640, 640),
            max_num=0,
            metric="default",
            det_thresh=0.35,
        )
    except Exception:
        return None

    if bboxes is None or len(bboxes) == 0:
        return {"face_count": 0, "face_boxes": [], "yaw_degrees": None}

    face_boxes = [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in bboxes]
    yaw_degrees = (
        _estimate_scrfd_yaw_degrees(kpss[0])
        if len(face_boxes) == 1 and kpss is not None and len(kpss) > 0
        else None
    )
    return {
        "face_count": len(face_boxes),
        "face_boxes": face_boxes,
        "yaw_degrees": round(yaw_degrees, 2) if yaw_degrees is not None else None,
    }


def _box_overlap_metrics(box_a: list[int], box_b: list[int]) -> tuple[float, float]:
    """Return (IoU, IoMin) overlap ratios between two [x1, y1, x2, y2] boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0, 0.0
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    min_area = min(area_a, area_b)
    iou = inter / union if union > 0 else 0.0
    iomin = inter / min_area if min_area > 0 else 0.0
    return iou, iomin


def _deduplicate_face_boxes(
    boxes: list[list[int]],
    iou_threshold: float = 0.50,
    iomin_threshold: float = 0.65,
) -> list[list[int]]:
    """Suppress duplicate MediaPipe boxes on the same head (IoU > 0.50 or IoMin > 0.65)."""
    kept: list[list[int]] = []
    for candidate in boxes:
        if any(
            (iou > iou_threshold or iomin > iomin_threshold)
            for existing in kept
            for iou, iomin in [_box_overlap_metrics(candidate, existing)]
        ):
            continue
        kept.append(candidate)
    return kept


def _detect_faces_and_yaw(
    frame_bgr: np.ndarray,
    config: MonitorConfig,
) -> dict[str, Any]:
    """Run MediaPipe FaceLandmarker with IoU deduplication and SCRFD fallback."""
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

    face_boxes = _deduplicate_face_boxes(face_boxes, iou_threshold=0.50, iomin_threshold=0.65)
    face_count = len(face_boxes)
    yaw_degrees: float | None = None
    pitch_degrees: float | None = None
    if face_count == 1:
        yaw_degrees, pitch_degrees = _estimate_yaw_and_pitch_degrees(result, 0)

    # Augment with SCRFD (640x640, thresh=0.35) when MediaPipe reports <= 1 face.
    if face_count <= 1:
        scrfd = _detect_faces_via_scrfd(frame_bgr)
        if scrfd is not None:
            if scrfd["face_count"] > face_count:
                face_count = scrfd["face_count"]
                face_boxes = scrfd["face_boxes"]
                yaw_degrees = scrfd["yaw_degrees"]
                pitch_degrees = None
            elif face_count == 1 and yaw_degrees is None:
                yaw_degrees = scrfd["yaw_degrees"]

    return {
        "face_count": face_count,
        "face_boxes": face_boxes,
        "yaw_degrees": round(yaw_degrees, 2) if yaw_degrees is not None else None,
        "pitch_degrees": round(pitch_degrees, 2) if pitch_degrees is not None else None,
    }


def _evaluate_object_flags(
    state: SessionMonitorState,
    detections: list[dict[str, Any]],
    config: MonitorConfig,
) -> list[dict[str, Any]]:
    """Update consecutive-detection counters for above-threshold detections and emit flags."""
    best_conf: dict[str, float] = {}
    for det in detections:
        if not det.get("above_threshold", True):
            continue
        label = det["label"]
        if det["confidence"] > best_conf.get(label, 0.0):
            best_conf[label] = det["confidence"]

    flags: list[dict[str, Any]] = []
    win = max(int(config.object_window_size), int(config.consecutive_object_detections), 1)
    for label in config.target_objects:
        key = label.lower()
        present = key in best_conf
        hist = state.object_history.get(key)
        if hist is None or hist.maxlen != win:
            hist = deque(hist or (), maxlen=win)
            state.object_history[key] = hist
        hist.append(present)

        if present:
            count = state.consecutive_counts.get(key, 0) + 1
            state.consecutive_counts[key] = count
            if sum(1 for hit in hist if hit) >= config.consecutive_object_detections:
                flags.append({"type": key.replace(" ", "_"), "confidence": best_conf[key]})
        else:
            state.consecutive_counts[key] = 0
    return flags


def _update_gaze_baseline(
    state: SessionMonitorState,
    yaw: float | None,
    pitch: float | None,
    now_s: float,
    config: MonitorConfig,
) -> tuple[bool, float | None, float | None]:
    """Collect neutral yaw/pitch baseline over the initial 3s prompt and return (calibrating, adj_yaw, smoothed_yaw)."""
    if config.gaze_baseline_seconds <= 0.0:
        if state.baseline_yaw_degrees is None:
            state.baseline_yaw_degrees = 0.0
            state.baseline_pitch_degrees = 0.0
    elif state.baseline_yaw_degrees is None:
        if state.baseline_started_at is None:
            state.baseline_started_at = now_s
        if (now_s - state.baseline_started_at) < config.gaze_baseline_seconds:
            if yaw is not None and abs(yaw) <= config.gaze_baseline_max_neutral_degrees:
                state.baseline_yaw_samples.append(yaw)
                if pitch is not None:
                    state.baseline_pitch_samples.append(pitch)
                return True, 0.0, 0.0
            # Keep calibrating unless zero neutral samples exist (e.g., unit test starting mid-turn).
            if state.baseline_yaw_samples:
                return True, 0.0, 0.0
            if yaw is None:
                return True, None, None
        else:
            state.baseline_yaw_degrees = (
                float(statistics.median(state.baseline_yaw_samples))
                if state.baseline_yaw_samples
                else 0.0
            )
            state.baseline_pitch_degrees = (
                float(statistics.median(state.baseline_pitch_samples))
                if state.baseline_pitch_samples
                else 0.0
            )

    if yaw is None:
        return False, None, None

    baseline_yaw = state.baseline_yaw_degrees or 0.0
    adj_yaw = float(yaw - baseline_yaw)
    if state.yaw_history.maxlen != config.gaze_yaw_smoothing_window:
        state.yaw_history = deque(state.yaw_history, maxlen=config.gaze_yaw_smoothing_window)
    state.yaw_history.append(adj_yaw)
    smoothed_yaw = float(statistics.median(state.yaw_history))
    return False, adj_yaw, smoothed_yaw


def _is_pitch_down_only(
    pitch: float | None,
    baseline_pitch: float | None,
    abs_smoothed_yaw: float,
    config: MonitorConfig,
) -> bool:
    """Return True when the student is pitched down (reading/typing) without a strong sideways yaw."""
    if pitch is None:
        return False
    base_p = baseline_pitch or 0.0
    pitched_down = (
        pitch <= -config.gaze_pitch_down_threshold_degrees
        or (pitch - base_p) <= -config.gaze_pitch_down_threshold_degrees
    )
    return bool(
        pitched_down
        and abs_smoothed_yaw <= (config.gaze_yaw_threshold_degrees + config.gaze_pitch_yaw_tolerance_degrees)
    )


def _evaluate_face_flags(
    state: SessionMonitorState,
    face_info: dict[str, Any],
    now_s: float,
    config: MonitorConfig,
) -> tuple[list[dict[str, Any]], float]:
    """Evaluate multiple_faces, no_face, and gaze_away temporal rules + seconds_since_last_face."""
    face_count = face_info["face_count"]
    yaw = face_info.get("yaw_degrees")
    pitch = face_info.get("pitch_degrees")
    flags: list[dict[str, Any]] = []

    if face_count > 1:
        state.no_face_since = None
        state.gaze_away_since = None
        state.gaze_hysteresis_active = False
        state.last_face_seen_at = now_s
        state.multiple_faces_count += 1
        if state.multiple_faces_count >= config.multiple_faces_confirm_frames:
            flags.append({"type": "multiple_faces", "confidence": 1.0})
        return flags, 0.0

    state.multiple_faces_count = 0

    if face_count == 0:
        state.gaze_away_since = None
        state.gaze_hysteresis_active = False
        if state.no_face_since is None:
            state.no_face_since = now_s
        elif (now_s - state.no_face_since) > config.no_face_seconds:
            flags.append({"type": "no_face", "confidence": 1.0})
        anchor = state.last_face_seen_at if state.last_face_seen_at is not None else state.no_face_since
        return flags, round(max(0.0, now_s - anchor), 2)

    # Single face present: reset absence timer and evaluate baseline-calibrated smoothed yaw.
    state.last_face_seen_at = now_s
    state.no_face_since = None

    calibrating, _, smoothed_yaw = _update_gaze_baseline(state, yaw, pitch, now_s, config)
    face_info["gaze_calibrating"] = calibrating
    face_info["baseline_yaw_degrees"] = (
        round(state.baseline_yaw_degrees, 2) if state.baseline_yaw_degrees is not None else None
    )
    face_info["smoothed_yaw_degrees"] = round(smoothed_yaw, 2) if smoothed_yaw is not None else None

    if smoothed_yaw is None:
        state.gaze_away_since = None
        state.gaze_hysteresis_active = False
        return flags, 0.0

    abs_yaw = abs(smoothed_yaw)
    if _is_pitch_down_only(pitch, state.baseline_pitch_degrees, abs_yaw, config):
        state.gaze_away_since = None
        state.gaze_hysteresis_active = False
        return flags, 0.0

    enter_thresh = config.gaze_yaw_threshold_degrees
    leave_thresh = max(0.0, enter_thresh - config.gaze_hysteresis_degrees)
    deviated = (abs_yaw >= leave_thresh) if state.gaze_hysteresis_active else (abs_yaw > enter_thresh)
    state.gaze_hysteresis_active = deviated

    if deviated:
        if state.gaze_away_since is None:
            state.gaze_away_since = now_s
        elif not calibrating and (now_s - state.gaze_away_since) >= config.gaze_away_seconds:
            conf = min(1.0, round(abs_yaw / 90.0, 4))
            flags.append({"type": "gaze_away", "confidence": conf})
    else:
        state.gaze_away_since = None
    return flags, 0.0


def _normalize_monitor_episode_key(flag_type: str) -> str:
    """Group object flags into one episode key so fluctuating labels count once."""
    key = str(flag_type or "").lower()
    if key in ("cell_phone", "laptop", "book"):
        return "unauthorized_object"
    return key


def _record_monitor_episodes(
    state: SessionMonitorState,
    flags: list[dict[str, Any]],
    now_s: float,
    cooldown_seconds: float = 5.0,
) -> list[dict[str, Any]]:
    """Return only newly raised episode flags (clears when absent or after cooldown)."""
    current_keys = {_normalize_monitor_episode_key(item["type"]) for item in flags}
    for active_key in list(state.active_flag_episodes.keys()):
        if active_key not in current_keys:
            state.active_flag_episodes.pop(active_key, None)

    new_episodes: list[dict[str, Any]] = []
    seen_in_frame: set[str] = set()
    for item in flags:
        ep_key = _normalize_monitor_episode_key(item["type"])
        if ep_key in seen_in_frame:
            continue
        seen_in_frame.add(ep_key)
        last_counted = state.active_flag_episodes.get(ep_key)
        if last_counted is None or (now_s - last_counted) >= cooldown_seconds:
            state.active_flag_episodes[ep_key] = now_s
            new_episodes.append(item)
    return new_episodes


def should_debounce_browser_event(
    session_id: str,
    event_type: str,
    event_ts_s: float,
    debounce_seconds: float = 1.5,
) -> bool:
    """Return True when the same browser event type repeats within debounce_seconds."""
    state = _get_session_state(session_id)
    key = event_type.strip().lower()
    with _state_lock:
        prev = state.last_browser_event_ts.get(key)
        if prev is not None and 0.0 <= (event_ts_s - prev) < debounce_seconds:
            return True
        state.last_browser_event_ts[key] = event_ts_s
        return False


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

    # Run YOLO object detector in worker thread so MediaPipe/SCRFD face monitors are not blocked.
    obj_future = _yolo_executor.submit(_detect_objects, frame_bgr, cfg, True)
    face_info = _detect_faces_and_yaw(frame_bgr, cfg)
    object_detections = obj_future.result()
    _apply_phone_face_overlap_guard(object_detections, face_info.get("face_boxes", []), cfg)

    state = _get_session_state(session_id)
    with _state_lock:
        raw_flags = _evaluate_object_flags(state, object_detections, cfg)
        face_flags, seconds_since_last_face = _evaluate_face_flags(state, face_info, now_s, cfg)
        raw_flags.extend(face_flags)
        new_episode_flags = _record_monitor_episodes(state, raw_flags, now_s, cooldown_seconds=5.0)
        _append_frame_to_ring_locked(state, frame_bgr, now_s)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    h, w = frame_bgr.shape[:2]
    return {
        "frame_bgr": frame_bgr,
        "timestamp_s": now_s,
        "frame_width": int(w),
        "frame_height": int(h),
        "flags": raw_flags,
        "new_episode_flags": new_episode_flags,
        "episode_increment": len(new_episode_flags),
        "object_detections": object_detections,
        "face_info": face_info,
        "seconds_since_last_face": seconds_since_last_face,
        "latency_ms": latency_ms,
    }


RING_BUFFER_WINDOW_SECONDS = 5.0
CLIP_PRE_SECONDS = 3.0
CLIP_POST_SECONDS = 2.0


def _encode_ring_frame(frame_bgr: np.ndarray, max_width: int = 480) -> bytes:
    """Encode frame as compact JPEG bytes for bounded in-memory 5-second ring buffer."""
    h, w = frame_bgr.shape[:2]
    img = frame_bgr
    if w > max_width and w > 0:
        new_h = max(1, int(round(h * (max_width / float(w)))))
        img = cv2.resize(frame_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok:
        return b""
    return bytes(buf)


def _append_frame_to_ring_locked(
    state: SessionMonitorState,
    frame_bgr: np.ndarray,
    now_s: float,
) -> None:
    """Append frame JPEG to session 5-second ring buffer and prune expired frames."""
    encoded = _encode_ring_frame(frame_bgr)
    if encoded:
        state.frame_ring.append((float(now_s), encoded))
    cutoff = float(now_s) - RING_BUFFER_WINDOW_SECONDS
    while len(state.frame_ring) > 1 and state.frame_ring[0][0] < cutoff:
        state.frame_ring.popleft()


def get_ring_buffer_stats(session_id: str) -> dict[str, int]:
    """Return current ring buffer frame count and compressed memory footprint in bytes."""
    state = _get_session_state(session_id)
    with _state_lock:
        frame_count = len(state.frame_ring)
        total_bytes = sum(len(item[1]) for item in state.frame_ring)
    return {"frame_count": frame_count, "memory_bytes": total_bytes}


def _write_animated_webp(frames: list[tuple[float, bytes]], dest: Path) -> bool:
    """Encode timestamped JPEG ring frames into a looping animated WebP clip."""
    if not frames:
        return False
    pil_frames: list[Image.Image] = []
    for _, raw in frames:
        try:
            with Image.open(BytesIO(raw)) as im:
                pil_frames.append(im.convert("RGB"))
        except Exception:
            continue
    if not pil_frames:
        return False

    durations: list[int] = []
    for idx in range(len(frames)):
        if idx + 1 < len(frames):
            delta_ms = int(round((frames[idx + 1][0] - frames[idx][0]) * 1000.0))
            durations.append(max(120, min(1000, delta_ms)))
        else:
            durations.append(300)

    dest.parent.mkdir(parents=True, exist_ok=True)
    if len(pil_frames) == 1:
        pil_frames[0].save(str(dest), format="WEBP", quality=72, method=0)
    else:
        target_size = pil_frames[0].size
        normalized_frames = [
            frame if frame.size == target_size else frame.resize(target_size, Image.Resampling.BILINEAR)
            for frame in pil_frames
        ]
        normalized_frames[0].save(
            str(dest),
            format="WEBP",
            save_all=True,
            append_images=normalized_frames[1:],
            duration=durations,
            loop=0,
            quality=72,
            method=0,
        )
    return True


def _start_or_refresh_incident_clip(
    session_id: str,
    trigger_ts: float,
    incidents_dir: str,
    fallback_frame_bgr: np.ndarray | None = None,
) -> str:
    """Save an animated WebP clip spanning [trigger_ts - 3s, trigger_ts] and queue +2s updates."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    clip_dest = Path(incidents_dir) / f"{session_id}_{stamp}_{uuid4().hex[:6]}_clip.webp"
    pre_start = float(trigger_ts) - CLIP_PRE_SECONDS
    post_end = float(trigger_ts) + CLIP_POST_SECONDS

    state = _get_session_state(session_id)
    with _state_lock:
        selected = [
            item
            for item in state.frame_ring
            if pre_start <= item[0] <= float(trigger_ts) + 0.05
        ]
        if not selected and fallback_frame_bgr is not None:
            enc = _encode_ring_frame(fallback_frame_bgr)
            if enc:
                selected = [(float(trigger_ts), enc)]

    if not _write_animated_webp(selected, clip_dest):
        return ""

    with _state_lock:
        state.pending_clips.append(
            {
                "pre_start": pre_start,
                "end_ts": post_end,
                "clip_path": clip_dest.as_posix(),
                "last_len": len(selected),
            }
        )
    return clip_dest.as_posix()


def refresh_pending_incident_clips(session_id: str, now_s: float) -> list[str]:
    """Extend active incident clips with post-trigger frames up to +2 s after the trigger."""
    state = _get_session_state(session_id)
    work: list[tuple[Path, list[tuple[float, bytes]]]] = []
    with _state_lock:
        if not state.pending_clips:
            return []
        remaining: list[dict[str, Any]] = []
        for entry in state.pending_clips:
            pre_start = float(entry["pre_start"])
            end_ts = float(entry["end_ts"])
            frames = [
                item
                for item in state.frame_ring
                if pre_start <= item[0] <= end_ts + 0.05
            ]
            if len(frames) > int(entry["last_len"]):
                entry["last_len"] = len(frames)
                work.append((Path(str(entry["clip_path"])), frames))
            if float(now_s) < end_ts:
                remaining.append(entry)
        state.pending_clips = remaining

    updated_paths: list[str] = []
    for dest, frames in work:
        if _write_animated_webp(frames, dest):
            updated_paths.append(dest.as_posix())
    return updated_paths


def record_event_snapshot_clip(
    session_id: str,
    frame_bgr: np.ndarray | None,
    incidents_dir: str,
    timestamp_s: float | None = None,
) -> str:
    """Append a browser/event snapshot to the ring buffer and build a 5s incident clip."""
    now_s = timestamp_s if timestamp_s is not None else time.monotonic()
    state = _get_session_state(session_id)
    with _state_lock:
        if frame_bgr is not None:
            _append_frame_to_ring_locked(state, frame_bgr, now_s)
        has_frames = len(state.frame_ring) > 0
    if not has_frames and frame_bgr is None:
        return ""
    return _start_or_refresh_incident_clip(
        session_id=session_id,
        trigger_ts=now_s,
        incidents_dir=incidents_dir,
        fallback_frame_bgr=frame_bgr,
    )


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
                    clip_path=flag.get("clip_path") or None,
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
    now_s = float(inspection.get("timestamp_s") or (timestamp_s if timestamp_s is not None else time.monotonic()))
    refresh_pending_incident_clips(session_id, now_s)
    raw_flags = inspection["flags"]
    if not raw_flags:
        return [], inspection

    new_episode_flags = inspection.get("new_episode_flags") or []
    iso_ts = datetime.now(timezone.utc).isoformat()
    frame_path = (
        _save_incident_frame(inspection["frame_bgr"], session_id, cfg.incidents_dir)
        if new_episode_flags
        else ""
    )
    clip_path = (
        _start_or_refresh_incident_clip(
            session_id,
            trigger_ts=now_s,
            incidents_dir=cfg.incidents_dir,
            fallback_frame_bgr=inspection["frame_bgr"],
        )
        if new_episode_flags
        else ""
    )
    latency_ms = inspection["latency_ms"]

    emitted_flags = [
        {
            "type": item["type"],
            "timestamp": iso_ts,
            "confidence": float(item["confidence"]),
            "frame_path": frame_path,
            "clip_path": clip_path or None,
            "latency_ms": latency_ms,
        }
        for item in raw_flags
    ]
    new_keys = {_normalize_monitor_episode_key(item["type"]) for item in new_episode_flags}
    episode_rows: list[dict[str, Any]] = []
    seen_row_keys: set[str] = set()
    for flag in emitted_flags:
        ep_key = _normalize_monitor_episode_key(flag["type"])
        if ep_key in new_keys and ep_key not in seen_row_keys:
            seen_row_keys.add(ep_key)
            episode_rows.append(flag)
    _persist_incidents(db, session_id, episode_rows)
    return emitted_flags, inspection


def evaluate_periodic_identity_recheck(
    session_id: str,
    frame_bgr: np.ndarray,
    enrollment_photo_path: str | None,
    *,
    student_id: str | None = None,
    attempt_number: int | None = None,
    interval_minutes: float = 5.0,
    consecutive_required: int = 3,
    now_s: float | None = None,
    db: OrmSession | None = None,
    config: MonitorConfig | None = None,
) -> dict[str, Any]:
    """Compare live frame against reference photo periodically; emit 'different_person' on N misses."""
    if not enrollment_photo_path or not Path(enrollment_photo_path).is_file():
        return {"checked": False, "flagged": False, "flag": None, "episode_increment": 0}

    now = now_s if now_s is not None else time.monotonic()
    interval_sec = max(0.0, float(interval_minutes) * 60.0)
    with _state_lock:
        state = _get_session_state(session_id)
        if state.last_identity_recheck_at is None:
            # Anchor timer at start of monitoring so checks run every N minutes.
            state.last_identity_recheck_at = now
            if interval_sec > 0.0:
                return {"checked": False, "flagged": False, "flag": None, "episode_increment": 0}
        in_streak = state.identity_recheck_failures > 0
        elapsed = now - state.last_identity_recheck_at
        if not in_streak and elapsed < interval_sec:
            return {"checked": False, "flagged": False, "flag": None, "episode_increment": 0}

    from app.identity import verify_identity

    res = verify_identity(frame_bgr, enrollment_photo_path)
    matched = bool(res.get("verified"))
    distance = float(res.get("distance", 1.0))
    reason = str(res.get("reason") or "")

    with _state_lock:
        state = _get_session_state(session_id)
        if matched:
            state.last_identity_recheck_at = now
            state.identity_recheck_failures = 0
            return {"checked": True, "verified": True, "distance": distance, "flagged": False, "flag": None, "episode_increment": 0}
        if reason in ("no_face", "unreadable_image", "enrollment_no_face", "enrollment_multiple_faces"):
            # Do not count empty/absent frame as a different_person swap or reset the timer; retry on next face frame.
            return {"checked": False, "verified": False, "distance": distance, "flagged": False, "flag": None, "episode_increment": 0}
        state.last_identity_recheck_at = now
        state.identity_recheck_failures += 1
        fail_count = state.identity_recheck_failures
        if fail_count < max(1, int(consecutive_required)):
            return {"checked": True, "verified": False, "distance": distance, "failures": fail_count, "flagged": False, "flag": None, "episode_increment": 0}
        state.identity_recheck_failures = 0
        raw_flag = {"type": "different_person", "confidence": distance}
        new_eps = _record_monitor_episodes(state, [raw_flag], now)

    cfg = config or load_monitor_config()
    frame_path = _save_incident_frame(frame_bgr, session_id, cfg.incidents_dir)
    clip_path = record_event_snapshot_clip(session_id, frame_bgr, cfg.incidents_dir, timestamp_s=now)
    iso_ts = datetime.now(timezone.utc).isoformat()
    emitted = {
        "type": "different_person",
        "timestamp": iso_ts,
        "confidence": distance,
        "frame_path": frame_path,
        "clip_path": clip_path or None,
        "latency_ms": 0.0,
    }
    if new_eps:
        owns_session = db is None
        session_db = db or SessionLocal()
        try:
            session_db.add(
                Incident(
                    session_id=session_id,
                    student_id=student_id,
                    attempt_number=attempt_number,
                    type="different_person",
                    timestamp=iso_ts,
                    frame_path=frame_path,
                    clip_path=clip_path or None,
                    confidence=distance,
                    latency_ms=0.0,
                    data_json=json.dumps({"consecutive_failures": fail_count, "reason": res.get("reason")}),
                )
            )
            session_db.commit()
        finally:
            if owns_session:
                session_db.close()

    return {
        "checked": True,
        "verified": False,
        "distance": distance,
        "failures": fail_count,
        "flagged": True,
        "flag": emitted,
        "episode_increment": len(new_eps),
    }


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
