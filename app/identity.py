"""Offline face identity verification using InsightFace (buffalo_s on CPU ONNXRuntime)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

DEFAULT_IDENTITY_CONFIG_PATH = Path("data/identity_config.json")


class IdentityConfig(BaseModel):
    """Configurable thresholds and model settings for identity verification."""

    model_name: str = Field(default="buffalo_s")
    det_size: tuple[int, int] = Field(default=(320, 320))
    cosine_distance_threshold: float = Field(default=0.60, ge=0.0, le=2.0)
    uploads_dir: str = Field(default="data/uploads")


_app_lock = threading.Lock()
_face_app_cache: dict[tuple[str, tuple[int, int]], Any] = {}


def load_identity_config(config_path: Path = DEFAULT_IDENTITY_CONFIG_PATH) -> IdentityConfig:
    """Load identity verification configuration from JSON or fall back to defaults."""
    if not config_path.exists():
        return IdentityConfig()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return IdentityConfig.model_validate(raw)


def _get_face_analyzer(model_name: str, det_size: tuple[int, int]) -> Any:
    """Lazily load and cache InsightFace FaceAnalysis on CPUExecutionProvider."""
    key = (model_name, det_size)
    with _app_lock:
        if key not in _face_app_cache:
            from insightface.app import FaceAnalysis

            analyzer = FaceAnalysis(name=model_name, providers=["CPUExecutionProvider"])
            analyzer.prepare(ctx_id=-1, det_size=det_size)
            _face_app_cache[key] = analyzer
        return _face_app_cache[key]


def decode_image(source: np.ndarray | bytes | str | Path) -> np.ndarray | None:
    """Decode an image from BGR ndarray, raw bytes, or filesystem path."""
    if isinstance(source, np.ndarray):
        if source.size == 0 or source.ndim < 2:
            return None
        return source
    if isinstance(source, (bytes, bytearray)):
        if not source:
            return None
        buffer = np.frombuffer(source, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        return image if image is not None and image.size > 0 else None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            return None
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return image if image is not None and image.size > 0 else None
    return None


def _extract_single_embedding(
    analyzer: Any,
    image: np.ndarray,
) -> tuple[np.ndarray | None, str | None]:
    """Detect faces in an image and return normalized embedding if exactly one face exists."""
    faces = analyzer.get(image)
    if not faces:
        return None, "no_face"
    if len(faces) > 1:
        return None, "multiple_faces"

    embedding = np.asarray(faces[0].normed_embedding, dtype=np.float32)
    norm = float(np.linalg.norm(embedding))
    if norm == 0.0:
        return None, "no_face"
    return embedding / norm, None


def validate_reference_face(
    source: np.ndarray | bytes | str | Path,
    config: IdentityConfig | None = None,
) -> dict[str, Any]:
    """Ensure a candidate reference photo is readable and contains exactly one clear face."""
    img = decode_image(source)
    if img is None:
        return {"valid": False, "face_count": 0, "reason": "unreadable_image"}

    cfg = config or load_identity_config()
    analyzer = _get_face_analyzer(cfg.model_name, cfg.det_size)
    faces = analyzer.get(img)
    count = len(faces) if faces else 0
    if count == 0:
        return {"valid": False, "face_count": 0, "reason": "no_face"}
    if count > 1:
        return {"valid": False, "face_count": count, "reason": "multiple_faces"}

    embedding = np.asarray(faces[0].normed_embedding, dtype=np.float32)
    if float(np.linalg.norm(embedding)) == 0.0:
        return {"valid": False, "face_count": 0, "reason": "no_face"}
    return {"valid": True, "face_count": 1, "reason": "ok"}


def verify_identity(
    frame: np.ndarray | bytes | str | Path,
    enrollment_photo_path: str | Path,
    config: IdentityConfig | None = None,
) -> dict[str, Any]:
    """Verify whether the single face in frame matches the enrollment photo.

    Returns {"verified": bool, "distance": float, "threshold": float, "reason": str}.
    """
    cfg = config or load_identity_config()
    threshold = float(cfg.cosine_distance_threshold)

    enroll_img = decode_image(enrollment_photo_path)
    frame_img = decode_image(frame)
    if enroll_img is None or frame_img is None:
        return {
            "verified": False,
            "distance": 1.0,
            "threshold": threshold,
            "reason": "unreadable_image",
        }

    analyzer = _get_face_analyzer(cfg.model_name, cfg.det_size)
    enroll_emb, enroll_err = _extract_single_embedding(analyzer, enroll_img)
    if enroll_err is not None:
        return {
            "verified": False,
            "distance": 1.0,
            "threshold": threshold,
            "reason": f"enrollment_{enroll_err}",
        }

    frame_emb, frame_err = _extract_single_embedding(analyzer, frame_img)
    if frame_err is not None:
        return {
            "verified": False,
            "distance": 1.0,
            "threshold": threshold,
            "reason": frame_err,
        }

    cosine_similarity = float(np.dot(enroll_emb, frame_emb))
    distance = round(max(0.0, min(2.0, 1.0 - cosine_similarity)), 4)
    verified = distance <= threshold
    return {
        "verified": verified,
        "distance": distance,
        "threshold": threshold,
        "reason": "ok" if verified else "mismatch",
    }
