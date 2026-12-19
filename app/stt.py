"""Offline speech-to-text transcription using faster-whisper (base, int8, CPU)."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

SUPPORTED_AUDIO_FORMATS = frozenset({".webm", ".wav", ".mp3"})
SAMPLE_RATE_HZ = 16000
SILENCE_PEAK_THRESHOLD = 1e-4

_model_lock = threading.Lock()
_whisper_model: Any = None


def _get_whisper_model() -> Any:
    """Lazily load and cache faster-whisper base int8 model on CPU."""
    global _whisper_model
    with _model_lock:
        if _whisper_model is None:
            from faster_whisper import WhisperModel

            _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
        return _whisper_model


def _validate_audio_path(path: Path) -> None:
    """Validate audio file existence and supported extension (.webm, .wav, .mp3)."""
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_AUDIO_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_FORMATS))
        raise ValueError(f"Unsupported audio format '{suffix}'. Supported formats: {supported}")


def transcribe(audio_path: str | Path) -> dict[str, Any]:
    """Transcribe an audio file (.webm, .wav, .mp3) offline on CPU.

    Returns {"text": str, "duration_seconds": float, "words_per_minute": float}.
    """
    path = Path(audio_path)
    _validate_audio_path(path)

    if path.stat().st_size == 0:
        return {"text": "", "duration_seconds": 0.0, "words_per_minute": 0.0}

    from faster_whisper.audio import decode_audio

    try:
        waveform = decode_audio(str(path), sampling_rate=SAMPLE_RATE_HZ)
    except Exception:
        return {"text": "", "duration_seconds": 0.0, "words_per_minute": 0.0}

    if waveform is None or len(waveform) == 0:
        return {"text": "", "duration_seconds": 0.0, "words_per_minute": 0.0}

    duration_seconds = round(float(len(waveform)) / SAMPLE_RATE_HZ, 2)
    peak = float(np.max(np.abs(waveform)))
    if peak < SILENCE_PEAK_THRESHOLD:
        return {"text": "", "duration_seconds": duration_seconds, "words_per_minute": 0.0}

    model = _get_whisper_model()
    segments, _ = model.transcribe(waveform, language="en", vad_filter=True)
    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    word_count = len(re.findall(r"[A-Za-z0-9']+", text))
    wpm = round((word_count / duration_seconds) * 60.0, 2) if (word_count > 0 and duration_seconds > 0.0) else 0.0

    return {
        "text": text,
        "duration_seconds": duration_seconds,
        "words_per_minute": wpm,
    }
