"""Offline speech-to-text transcription using faster-whisper (base or small, int8, CPU)."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import wave
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

SUPPORTED_AUDIO_FORMATS = frozenset({".webm", ".wav", ".mp3"})
SUPPORTED_STT_MODELS = ("base", "small")
DEFAULT_STT_CONFIG_PATH = Path("data/stt_config.json")
SAMPLE_RATE_HZ = 16000
SILENCE_PEAK_THRESHOLD = 1e-4


class SttConfig(BaseModel):
    """Configurable local faster-whisper model selection."""

    model_size: Literal["base", "small"] = Field(default="base")
    compute_type: str = Field(default="int8")
    device: str = Field(default="cpu")


_model_lock = threading.Lock()
_whisper_cache: dict[tuple[str, str, str], Any] = {}


def load_stt_config(config_path: Path = DEFAULT_STT_CONFIG_PATH) -> SttConfig:
    """Load STT configuration from JSON or fall back to base int8."""
    if not config_path.exists():
        return SttConfig()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return SttConfig.model_validate(raw)


def save_stt_config(config: SttConfig, config_path: Path = DEFAULT_STT_CONFIG_PATH) -> SttConfig:
    """Persist validated STT model selection to JSON."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config.model_dump(), indent=2) + "\n", encoding="utf-8")
    return config


def _get_whisper_model(model_size: str | None = None, config: SttConfig | None = None) -> Any:
    """Lazily load and cache faster-whisper int8 model on CPU."""
    cfg = config or load_stt_config()
    selected = (model_size or cfg.model_size).strip().lower()
    if selected not in SUPPORTED_STT_MODELS:
        raise ValueError(f"Unsupported STT model '{selected}'. Choose one of: {SUPPORTED_STT_MODELS}")
    key = (selected, cfg.device, cfg.compute_type)
    with _model_lock:
        if key not in _whisper_cache:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            from faster_whisper import WhisperModel

            _whisper_cache[key] = WhisperModel(selected, device=cfg.device, compute_type=cfg.compute_type)
        return _whisper_cache[key]


def _validate_audio_path(path: Path) -> None:
    """Validate audio file existence and supported extension (.webm, .wav, .mp3)."""
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_AUDIO_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_FORMATS))
        raise ValueError(f"Unsupported audio format '{suffix}'. Supported formats: {supported}")


def transcribe(audio_path: str | Path, model_size: str | None = None) -> dict[str, Any]:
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

    model = _get_whisper_model(model_size=model_size)
    segments, _ = model.transcribe(waveform, language="en", vad_filter=True)
    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    word_count = len(re.findall(r"[A-Za-z0-9']+", text))
    wpm = round((word_count / duration_seconds) * 60.0, 2) if (word_count > 0 and duration_seconds > 0.0) else 0.0

    return {
        "text": text,
        "duration_seconds": duration_seconds,
        "words_per_minute": wpm,
    }


def transcribe_with_timing(audio_path: str | Path, model_size: str | None = None) -> dict[str, Any]:
    """Transcribe audio and include leading-pause and segment-pace timing metadata."""
    path = Path(audio_path)
    _validate_audio_path(path)

    empty_timing = {
        "leading_pause_seconds": 0.0,
        "segment_count": 0,
        "wpm_cv": None,
        "long_pause_count": 0,
        "max_pause_seconds": 0.0,
        "mean_word_probability": None,
    }
    if path.stat().st_size == 0:
        return {"text": "", "duration_seconds": 0.0, "words_per_minute": 0.0, "speech_timing": empty_timing}

    from faster_whisper.audio import decode_audio

    try:
        waveform = decode_audio(str(path), sampling_rate=SAMPLE_RATE_HZ)
    except Exception:
        return {"text": "", "duration_seconds": 0.0, "words_per_minute": 0.0, "speech_timing": empty_timing}

    if waveform is None or len(waveform) == 0:
        return {"text": "", "duration_seconds": 0.0, "words_per_minute": 0.0, "speech_timing": empty_timing}

    duration_seconds = round(float(len(waveform)) / SAMPLE_RATE_HZ, 2)
    peak = float(np.max(np.abs(waveform)))
    if peak < SILENCE_PEAK_THRESHOLD:
        return {
            "text": "",
            "duration_seconds": duration_seconds,
            "words_per_minute": 0.0,
            "speech_timing": empty_timing,
        }

    model = _get_whisper_model(model_size=model_size)
    try:
        segments_iter, _ = model.transcribe(
            waveform,
            language="en",
            vad_filter=True,
            word_timestamps=True,
        )
    except TypeError:
        segments_iter, _ = model.transcribe(waveform, language="en", vad_filter=True)
    seg_list = [seg for seg in segments_iter if seg.text and seg.text.strip()]
    text = " ".join(seg.text.strip() for seg in seg_list).strip()
    word_count = len(re.findall(r"[A-Za-z0-9']+", text))
    wpm = round((word_count / duration_seconds) * 60.0, 2) if (word_count > 0 and duration_seconds > 0.0) else 0.0

    leading_pause = round(float(seg_list[0].start), 2) if seg_list else 0.0
    seg_wpms: list[float] = []
    word_probs: list[float] = []
    word_spans: list[tuple[float, float]] = []
    for seg in seg_list:
        seg_words = len(re.findall(r"[A-Za-z0-9']+", seg.text))
        seg_dur = max(float(seg.end) - float(seg.start), 0.25)
        if seg_words >= 3:
            seg_wpms.append((seg_words / seg_dur) * 60.0)
        words = getattr(seg, "words", None) or []
        for w_item in words:
            prob = getattr(w_item, "probability", None)
            if prob is not None:
                word_probs.append(float(prob))
            ws = getattr(w_item, "start", None)
            we = getattr(w_item, "end", None)
            if ws is not None and we is not None:
                word_spans.append((float(ws), float(we)))

    if not word_probs:
        for seg in seg_list:
            alp = getattr(seg, "avg_logprob", None)
            if alp is not None:
                word_probs.append(min(1.0, max(0.0, math.exp(float(alp)))))

    if len(word_spans) >= 2:
        gaps = [max(0.0, word_spans[i][0] - word_spans[i - 1][1]) for i in range(1, len(word_spans))]
    else:
        gaps = [max(0.0, float(seg_list[i].start) - float(seg_list[i - 1].end)) for i in range(1, len(seg_list))]

    long_pause_count = sum(1 for g in gaps if g >= 1.5) + (1 if leading_pause >= 2.0 else 0)
    max_pause_seconds = round(max([leading_pause, *gaps], default=0.0), 2)
    mean_word_probability = round(float(np.mean(word_probs)), 4) if word_probs else None

    wpm_cv: float | None = None
    if len(seg_wpms) >= 2:
        mean_seg_wpm = float(np.mean(seg_wpms))
        if mean_seg_wpm > 0.0:
            wpm_cv = round(float(np.std(seg_wpms) / mean_seg_wpm), 4)

    return {
        "text": text,
        "duration_seconds": duration_seconds,
        "words_per_minute": wpm,
        "speech_timing": {
            "leading_pause_seconds": leading_pause,
            "segment_count": len(seg_list),
            "wpm_cv": wpm_cv,
            "long_pause_count": int(long_pause_count),
            "max_pause_seconds": max_pause_seconds,
            "mean_word_probability": mean_word_probability,
        },
    }


def save_answer_wav(
    raw_audio_bytes: bytes,
    source_filename: str | None,
    dest_dir: str | Path,
    file_stem: str,
) -> str:
    """Persist spoken answer audio as 16 kHz mono PCM WAV in dest_dir and return its POSIX path."""
    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    wav_dest = target_dir / f"{file_stem}.wav"

    suffix = Path(source_filename or "audio.wav").suffix.lower()
    if suffix not in SUPPORTED_AUDIO_FORMATS:
        suffix = ".wav"

    # Write temporary source bytes so faster-whisper's PyAV decoder handles .webm/.mp3/.wav uniformly.
    tmp_src = target_dir / f".tmp_{file_stem}{suffix}"
    try:
        tmp_src.write_bytes(raw_audio_bytes)
        from faster_whisper.audio import decode_audio

        waveform = decode_audio(str(tmp_src), sampling_rate=SAMPLE_RATE_HZ)
        if waveform is not None and len(waveform) > 0:
            pcm = (np.clip(waveform, -1.0, 1.0) * 32767.0).astype(np.int16)
            with wave.open(str(wav_dest), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE_HZ)
                wf.writeframes(pcm.tobytes())
            return wav_dest.as_posix()
    except Exception:
        pass
    finally:
        tmp_src.unlink(missing_ok=True)

    # Fallback: preserve RIFF WAV bytes directly or emit an empty valid WAV header.
    if raw_audio_bytes.startswith(b"RIFF"):
        wav_dest.write_bytes(raw_audio_bytes)
    else:
        with wave.open(str(wav_dest), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE_HZ)
            wf.writeframes(b"")
    return wav_dest.as_posix()
