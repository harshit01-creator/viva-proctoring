"""Tests for Module 4: offline faster-whisper speech-to-text transcription."""

import time
import wave
from pathlib import Path

import av
import numpy as np
import pytest

from app.stt import transcribe

SAMPLE_WAV = Path("tests/fixtures/assets/sample_answer.wav")


def _write_silent_wav(dest: Path, seconds: float = 2.0, sample_rate: int = 16000) -> None:
    """Write a silent 16-bit mono PCM WAV file."""
    num_samples = int(seconds * sample_rate)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_samples)


def _transcode_sample_to_format(src_wav: Path, dest: Path, codec_name: str) -> None:
    """Transcode sample WAV into mp3 or webm (opus) using PyAV for format tests."""
    with av.open(str(src_wav)) as in_container, av.open(str(dest), mode="w") as out_container:
        out_stream = out_container.add_stream(codec_name, rate=16000 if codec_name == "libmp3lame" else 48000)
        resampler = av.audio.resampler.AudioResampler(
            format="fltp" if codec_name != "libmp3lame" else "s16p",
            layout="mono",
            rate=out_stream.rate,
        )
        for frame in in_container.decode(audio=0):
            for resampled in resampler.resample(frame):
                for packet in out_stream.encode(resampled):
                    out_container.mux(packet)
        for packet in out_stream.encode(None):
            out_container.mux(packet)


def test_transcribe_sample_wav_and_latency() -> None:
    """transcribe() accurately transcribes sample_answer.wav and logs latency."""
    assert SAMPLE_WAV.is_file()
    # Warm up WhisperModel once, then time transcription latency.
    transcribe(SAMPLE_WAV)

    t0 = time.perf_counter()
    result = transcribe(SAMPLE_WAV)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    print(f"\n=== STT Latency ({SAMPLE_WAV.name}) ===")
    print(f"Latency: {latency_ms:.2f} ms | Duration: {result['duration_seconds']}s | Text: {result['text']}")

    text_lower = result["text"].lower()
    assert "normalization" in text_lower
    assert "redundancy" in text_lower
    assert result["duration_seconds"] > 3.0
    assert result["words_per_minute"] > 0.0


def test_transcribe_empty_silent_and_unsupported_formats(tmp_path: Path) -> None:
    """transcribe() handles empty files, silent WAVs, and rejects unsupported formats."""
    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    assert transcribe(empty_wav) == {"text": "", "duration_seconds": 0.0, "words_per_minute": 0.0}

    silent_wav = tmp_path / "silent.wav"
    _write_silent_wav(silent_wav, seconds=2.0)
    silent_res = transcribe(silent_wav)
    assert silent_res["text"] == ""
    assert silent_res["duration_seconds"] == 2.0
    assert silent_res["words_per_minute"] == 0.0

    bad_file = tmp_path / "audio.ogg"
    bad_file.write_bytes(b"fake")
    with pytest.raises(ValueError, match="Unsupported audio format"):
        transcribe(bad_file)


def test_transcribe_supports_mp3_and_webm(tmp_path: Path) -> None:
    """transcribe() accepts .mp3 and .webm files."""
    mp3_path = tmp_path / "sample.mp3"
    webm_path = tmp_path / "sample.webm"
    _transcode_sample_to_format(SAMPLE_WAV, mp3_path, "libmp3lame")
    _transcode_sample_to_format(SAMPLE_WAV, webm_path, "libopus")

    mp3_res = transcribe(mp3_path)
    webm_res = transcribe(webm_path)
    assert "normalization" in mp3_res["text"].lower()
    assert "normalization" in webm_res["text"].lower()


def test_stt_small_model_option_and_word_accuracy() -> None:
    """SttConfig supports 'small' int8 and benchmark computes exact word accuracy."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from app.stt import SttConfig, _whisper_cache, transcribe
    from scripts.benchmark_stt import compute_word_accuracy

    acc_exact, wer_exact = compute_word_accuracy(
        "Normalization reduces redundancy.",
        "normalization reduces redundancy",
    )
    assert acc_exact == 100.0 and wer_exact == 0.0

    acc_part, wer_part = compute_word_accuracy("one two three four", "one two five four")
    assert acc_part == 75.0 and wer_part == 25.0

    cfg = SttConfig(model_size="small")
    assert cfg.model_size == "small" and cfg.compute_type == "int8"

    fake_model = SimpleNamespace(
        transcribe=lambda wav, language="en", vad_filter=True: (
            [SimpleNamespace(text="Normalization reduces redundancy.")],
            None,
        )
    )
    _whisper_cache.pop(("small", "cpu", "int8"), None)
    with patch("faster_whisper.WhisperModel", return_value=fake_model) as mock_cls:
        res = transcribe(SAMPLE_WAV, model_size="small")
        mock_cls.assert_called_once_with("small", device="cpu", compute_type="int8")
    _whisper_cache.pop(("small", "cpu", "int8"), None)
    assert "normalization" in res["text"].lower()
