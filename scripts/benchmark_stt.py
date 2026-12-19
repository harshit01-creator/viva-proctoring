"""Side-by-side faster-whisper base vs small (int8) speech transcription benchmark."""

from __future__ import annotations

import argparse
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.scorer import get_question_by_id  # noqa: E402
from app.stt import SUPPORTED_STT_MODELS, transcribe  # noqa: E402


def _normalize_words(text: str) -> list[str]:
    """Extract lowercase alphanumeric word tokens for word accuracy scoring."""
    return re.findall(r"[a-z0-9']+", text.lower())


def compute_word_accuracy(reference: str, hypothesis: str) -> tuple[float, float]:
    """Return (word_accuracy_percent, wer_percent) using word-level Levenshtein distance."""
    ref = _normalize_words(reference)
    hyp = _normalize_words(hypothesis)
    if not ref:
        return (100.0 if not hyp else 0.0), (0.0 if not hyp else 100.0)

    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j

    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    wer = dp[len(ref)][len(hyp)] / len(ref)
    accuracy = max(0.0, 1.0 - wer) * 100.0
    return round(accuracy, 2), round(wer * 100.0, 2)


def record_mic_wav(dest: Path, seconds: float = 10.0, sample_rate: int = 16000) -> Path:
    """Record mono 16 kHz PCM WAV from the default microphone."""
    import sounddevice as sd

    print(f"Press ENTER to start recording {seconds:.0f}s audio from microphone...")
    input()
    print("Recording now — speak clearly...")
    audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.asarray(audio, dtype=np.int16).tobytes())
    print(f"Saved recording to {dest}.")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark faster-whisper base vs small (int8).")
    parser.add_argument("--audio", type=Path, default=None, help="Existing audio file (.wav/.mp3/.webm).")
    parser.add_argument("--seconds", type=float, default=10.0, help="Mic recording duration if --audio omitted.")
    parser.add_argument("--question-id", type=str, default="DBMS-01", help="Question ID for default reference.")
    parser.add_argument("--reference", type=str, default=None, help="Exact spoken reference text.")
    args = parser.parse_args()

    audio_path = args.audio
    if audio_path is None:
        audio_path = record_mic_wav(Path("data/calibration/stt_sample.wav"), seconds=args.seconds)

    ref_text = args.reference
    if not ref_text:
        q = get_question_by_id(args.question_id)
        if q:
            print(f"\nTarget Question ({args.question_id}): {q['question']}")
            ref_text = input("Paste/type the exact text you read (leave blank for latency-only): ").strip()
        else:
            ref_text = ""

    # Warm up both models before timing.
    print("\nWarming up faster-whisper models (base, small int8)...")
    for model_name in SUPPORTED_STT_MODELS:
        transcribe(audio_path, model_size=model_name)

    print("\n=== Speech-to-Text Model Comparison (CPU int8) ===")
    print(f"{'Model':<10} | {'Time (ms)':<10} | {'Word Acc %':<10} | {'WER %':<8} | Transcript")
    print("-" * 100)
    for model_name in SUPPORTED_STT_MODELS:
        t0 = time.perf_counter()
        res = transcribe(audio_path, model_size=model_name)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if ref_text:
            acc, wer = compute_word_accuracy(ref_text, res["text"])
            acc_str, wer_str = f"{acc:.2f}%", f"{wer:.2f}%"
        else:
            acc_str, wer_str = "N/A", "N/A"
        print(f"{model_name:<10} | {dt_ms:<10.2f} | {acc_str:<10} | {wer_str:<8} | {res['text']}")


if __name__ == "__main__":
    main()
