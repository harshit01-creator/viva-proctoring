# Project Summary — Offline Viva Proctoring System

**Team Mercu (KPRIET) — HackWithAMYPO 2026 (PS5 + PS1)**

## Problem
Traditional online viva and oral exams either rely on expensive cloud AI APIs and human proctors or fail in low-connectivity environments. Existing automated graders often reward keyword-stuffing, and running multiple vision, speech, and language models on an 8 GB CPU-only machine can easily exhaust memory unless compute is actively managed.

## Solution
We built an **end-to-end, 100% offline viva proctoring and automated evaluation platform** that runs on a standard CPU-only laptop (`Python 3.11.9`, FastAPI, SQLite, Docker):

1. **Identity Gate:** Before an exam begins, the candidate's webcam snapshot is compared locally against their enrollment photo using InsightFace (`buffalo_s`). Mismatches, missing faces, or multi-face frames block the session immediately.
2. **Real-Time Malpractice Monitor:** Every 500 ms, webcam frames are checked locally with `YOLOv8n` (flagging phones, laptops, or books only after 2 consecutive detections to avoid flicker) and `MediaPipe FaceLandmarker` (flagging multiple faces immediately, and absence or >25° gaze-away lasting over 3 seconds). Every flag saves the evidence frame and logs latency to SQLite.
3. **Offline Voice Transcription & Adaptive Viva Flow:** Student spoken answers (`.webm`, `.wav`, `.mp3`) are transcribed locally by `faster-whisper` (`base`, `int8`). If a student scores under 50% on a question, `flow.py` asks one targeted follow-up question for the first missed concept before moving on.
4. **Anti-Trap Concept & Communication Grading:** Each answer is evaluated concept-by-concept—verifying keyword hits with MiniLM clause similarity and a 6-word negation check, comparing paraphrased sentences against plain-English `alt_phrases`, and invoking local Ollama `qwen2.5:3b` (`temperature=0`, JSON) only when needed. Communication quality is scored separately using speaking pace (WPM), filler words, and offline grammar checking.
5. **Adaptive Resource Router (PS1):** Before heavy LLM calls, `router.py` inspects live `psutil` RAM/CPU %, active sessions, and queue depth to choose between `full_llm`, `similarity_fallback`, an in-memory LRU `cache`, or a bounded `asyncio` `queue`.
6. **Instructor Dashboard & Reports:** Instructors can inspect session risk badges, concept-level marks, communication metrics, and incident frame thumbnails at `/dashboard`, export JSON/HTML reports, or run live webcam+mic sessions at `/dashboard/session-demo`.

## Key Measured Results
- **43 / 43 automated tests passing**, including end-to-end verification from photo login through audio/text answers, frame flagging, and report generation.
- **Anti-keyword-trap accuracy:** Exact answers score `5.0/5.0`, paraphrased answers score `60%–100%`, and keyword-stuffed wrong answers drop from `4–5/5` down to `0.0–1.0/5.0`.
- **CPU speed & footprint:** `54.3 ms` average per proctoring frame (~18 FPS capacity), `~0.72–1.02s` to transcribe a 5.6s answer, and `~1.03 GB` Python process RAM with all vision/speech/embedding models active.
