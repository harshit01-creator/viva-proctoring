# Project Summary — Offline Viva Proctoring System

**Team Mercu (KPRIET) — HackWithAMYPO 2026 (PS5 + PS1)** — Designed and built by **G V Harshit Narayan** (Team Leader); registered teammate: **Shri Karthick A**.

## Problem
Traditional online viva and oral exams either rely on expensive cloud AI APIs and human proctors or fail in low-connectivity environments. Existing automated graders often reward keyword-stuffing, and running multiple vision, speech, and language models on an 8 GB CPU-only machine can easily exhaust memory unless compute is actively managed.

## Solution
Designed and built by **G V Harshit Narayan** as an **end-to-end, 100% offline viva proctoring and automated evaluation platform** that runs on a standard CPU-only laptop (`Python 3.11.9`, FastAPI, SQLite, Docker):

1. **Identity Gate:** Before an exam begins, the candidate's webcam snapshot is compared locally against their enrollment photo using InsightFace (`buffalo_s`). Mismatches, missing faces, or multi-face frames block the session immediately.
2. **Real-Time Malpractice Monitor:** Every 500 ms, webcam frames are checked locally with `YOLOv8n` (flagging phones, laptops, or books only after 2 consecutive detections to avoid flicker) and `MediaPipe FaceLandmarker` (flagging multiple faces immediately, and absence or >25° gaze-away lasting over 3 seconds). Every flag saves the evidence frame and logs latency to SQLite.
3. **Offline Voice Transcription & Adaptive Viva Flow:** Student spoken answers (`.webm`, `.wav`, `.mp3`) are transcribed locally by `faster-whisper` (`base`, `int8`). If a student scores under 50% on a question, `flow.py` asks one targeted follow-up question for the first missed concept before moving on.
4. **Two-Stage Anti-Trap Grading (`score_answer_initial` + background `llm_refined`):** Each answer returns immediately with keyword-candidate + MiniLM similarity marks (checking 6-word negation patterns and `alt_phrases`) and the next viva question, marking unresolved borderline concepts `pending_llm`. A background worker then batches up to 4 `pending_llm` concepts in one local Ollama `qwen2.5:3b` call (`temperature=0`, JSON list), updates final marks (`via="llm_refined"`) and the stored report, or finalizes with similarity rules if Ollama is busy/unavailable. Communication quality is scored using speaking pace (WPM), filler words, and offline grammar checking.
5. **Adaptive Resource Router (PS1):** Before heavy LLM calls, `router.py` inspects live `psutil` RAM/CPU %, active sessions, and queue depth to choose between `full_llm`, `similarity_fallback`, an in-memory LRU `cache`, or a bounded `asyncio` `queue`.
6. **Instructor Dashboard & Reports:** Both `/dashboard` and `/dashboard/session-demo` poll every 2 seconds, displaying `"refining..."` while background LLM verification runs and updating to final marks when finalized. Reports clearly mark which answers were `llm_refined`.

## Key Measured Results
- **50 / 50 automated tests passing**, including `< 500 ms` non-blocking `/answer` response, early `"pending"` report race checks, real-photo InsightFace verification, and end-to-end audio/text/frame proctoring.
- **Responsive live scoring in Docker:** `POST /answer` responds in **`134.82–217.38 ms`** immediately using similarity rules, and background batched `qwen2.5:3b` refinement finalizes 3 borderline concepts in **`1,430.74 ms`**.
- **Anti-keyword-trap accuracy:** Exact answers score `5.0/5.0`, paraphrased answers score `60%–100%`, and keyword-stuffed wrong answers drop from `4–5/5` down to `0.0–1.0/5.0`.
- **CPU speed & footprint:** `49.6–54.3 ms` average per proctoring frame (~18–20 FPS capacity), `~0.72–1.40 s` to transcribe a 5.6 s answer, and `3.77 GB` total system RSS (`1.70 GB` API + `2.06 GB` CPU-only Ollama, well under the `8 GB` limit).
