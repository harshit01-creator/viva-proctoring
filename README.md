# Offline Viva Proctoring System

**Team Mercu — KPRIET** (HackWithAMYPO 2026, PS5 integrated with PS1) — Designed and built by **G V Harshit Narayan** (Team Leader); registered teammate: **Shri Karthick A**.

An offline, CPU-only viva proctoring and automated concept-based evaluation system built with Python `3.11.9`, FastAPI, SQLite, local vision/speech/LLM models, and an adaptive resource router.

## What It Does
- **Face Identity Verification & Periodic Re-check (`app/identity.py`, `app/monitor.py`):** Validates uploaded reference photos (`1` clear face required; rejects `0` or multiple faces) using InsightFace (`buffalo_s`, ONNXRuntime CPU), verifies the candidate's live webcam frame before starting (logging `identity_mismatch` frames without consuming the code, and locking the student after `3` consecutive mismatches until an instructor unlocks them), and runs periodic in-session face re-checks every `5` minutes (raising `different_person` after `3` consecutive mismatched checks, ignoring absent frames).
- **Live Malpractice Monitoring (`app/monitor.py`):** Inspects frames on CPU using `YOLOv8s` (`imgsz=640` + `lower_half_upscale_2x=true`, per-class confidences `cell phone=0.30`, `laptop=0.35`, `book=0.25`, `consec=2`, grouped in reports/dashboard under `unauthorized_object` while retaining specific YOLO class details, plus a face-overlap guard requiring `conf >= 0.60` and `height >= 0.35x` face height when overlapping the face region to eliminate hand-on-cheek false alarms), `MediaPipe FaceLandmarker` (`num_faces=4`, `min_conf=0.30`, with `IoU > 0.50` / `IoMin > 0.65` duplicate-box deduplication), and `InsightFace SCRFD` secondary fallback (`det_size=(640, 640)`, `det_thresh=0.35` when MediaPipe finds `<= 1` face, catching distant/dim secondary faces for `multiple_faces` with `confirm=2` and 5-keypoint profile yaw for `gaze_away > 15°`), saving flagged frames to `data/incidents/` and logging `Incident` rows.
- **Offline Speech-to-Text (`app/stt.py`):** Transcribes `.webm`, `.wav`, and `.mp3` audio answers locally using `faster-whisper` (`base` or switchable `small`, `int8`, CPU).
- **Two-Stage Concept & Communication Scoring (`app/scorer.py`, `app/refinement.py`):** Evaluates answers in two stages so `POST /session/{id}/answer` stays under `< 500 ms` during live interviews:
  1. **Immediate stage (`score_answer_initial`):** Runs keyword-candidate matching (with MiniLM clause similarity and 6-word negation check) plus `all-MiniLM-L6-v2` semantic similarity against concept text + `alt_phrases`. Returns provisional similarity marks and next question immediately, marking unresolved borderline/candidate concepts as `via="pending_llm"`.
  2. **Background refinement (`app/refinement.py`):** Sends `pending_llm` concepts in a single batched local Ollama `qwen2.5:3b` (`temperature=0`, JSON array schema, max 4 concepts/call) through `router.py`, updates the `Answer` row (`via="llm_refined"` and final marks) and stored report snapshot, or finalizes with similarity rules if the router forces `similarity_fallback` or Ollama is unreachable. Communication quality is scored synchronously via speaking pace (WPM), filler words, and offline grammar checking.
- **Adaptive Question Flow (`app/flow.py`):** Progresses through `data/question_bank.json` and asks up to 1 targeted follow-up question when a candidate scores `< 50%`.
- **Adaptive Resource Router (`app/router.py`, PS1):** Uses `psutil` RAM/CPU %, active SQLite sessions, and queue depth to route heavy calls across `full_llm`, `similarity_fallback`, in-memory LRU `cache`, or bounded `asyncio` `queue`.
- **Browser-Integrity Monitoring (`app/static/session_demo.html`, `app/routers/session.py`):** While `sessionState === "active"` (with the `Browser lock` toggle enabled), locks fullscreen and `navigator.keyboard.lock()` on start, displays an opaque `"Return to fullscreen to continue"` blocker if exited, detects and flags `tab_switch`, `window_blur`, `fullscreen_exit`, `copy_paste_attempt` (`copy`/`cut`/`paste`/`select_all`/right-click), and `devtools_shortcut` (`F12`, `Ctrl+Shift+I/J/C`, `Ctrl+U`, `Ctrl+P`, `Ctrl+S`), alerts with a `0.25 s` `880 Hz` Web Audio beep + flash (`1/s` global cap, `5 s` cooldown per monitor flag), and cleanly unlocks everything via `End Session` (`scripts/start_exam_kiosk.bat` launches Edge in kiosk mode).
- **Consolidated Reports, Incident Photos, Live Dashboard & Instructor Auth (`app/report.py`, `app/auth.py`, `app/assignments.py`, `app/routers/dashboard.py`, `app/routers/students.py`):** Every monitor flag **and** browser-integrity violation (`tab_switch`, `window_blur`, `fullscreen_exit`, `copy_paste_attempt`, `devtools_shortcut`, `different_person`) captures a live camera snapshot into `data/incidents/` (displaying `"no photo available"` if unavailable), with clickable thumbnails, an incident-type filter, security events (`identity_mismatch`, `reuse_attempt`, `tamper_attempt`), and re-access grant history. Instructor access codes (`6–12` alphanumeric, custom or generated) are stored PBKDF2-SHA256 hashed (`access_code_hash`), shown only once at issuance, permanently consumed on start (`reuse_attempt` logged on retry), and extendable only via instructor `Grant re-access` (`max_attempts` default `2`, preserving prior attempts). Sessions finalize immediately on completion, End click, or violation termination, updating `/dashboard`'s auto-refreshing (`3 s`) **Recently Finished** (newest-first, row-flash) and **In Progress** tables plus `/dashboard/student/{id}` multi-attempt history. Instructor routes require `VIVA_INSTRUCTOR_PASSWORD` (`HttpOnly`, `SameSite=Strict`, `8 h` cookie; `5/min` rate limit; refuses startup unless `VIVA_DEV_MODE=1`); student tokens (`X-Session-Token`) cannot read instructor reports or photos.
- **Privacy & Photo Retention (`scripts/purge_incidents.py`):** Incident photos are **face photos and personal data**. `data/incidents/` is gitignored and excluded from the Docker image (`.dockerignore`); `data/risk_config.json` configures `incident_retention_days: 30` for periodic cleanup via `scripts/purge_incidents.py`.

## Architecture

```mermaid
flowchart LR
    UI["Browser / Webcam Demo (/dashboard/session-demo)"] -->|POST /session/start| ID["identity.py (InsightFace buffalo_s)"]
    UI -->|POST /session/:id/frame| MON["monitor.py (YOLOv8s + MediaPipe + SCRFD)"]
    UI -->|POST /session/:id/answer| STT["stt.py (faster-whisper base/small int8)"]
    STT --> SCO["scorer.py (Keywords + MiniLM + Ollama qwen2.5:3b)"]
    SCO -->|route_request| RTR["router.py (psutil RAM/CPU + LRU + Queue)"]
    RTR -->|full_llm| OLL["Local Ollama qwen2.5:3b"]
    SCO --> FLW["flow.py (Follow-up & Question Bank)"]
    ID --> DB[("SQLite (students, sessions, incidents, answers)")]
    MON --> DB
    SCO --> DB
    DB --> REP["report.py (/report & /report.html)"]
    REP --> DASH["Instructor Dashboard (/dashboard)"]
```

## Requirements
- **Python:** `3.11.9` (not 3.14)
- **Local LLM:** [Ollama](https://ollama.com) running locally with `qwen2.5:3b` pulled (`ollama pull qwen2.5:3b`)
- **Java (optional, recommended):** Temurin JRE 17+ for full offline `language_tool_python` grammar checking (falls back to built-in rule-based checks if absent)
- **Hardware:** CPU-only host (tested on Windows host; **`3.83 GB`** total RSS = `1.78 GB` API with `YOLOv8s` + `2.05 GB` CPU-only Ollama under active session, well within the `8 GB` limit)

## Quick Setup (5 Commands)

Ensure the Ollama service is running (`ollama serve` or the Ollama desktop app), set `VIVA_INSTRUCTOR_PASSWORD`, then run:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:VIVA_INSTRUCTOR_PASSWORD = "your-demo-password"
python -m uvicorn app.main:app --reload
```

Open:
- Instructor Login & Dashboard: http://127.0.0.1:8000/login -> http://127.0.0.1:8000/dashboard
- Assign Students & Print Access Codes: http://127.0.0.1:8000/dashboard/students
- Student Exam Portal (Access Code): http://127.0.0.1:8000/dashboard/session-demo
- OpenAPI / Swagger UI: http://127.0.0.1:8000/docs

*(Optional OpenCV local webcam demo script: `python scripts/webcam_demo.py --fps 2.5`)*

## Docker Setup

Ensure Docker Desktop is running and `ollama serve` is active on the host, then:

```powershell
$env:VIVA_INSTRUCTOR_PASSWORD = "your-demo-password"
docker compose up --build
```

- Exposes the API on port `8000` with persistent volumes for `data/incidents` and the SQLite database (`/app/data/db/viva_proctoring.db`).
- Passes `OLLAMA_HOST=http://host.docker.internal:11434` so the container calls your host Ollama instance without cloud APIs.
- Pre-caches `yolov8n.pt`, `yolov8s.pt`, `face_landmarker.task`, `buffalo_s`, `all-MiniLM-L6-v2`, and `faster-whisper` (`base`) into the image at build time for 100% offline runtime.
- **Rehearsal / Dev Mode:** Browser lock and alert beeps are always on for students, and `VIVA_INSTRUCTOR_PASSWORD` is mandatory on startup (set it in your shell or locally in `docker-compose.yml` — never commit real passwords). For rehearsal only, uncomment `# - VIVA_DEV_MODE=1` in [docker-compose.yml](docker-compose.yml) (disables fullscreen lock, beeps, and missing-password startup check). Always keep **laptop speaker volume raised** before starting a live session so the start-click `Sound check` and `1000 Hz` violation pulses are audible.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service health check (`{"status": "ok"}`) |
| `GET` | `/login`, `POST /login`, `POST /logout` | Instructor login UI, signed `HttpOnly`/`SameSite=Strict` cookie (`8 h`), and logout (`5/min` rate limit) |
| `POST` | `/session/lookup`, `POST /session/start` | Verify two-field Student ID + hashed one-time access code (`404`/`409`/`410`/`423`), check live face vs reference photo (`identity_mismatch` locks after `3` fails), consume code, issue `session_token` |
| `POST` | `/session/{session_id}/frame` | Inspect webcam frame (`YOLOv8s` + MediaPipe + SCRFD) with student `X-Session-Token` |
| `POST` | `/session/{session_id}/event` | Log monitor or browser event with optional camera JPEG snapshot (student `X-Session-Token`) |
| `POST` | `/session/{session_id}/answer` | Enforce fixed/seeded paper order, accept audio/transcript, return instant score + trigger background LLM refinement |
| `GET` | `/session/{session_id}/status` | Student-safe refinement/marks status poll (`X-Session-Token`, no incidents/photos) |
| `GET` | `/session/{session_id}/report`, `/report.html` | **Instructor-only** consolidated JSON/HTML report with incident thumbnails & type filter |
| `GET` | `/incidents/{filename}` | **Instructor-only** saved incident frame JPEG endpoint (never served to students) |
| `GET` | `/sessions*`, `/sessions/live`, `/router/status`, `/dashboard*` | **Instructor-only** live `Recently finished` / `In progress` feed, paginated sessions, multi-attempt student history, CSV export, student & code management (`/api/students*`), tools |
| `GET` | `/dashboard/session-demo` | Offline student viva UI (2-field Student ID + Access code entry, read-only assignment, top mirrored preview, mandatory lock & alerts) |
| `GET` | `/risk/config` | Violation limits (`max_violations`, `warn_at`), `frame_interval_ms`, and strict mode state |

## Configuration Files

| File | Purpose |
|---|---|
| [data/question_bank.json](data/question_bank.json) | 10 DBMS viva questions with 3–5 concepts, keywords, 3 `alt_phrases`, and 1 `followup` each |
| [data/identity_config.json](data/identity_config.json) | InsightFace model (`buffalo_s`), `det_size`, cosine distance threshold (`0.60`), upload dir |
| [data/monitor_config.json](data/monitor_config.json) | `YOLOv8s` `imgsz=640` + conditional 2x lower-half pass, per-class conf (`phone=0.30`, `laptop=0.35`, `book=0.25`), `2-of-3` frame window, phone face-overlap guard (`0.60`, `hRatio=0.35`), `frame_interval_ms=300`, `multiple_faces` confirm (`2`), `no_face`/`gaze_away` `3.0s`, 3s neutral yaw baseline + 5-frame median + `20°` yaw (`5°` hysteresis) + pitch guard |
| [data/stt_config.json](data/stt_config.json) | `faster-whisper` model size (`base` or `small`, `int8`, CPU) |
| [data/scorer_config.json](data/scorer_config.json) | MiniLM thresholds (`0.45`/`0.60`/`0.40`/`0.50`), negation patterns (`6`-word window), `qwen2.5:3b` (`temp=0.0`), filler list |
| [data/router_config.json](data/router_config.json) | `70%`/`85%` RAM/CPU routing bands, LRU cache size (`128`), queue wait (`2.0s`), history limit (`20`) |
| [data/risk_config.json](data/risk_config.json) | Risk, violation, and face re-check thresholds (`medium >= 1`, `high >= 3`, browser `>= 1` medium / `>= 3` or `> 30s` high, `max_violations=5`, `warn_at=3`, `face_recheck_interval_minutes=5.0`, `face_recheck_consecutive_failures=3`, `incident_retention_days=30`) |
| [data/report_config.json](data/report_config.json) | Legacy risk fallback thresholds (`medium >= 1` incident, `high >= 3` incidents) |

## Running Tests

```powershell
.\venv\Scripts\Activate.ps1
python -m pytest -v -s
```

Exported OpenAPI specification: [docs/openapi.json](docs/openapi.json)  
Additional docs: [docs/MODEL_CARD.md](docs/MODEL_CARD.md), [docs/EVALUATION.md](docs/EVALUATION.md), [docs/SUMMARY.md](docs/SUMMARY.md), [docs/MANUAL_TESTS.md](docs/MANUAL_TESTS.md)

## Known Limitations
- **Auth & local machine access limit:** Instructor login and per-session student tokens protect against a student using the browser UI or calling student APIs from their station, **not** against someone who already has administrative/host access to the server machine or the local SQLite database file.
- **Incident face photos (personal data):** Monitor flags and browser-event snapshots store student face photos under gitignored `data/incidents/`. Set `incident_retention_days` (`30` default in `data/risk_config.json`) and run `python scripts/purge_incidents.py` periodically to purge aged photos.
- **Closed notebooks & hidden devices:** Closed notebooks and hidden or partly hidden devices may be mislabeled or missed by COCO object detection (vertical spiral notebooks can trigger `cell_phone`/`laptop` — grouped cleanly as `unauthorized_object`), and small wireless **earbuds are not detected**.
- **Photo-level spoofing (no liveness detection):** Both initial `InsightFace buffalo_s` face verification and the `5 min` periodic re-check compare 2D webcam frames without depth or active liveness anti-spoofing, so **holding a printed photo or a phone/screen photo up to the camera can fool this check**; true liveness detection is out of scope.
- **English only:** `faster-whisper` (`language="en"`), `all-MiniLM-L6-v2`, `language_tool_python` (`en-US`), and the DBMS question bank only support English responses.
- **Keyword-trap nuance under fallback:** When local RAM/CPU exceeds thresholds and Ollama `qwen2.5:3b` is bypassed, borderline cases rely conservatively on MiniLM similarity thresholds (`>= 0.75` for keyword candidates without negation).
- **Possible copied / AI-read answer indicator (`Experimental, not validated`):** Instructor reports and `/dashboard` surface heuristic semantic, verbatim-overlap, and STT speech-cadence signals (`low`/`medium`/`high`). This feature is **experimental, not validated** against recorded spoken/AI-read audio clips; **no accuracy figure is claimed**, and it never modifies marks, risk, or termination.

## Scaling to 500 Students
- **Measured single-node concurrency:** In 2-minute load tests (`scripts/load_test.py`), a single CPU host sustains **`N = 5` concurrent active sessions** (`p95` frame latency `1,447.15 ms < 2,000 ms`, `0` errors), while `N = 10` (`3,808.13 ms`) and `N = 20` (`6,506.24 ms`, `2` read errors) saturate CPU vision inference.
- **Scheduled batches:** At `N = 5` concurrent vivas per machine (3–5 minutes per student), one node handles ~60–100 students per hour in scheduled exam slots without dropping frames or overloading `psutil` thresholds.
- **Multi-node lab deployment (next step):** To examine **500 students** in a single lab period without queuing, deploy `10–20` identical offline lab PCs (`5` concurrent students per PC -> `50–100` concurrent seats, completing 500 students in `5–10` short waves) writing reports to a **shared database (e.g., PostgreSQL)** behind an instructor dashboard aggregator, paired with the CSV roster importer (`scripts/import_roster.py`).
