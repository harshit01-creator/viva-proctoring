# Offline Viva Proctoring System

**Team Mercu — KPRIET** (HackWithAMYPO 2026, PS5 integrated with PS1) — Designed and built by **G V Harshit Narayan** (Team Leader); registered teammate: **Shri Karthick A**.

An offline, CPU-only viva proctoring and automated concept-based evaluation system built with Python `3.11.9`, FastAPI, SQLite, local vision/speech/LLM models, and an adaptive resource router.

## What It Does
- **Face Identity Verification & Periodic Re-check (`app/identity.py`, `app/monitor.py`):** Validates uploaded reference photos (`1` clear face required; rejects `0` or multiple faces) using InsightFace (`buffalo_s`, ONNXRuntime CPU), verifies the candidate's live webcam frame before starting (logging `identity_mismatch` frames without consuming the code, and locking the student after `3` consecutive mismatches until an instructor unlocks them), and runs periodic in-session face re-checks every `5` minutes (raising `different_person` after `3` consecutive mismatched checks, ignoring absent frames).
- **Live Malpractice Monitoring & 5 s Incident Clips (`app/monitor.py`):** Inspects frames on CPU using `YOLOv8s` (`imgsz=640` + `lower_half_upscale_2x=true`, per-class confidences `cell phone=0.30`, `laptop=0.35`, `book=0.25`, `consec=2`, grouped in reports/dashboard under `unauthorized_object` while retaining specific YOLO class details, plus a face-overlap guard requiring `conf >= 0.60` and `height >= 0.35x` face height when overlapping the face region to eliminate hand-on-cheek false alarms), `MediaPipe FaceLandmarker` (`num_faces=4`, `min_conf=0.30`, with `IoU > 0.50` / `IoMin > 0.65` duplicate-box deduplication), and `InsightFace SCRFD` secondary fallback (`det_size=(640, 640)`, `det_thresh=0.35` when MediaPipe finds `<= 1` face, catching distant/dim secondary faces for `multiple_faces` with `confirm=2` and 5-keypoint profile yaw for `gaze_away > 15°`), keeps a `5 s` compressed JPEG ring buffer (`~373.8 KB`/session), saves flagged frames + `5 s` animated WebP clips (`3 s` before + `2 s` after, `~83.6 KB`) to `data/incidents/`, and logs `Incident` rows.
- **Offline Speech-to-Text & Answer WAV Capture (`app/stt.py`):** Transcribes `.webm`, `.wav`, and `.mp3` audio answers locally using `faster-whisper` (`base` or switchable `small`, `int8`, CPU) with word timestamps/probabilities and saves `16 kHz` WAV answer recordings to `data/incidents/` (`~312.5 KB` per `10 s`) for instructor playback.
- **Two-Stage Concept & Communication Scoring (`app/scorer.py`, `app/refinement.py`):** Evaluates answers in two stages so `POST /session/{id}/answer` stays under `< 500 ms` during live interviews:
  1. **Immediate stage (`score_answer_initial`):** Runs keyword-candidate matching (with MiniLM clause similarity and 6-word negation check) plus `all-MiniLM-L6-v2` semantic similarity against concept text + `alt_phrases`. Returns provisional similarity marks and next question immediately, marking unresolved borderline/candidate concepts as `via="pending_llm"`.
  2. **Background refinement (`app/refinement.py`):** Sends `pending_llm` concepts in a single batched local Ollama `qwen2.5:3b` (`temperature=0`, JSON array schema, max 4 concepts/call) through `router.py`, updates the `Answer` row (`via="llm_refined"` and final marks) and stored report snapshot, or finalizes with similarity rules if the router forces `similarity_fallback` or Ollama is unreachable. Communication quality is scored synchronously via speaking pace (WPM), filler words, and offline grammar checking, alongside a separate **heuristic `confidence` (`0–10`, unvalidated)** computed from hedging phrases (`maybe`, `i think`, `i guess`), filler density, STT pauses/pace variance, and Whisper word probabilities.
- **Adaptive Question Flow & Multi-Set Management (`app/flow.py`, `app/default_questions.py`, `app/question_sets.py`, `app/routers/questions.py`):** Supports preset sets (**Set 1**/`set-1`, **Set 2**/`set-2`, **Set 3**/`set-3`, **Set 4**/`set-4`), **Custom name** slugs, and a built-in **"General viva (default)"** (`general-viva-default`, 8 generic viva questions with concepts/keywords/`alt_phrases`/follow-up — editable & duplicable, undeletable, preserved by `scripts/reset_data.py`) via `/dashboard/questions`, displaying question counts, total marks, and students assigned with view/edit/duplicate/version/delete actions. When starting a session without an explicit assignment, sets resolve in strict order: **(a)** student's assigned set -> **(b)** **Set 1** if it exists -> **(c)** **General viva (default)** (instructor tables/reports label automatic selection as `Set 1 (auto)` / `General viva (default, auto)`, while the student page displays read-only `Question paper: <name>`). Once any session starts with a set, it becomes read-only (`409` on overwrite) so edits create a new version (`Set 1 v2` / `set-1-v2`) while prior sessions retain their version. Asks up to 1 targeted follow-up question when a candidate scores `< 50%`.
- **Offline Student Roster & Question Paper PDF Importers (`app/pdf_importer.py`, `app/routers/questions.py`, `app/routers/students.py`):** Parses text-based student list PDFs (table layout or one-student-per-page with embedded photos validated via InsightFace) and CSVs, mapping `"Set 1"` / `"1"` / `"set-1"` aliases automatically and flagging unknown set names on the review screen before saving, plus bulk actions (**Assign Set 1 to all selected** and deterministic seeded **Distribute evenly across Set 1..N** with preview before commit). Question paper PDFs extract questions, marks, optional model answers, and propose batched `qwen2.5:3b` concept rubrics marked `"suggested, please verify"`, or `"needs manual entry"` when Ollama is offline. Mandatory instructor review happens before saving; PDFs are strictly offline text-only (no OCR), capped at `20 MB` / `200 pages`, validated by MIME + `%PDF-` magic bytes with timeout, and stored under gitignored instructor-only `data/uploads/`.
- **Adaptive Resource Router (`app/router.py`, PS1):** Uses `psutil` RAM/CPU %, active SQLite sessions, and queue depth to route heavy calls across `full_llm`, `similarity_fallback`, in-memory LRU `cache`, or bounded `asyncio` `queue`.
- **Browser-Integrity Monitoring (`app/static/session_demo.html`, `app/routers/session.py`):** While `sessionState === "active"` (with the `Browser lock` toggle enabled), locks fullscreen and `navigator.keyboard.lock()` on start, displays an opaque `"Return to fullscreen to continue"` blocker if exited, detects and flags `tab_switch`, `window_blur`, `fullscreen_exit`, `copy_paste_attempt` (`copy`/`cut`/`paste`/`select_all`/right-click), and `devtools_shortcut` (`F12`, `Ctrl+Shift+I/J/C`, `Ctrl+U`, `Ctrl+P`, `Ctrl+S`), alerts with a `0.25 s` `880 Hz` Web Audio beep + flash (`1/s` global cap, `5 s` cooldown per monitor flag), and cleanly unlocks everything via `End Session` (`scripts/start_exam_kiosk.bat` launches Edge in kiosk mode).
- **Consolidated Reports, Incident Photos, Live Dashboard & Role Isolation (`app/report.py`, `app/auth.py`, `app/assignments.py`, `app/routers/auth_routes.py`, `app/routers/student_portal.py`, `app/routers/dashboard.py`, `app/routers/students.py`):** Every monitor flag **and** browser-integrity violation (`tab_switch`, `window_blur`, `fullscreen_exit`, `copy_paste_attempt`, `devtools_shortcut`, `different_person`) captures a live camera snapshot into `data/incidents/` (displaying `"no photo available"` if unavailable), with clickable thumbnails, an incident-type filter, security events (`identity_mismatch`, `reuse_attempt`, `tamper_attempt`), and re-access grant history. The offline front page `/` presents both **Instructor login** (`VIVA_INSTRUCTOR_USERNAME` default `"instructor"` + `VIVA_INSTRUCTOR_PASSWORD`, `8 h` `role=instructor` cookie) and **Student login** (validates Student ID in the roster while accepting/discarding any password, `4 h` `role=student` cookie -> `/student` portal with paper, attempt, rules, local cam/mic test, and optional `"Release results"` default OFF -> `/exam` where `/session/start` reads the ID strictly from the student cookie and logs any tampered ID as `tamper_attempt`, locking after 3 face mismatches or 1 attempt unless `Grant re-access` is given). Sessions finalize immediately on completion, End click, or violation termination, updating `/dashboard`'s auto-refreshing (`3 s`) **Recently Finished** (newest-first, row-flash) and **In Progress** tables plus `/dashboard/student/{id}`. Strict role isolation blocks student cookies from all instructor routes/reports/photos and prevents instructor cookies from calling student endpoints (`/api/v1` and `/health` retain their existing contract behavior).
- **Privacy, Hard Student Deletion & Audit Log (`scripts/purge_incidents.py`, `app/assignments.py`, `/dashboard/tools`):** Incident photos, 5 s clips, and WAV recordings are **face photos and voice personal data**. `data/incidents/` is gitignored and excluded from the Docker image (`.dockerignore`); `data/risk_config.json` configures `incident_retention_days: 30` for periodic cleanup via `scripts/purge_incidents.py`. Instructors can hard-delete any non-active student (including **Assignment Locked / `terminated_violations`** students, blocked only while an `active` session is running with an instructor `"End session"` option) after offering CSV/HTML report download and typed Student ID confirmation; this permanently removes DB rows, reference photos, answer audio, and `data/incidents/` photos & clips (allowing the Student ID to be re-added later) and writes a **PII-free** `DeletionAuditLog` entry visible on `/dashboard/tools`.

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
- Front Page (Instructor & Student Logins): http://127.0.0.1:8000/
- Instructor Dashboard: http://127.0.0.1:8000/dashboard
- Upload / Manage Question Papers (PDF & Manual Sets): http://127.0.0.1:8000/dashboard/questions
- Upload Student List (PDF/CSV), Manage Students & Release Results: http://127.0.0.1:8000/dashboard/students
- Student Portal & Live Exam: http://127.0.0.1:8000/student -> http://127.0.0.1:8000/exam (`/dashboard/session-demo` redirects to `/exam`)
- OpenAPI / Swagger UI: http://127.0.0.1:8000/docs

*(Fresh installs start with **zero** students, sessions, or incidents — only the built-in **"General viva (default)"** 8-question fallback set is seeded cleanly into SQLite so sessions never fail if no paper was uploaded yet. Use `/dashboard/questions` and `/dashboard/students` to upload PDFs, generate clearly marked sample PDFs via `python scripts/make_sample_pdfs.py`, wipe all student/session/incident data and uploaded sets via `python scripts/reset_data.py`, or load rehearsal fixture data only under `VIVA_DEV_MODE=1` via `python scripts/load_demo_data.py`. Optional OpenCV local webcam demo script: `python scripts/webcam_demo.py --fps 2.5`)*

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
| `GET` | `/` | Offline front page with **Instructor login**, **Student login**, and active-session `Continue as` / `Logout` banner |
| `GET` | `/health` | Service health check (`{"status": "ok"}`; unchanged open contract behavior) |
| `GET`, `POST` | `/login`, `/login/student`, `/logout` | Role logins: instructor (`VIVA_INSTRUCTOR_USERNAME` default `"instructor"` + `VIVA_INSTRUCTOR_PASSWORD`, `8 h` `role=instructor` cookie, `5/min` per IP+user); student (validates ID in roster, ignores password, `4 h` `role=student` cookie, `10/min` per IP); clears cookies on logout |
| `GET` | `/student`, `/api/student/me` | **Student-only** portal: read-only paper (`(auto)` on fallback), attempt/status, plain-word rules, local cam/mic test, `"Start exam"`, optional `"Release results"` (default OFF), `"Your exam has been submitted."` |
| `GET` | `/exam`, `/dashboard/session-demo` | **Student-only** offline viva exam UI (`/dashboard/session-demo` redirects to `/exam`); reads Student ID strictly from signed cookie |
| `POST` | `/session/lookup`, `POST /session/start` | **Student-cookie required**: resolves Student ID strictly from signed cookie (ignores/logs tampered IDs as `tamper_attempt`), checks live face vs reference photo (`identity_mismatch` locks after `3` fails), consumes attempt, issues `X-Session-Token` |
| `POST` | `/session/{session_id}/frame` | Inspect webcam frame (`YOLOv8s` + MediaPipe + SCRFD) with student `X-Session-Token` |
| `POST` | `/session/{session_id}/event` | Log monitor or browser event with optional camera JPEG snapshot (student `X-Session-Token`) |
| `POST` | `/session/{session_id}/answer` | Enforce fixed/seeded paper order, accept audio/transcript, return instant score + trigger background LLM refinement |
| `GET` | `/session/{session_id}/status` | Student-safe refinement/marks status poll (`X-Session-Token`, no incidents/photos) |
| `GET` | `/session/{session_id}/report`, `/report.html` | **Instructor-only** consolidated JSON/HTML report with incident thumbnails & type filter |
| `GET` | `/incidents/{filename}`, `/api/uploads/{filename}` | **Instructor-only** saved incident media & uploaded PDFs (never served to students) |
| `GET` | `/sessions*`, `/sessions/live`, `/router/status`, `/dashboard*`, `/api/audit/deletions` | **Instructor-only** live `Recently finished` / `In progress` feed (`question_set_display`), `?question_set=` dashboard/CSV filter, student roster, `"Release results"` toggle (`/api/students/{id}/release-results`), single/bulk hard deletion (`/api/students/{id}`, `/api/students/bulk-delete`), PDF upload (`/api/students*`, `/api/questions*`), tools & deletion audit log |
| `GET` | `/risk/config` | Violation limits (`max_violations`, `warn_at`), `frame_interval_ms`, and strict mode state |
| `GET` | `/api/v1/health` | Official `/api/v1` health check (`{"status": "ok"}`; unchanged behavior) |
| `POST` | `/api/v1/session/start` | PS5 contract start (`contract_mode=true` unchanged without login cookie; accepts `set-1` / `"Set 1"` / `"1"` aliases, empty `question_set_id` falls back `(a)` assigned -> `(b)` `Set 1` -> `(c)` `General viva (default)`, returns `404` on unknown named set) |
| `POST` | `/api/v1/session/{id}/event` | PS5 contract event ingestion (`malpractice_flag`, `answer`, or `transcript` with ISO-8601 timestamp) |
| `GET` | `/api/v1/session/{id}/report` | PS5 contract report (`{subject_score, communication_score, flags: [{type, timestamp}], details}`) |
| `POST` | `/api/v1/route` | PS1 contract router mapping `full_llm`->`local_model`, `similarity_fallback`/`queue`->`offline_fallback`, `cache`, and simulated `cloud_api` |
| `GET` | `/api/v1/resource-status` | PS1 contract metrics (`ram_available_mb`, `cpu_load_pct`, simulated `bandwidth_kbps` & `api_quota_remaining`, `source`) |

## Configuration Files

| File | Purpose |
|---|---|
| `SQLite (question_sets, questions)` | Instructor-uploaded question sets and concept rubrics plus built-in **"General viva (default)"** 8-question fallback (`general-viva-default`); zero fake students/sessions (test fixtures isolated in `tests/fixtures/`) |
| [data/identity_config.json](data/identity_config.json) | InsightFace model (`buffalo_s`), `det_size`, cosine distance threshold (`0.60`), upload dir |
| [data/monitor_config.json](data/monitor_config.json) | `YOLOv8s` `imgsz=640` + conditional 2x lower-half pass, per-class conf (`phone=0.30`, `laptop=0.35`, `book=0.25`), `2-of-3` frame window, phone face-overlap guard (`0.60`, `hRatio=0.35`), `frame_interval_ms=300`, `multiple_faces` confirm (`2`), `no_face`/`gaze_away` `3.0s`, 3s neutral yaw baseline + 5-frame median + `20°` yaw (`5°` hysteresis) + pitch guard |
| [data/stt_config.json](data/stt_config.json) | `faster-whisper` model size (`base` or `small`, `int8`, CPU) |
| [data/scorer_config.json](data/scorer_config.json) | MiniLM thresholds (`0.45`/`0.60`/`0.40`/`0.50`), negation patterns (`6`-word window), `qwen2.5:3b` (`temp=0.0`), filler list |
| [data/router_config.json](data/router_config.json) | `70%`/`85%` RAM/CPU routing bands, LRU cache size (`128`), queue wait (`2.0s`), history limit (`20`) |
| [data/risk_config.json](data/risk_config.json) | Risk, violation, `contract_mode`, and face re-check thresholds (`medium >= 1`, `high >= 3`, browser `>= 1` medium / `>= 3` or `> 30s` high, `max_violations=5`, `warn_at=3`, `face_recheck_interval_minutes=5.0`, `face_recheck_consecutive_failures=3`, `incident_retention_days=30`, `contract_mode=true`) |
| [data/router_sim_config.json](data/router_sim_config.json) | Simulated PS1 bandwidth, API quota, cloud pricing table, and latency model (`scripts/simulate_conditions.py`) |
| [data/report_config.json](data/report_config.json) | Legacy risk fallback thresholds (`medium >= 1` incident, `high >= 3` incidents) |

## Running Tests

```powershell
.\venv\Scripts\Activate.ps1
python -m pytest -v -s
```

Exported OpenAPI specifications: [docs/openapi.json](docs/openapi.json), [docs/openapi.yaml](docs/openapi.yaml)  
Architecture diagram: [docs/architecture.png](docs/architecture.png), [docs/architecture.pdf](docs/architecture.pdf)  
Additional docs: [docs/MODEL_CARD.md](docs/MODEL_CARD.md), [docs/EVALUATION.md](docs/EVALUATION.md), [docs/SUMMARY.md](docs/SUMMARY.md), [docs/MANUAL_TESTS.md](docs/MANUAL_TESTS.md)

## Known Limitations
- **Auth & local machine access limit:** Instructor login and per-session student tokens protect against a student using the browser UI or calling student APIs from their station, **not** against someone who already has administrative/host access to the server machine or the local SQLite database file.
- **Incident face photos, 5 s clips & WAV answer audio (personal data):** Monitor flags, browser-event snapshots, 5 s animated `.webp` clips, and spoken `.wav` answer audio are all stored under gitignored `data/incidents/` and served only to an authenticated instructor (`/incidents/{filename}`). Set `incident_retention_days` (`30` default in `data/risk_config.json`) and run `python scripts/purge_incidents.py` periodically to purge aged media and DB references.
- **Evaluation & simulation limits:** No external evaluation harness was provided. PS1 bandwidth, quota, and `cloud_api` path (`POST /api/v1/route`, `GET /api/v1/resource-status`) are simulated via `data/router_sim_config.json` without real cloud calls. Identity and malpractice false-rejection / false-positive rates were measured only on our own small self-recorded sets (`tests/assets/identity/`: `2` same-person + `1` impostor photo; `17` proctoring clips + `8` normal clips across `calibration`, `calibration_v2`, and `calibration_v3`), and subject-scoring agreement with human grades was **not measured**. Both communication `confidence` (`0–10`) and `copied_indicator` are **unvalidated heuristics**.
- **Closed notebooks & hidden devices:** Closed notebooks and hidden or partly hidden devices may be mislabeled or missed by COCO object detection (vertical spiral notebooks can trigger `cell_phone`/`laptop` — grouped cleanly as `unauthorized_object`), and small wireless **earbuds are not detected**.
- **Student login & photo-level spoofing (honest limit):** Student passwords entered on the front page are **not verified** (any or empty password is accepted and never stored/logged), so the gates for a student are **(1)** an ID that exists in the instructor's student list (`404 Student ID not found. Ask your instructor.` otherwise, rate-limited `10/min` per IP), **(2)** the face match against the instructor-registered reference photo, and **(3)** the one-attempt rule. **Anyone who knows a valid Student ID can reach that student's `/student` portal**, but cannot start `/exam` without a matching live face. Because `InsightFace buffalo_s` face verification and the `5 min` periodic re-check compare 2D webcam frames without depth or active liveness anti-spoofing, **holding a printed photo or screen photo up to the camera can fool the face match**; true liveness detection is out of scope.
- **Text-based PDFs only (no OCR):** Offline PDF imports reject scanned/image-only PDFs with zero extractable text, enforce a `20 MB` / `200`-page cap and `30 s` parser timeout, and never auto-save until instructor review confirmation.
- **English only:** `faster-whisper` (`language="en"`), `all-MiniLM-L6-v2`, `language_tool_python` (`en-US`), and the DBMS question bank only support English responses.
- **Keyword-trap nuance under fallback:** When local RAM/CPU exceeds thresholds and Ollama `qwen2.5:3b` is bypassed, borderline cases rely conservatively on MiniLM similarity thresholds (`>= 0.75` for keyword candidates without negation).
- **Possible copied / AI-read answer indicator (`Experimental, not validated`):** Instructor reports and `/dashboard` surface heuristic semantic, verbatim-overlap, and STT speech-cadence signals (`low`/`medium`/`high`). This feature is **experimental, not validated** against recorded spoken/AI-read audio clips; **no accuracy figure is claimed**, and it never modifies marks, risk, or termination.

## Scaling to 500 Students
- **Measured single-node concurrency:** In 2-minute load tests (`scripts/load_test.py`), a single CPU host sustains **`N = 5` concurrent active sessions** (`p95` frame latency `1,447.15 ms < 2,000 ms`, `0` errors), while `N = 10` (`3,808.13 ms`) and `N = 20` (`6,506.24 ms`, `2` read errors) saturate CPU vision inference.
- **Scheduled batches:** At `N = 5` concurrent vivas per machine (3–5 minutes per student), one node handles ~60–100 students per hour in scheduled exam slots without dropping frames or overloading `psutil` thresholds.
- **Multi-node lab deployment (next step):** To examine **500 students** in a single lab period without queuing, deploy `10–20` identical offline lab PCs (`5` concurrent students per PC -> `50–100` concurrent seats, completing 500 students in `5–10` short waves) writing reports to a **shared database (e.g., PostgreSQL)** behind an instructor dashboard aggregator, paired with the CSV roster importer (`scripts/import_roster.py`).
