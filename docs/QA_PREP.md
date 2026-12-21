# Jury Q&A Preparation

Short, direct, honest answers grounded strictly in measured system numbers from `docs/EVALUATION.md` and `docs/MODEL_CARD.md`.

---

### 1. Why build this completely offline instead of calling GPT-4o / Gemini / Whisper cloud APIs?
- **Privacy & Compliance:** Exam video, student biometrics, and viva audio never leave the campus machine or lab network.
- **Zero Per-Student Cost & Connectivity Independence:** Works in university exam halls or rural labs with no internet, zero API rate limits, and predictable local compute.
- **Resilience:** When even the local LLM server (`qwen2.5:3b`) is stopped or under load, our adaptive router degrades cleanly to local MiniLM embeddings (`69.93 ms` per answer) without crashing.

---

### 2. Why did you pick these 6 specific models?
Each model is lightweight, CPU-viable, and chosen for a distinct failure mode:
1. **InsightFace (`buffalo_s`):** Chosen after `dlib`/`face_recognition` compilation issues on Windows; provides clean CPU face verification (`0.3629` same-person vs `0.9306–0.9981` impostor distance — a `0.5677` separation gap).
2. **YOLOv8s (`imgsz=640`, COCO):** Upgraded from `YOLOv8n` (`480`) after calibration showed `YOLOv8n` missed desk/lap/ear phones (`1/5` on `v1`); combined with a `2x` lower-half crop and face-overlap filter, detection rose to **`14/17` (`0` false alarms)** across `v1+v2+v3`.
3. **MediaPipe FaceLandmarker + SCRFD fallback:** Gives fast facial landmark yaw (`15°` gaze threshold) plus `IoU`/`IoMin` duplicate-box suppression and `SCRFD (640, 0.35)` secondary pass to catch distant background faces (`second_person`).
4. **faster-whisper (`base`, `int8`, CTranslate2):** Transcribes a `5.6 s` audio answer in **`720.23 ms`** standalone (`1,018.59 ms` in test suite) on CPU without PyTorch GPU overhead.
5. **all-MiniLM-L6-v2 (`SentenceTransformer`):** Fast (`69.93 ms`) local semantic comparison against concept descriptions and plain-spoken `alt_phrases`.
6. **Ollama `qwen2.5:3b` (`Q4_K_M`):** Only invoked for borderline (`0.40–0.60`) or negation-flagged clauses in batched JSON calls (up to 4 concepts per call), preventing keyword-stuffing traps while staying under the `8 GB` RAM ceiling.

---

### 3. How much RAM and compute does it actually use? Does it really fit on an 8 GB CPU-only machine?
Yes — measured with **CPU-only Ollama** (`CUDA_VISIBLE_DEVICES=-1`, `OLLAMA_NUM_GPU=0`, `qwen2.5:3b` 100% on CPU):
- **FastAPI + 5 vision/speech/embedding models RSS:** `1,750.1 MB` (`1.71 GB`)
- **Ollama `qwen2.5:3b` CPU-only RSS:** `2,096.5 MB` (`2.05 GB`)
- **Combined active peak:** **`3,846.6 MB` (`3.76 GB`)** — safely below the **`8.00 GB`** limit (`4.24 GB` headroom).
- Inside the Docker container (`srce-api:latest`, `4.84 GB` image disk / `1.33 GB` content), steady container RAM during a live session was **`~1.0–1.12 GiB`**, with startup warm-up taking **`27.12 s`** (`v1.5-final`).

---

### 4. How accurate is the concept scoring, and how did you prevent students from gaming it with buzzwords?
- On `DBMS-01` and `DBMS-02`:
  - **Exact answers:** `5.0/5.0` (`100%`)
  - **Paraphrased answers:** `60%–100%` (`3.0–5.0/5.0` across all 8 paraphrase cases)
  - **Wrong / empty answers:** `0.0/5.0` (`0%`)
- **Keyword-trap defense:** We tested adversarial `wrong_kw` answers containing valid keywords in reversed/contradicted statements. Pure keyword matching previously awarded `2.0–5.0/5.0`. By requiring clause-level MiniLM verification + proximity negation detection routed to batched `qwen2.5:3b` (`llm_contradiction`), `wrong_kw` scores dropped to **`0.0–1.0/5.0`**.
- **Responsiveness:** `POST /session/{id}/answer` returns instant similarity marks in **`143.16–333.08 ms`** (`164.85–333.08 ms` in container `v1.5-final`), then finalizes borderline concepts asynchronously in **`1.69–6.19 s`** (`1,808.78 ms` on `v1.5-final` container run; batching reduced 3-concept CPU judging by **`27.0%`**, from `11.78 s` to `8.59 s`).

---

### 5. What are the proctoring accuracy numbers and per-frame latency?
Across 17 recorded proctoring clips and 8 normal clips (`v1` tuning, `v2` held-out validation, `v3` objects):
- **Combined object + monitor (`v1.7-final`, parallel YOLO worker + 2-of-3 frames + 3s gaze baseline):** Average frame latency dropped to **`140.2–192.3 ms`** with **`0` false alarms** across all **8 normal clips** (`max |med5| yaw = 13.16°`, threshold `20°` with `5°` hysteresis), and `look_sideways` detected in both `v1` and `v2`.
- **Held-out validation (`v2`, pre-worker-thread `d+f60`):** **`4/5`** detected (`phone`, `second_person`, `leave_frame`, `look_sideways`), **`0` false alarms**, **`211.31 ms` avg latency** (`387.04 ms` max).
- **Load capacity (`scripts/load_test.py`):** Sustains **`N = 5` concurrent sessions** (`p95 = 1,447.15 ms < 2,000 ms`, `0` errors) on a single CPU host before single-node vision saturates at `N = 10` (`3,808.13 ms`).
- **OpenAPI & Architecture:** Exported as `docs/openapi.json` + `docs/openapi.yaml` and rendered offline as `docs/architecture.png` / `docs/architecture.pdf`.
- **Official `/api/v1` contract benchmark (`scripts/router_benchmark.py`, 120 prompts):** Across `normal`, `ram_pressure`, `bandwidth_drop`, `quota_exhausted`, and `offline`, the PS1 router cut simulated cloud spend by `66.8%` in `normal` (`$0.0154` vs `$0.0464` always-cloud) with `100.0%` agreement against the documented rule oracle, while eliminating `120/120` always-cloud failures under `bandwidth_drop`/`quota_exhausted`/`offline`. Note plainly: PS1 bandwidth, API quota, and `cloud_api` are **simulated** (`data/router_sim_config.json`).

---

### 6. What are the honest limitations right now?
1. **COCO `book` / `book_open` misses:** Generic COCO weights (`YOLOv8s`) are weak on open textbooks and handwritten pages (`book` missed on `v1`, `v2`, and `book_open` missed on `v3`, though `notebook_closed` and `notebook_open` passed on `v3` and all 4 phone scenarios passed).
2. **Earbuds / fully hidden devices:** Tiny in-ear audio devices or phones out of camera FOV cannot be reliably seen by a single webcam.
3. **Browser lock scope:** Our page locks, detects, flags, and beeps on tab switches, window blur, fullscreen exit, devtools shortcuts, and copy/paste — **no standard web page can block OS-level shortcuts (`Alt+Tab`, `Win` key), a second device, or a VM**.
4. **Student login & 2D photo spoofing (honest limit):** The front-page **Student login** shows a password box UI, but the student password is **not verified** (any or empty value is accepted and never stored/logged). Therefore the real gates for a student are **(1)** an ID that exists in the instructor's student list (`10/min` IP rate limit), **(2)** the live 2D `InsightFace buffalo_s` face match against the registered reference photo (plus `5 min` periodic re-check), and **(3)** the one-attempt rule. **Anyone who knows a valid Student ID can reach that student's `/student` portal**, though they cannot start `/exam` without a matching face — and holding a printed photo or screen photo up to the camera can fool a 2D face check without liveness detection.
5. **Text-based PDFs, Built-in Fallback & Question Set Versioning:** Offline student roster and question paper PDF parsers (`pdfplumber`/`pypdf`) require extractable text (no OCR), enforce `20 MB` / `200`-page limits, require instructor confirmation before saving, store uploaded PDFs under gitignored instructor-only `data/uploads/`, and freeze any question set version once a session starts with it (creating `Set N v2` on edits so audit trails stay exact). If the instructor starts without uploading a question paper or leaves a student on `Auto`, sessions fall back deterministically (`assigned set -> Set 1 -> built-in 8-question General viva (default)`, never fake student/session fixtures).
6. **Heuristics (`Experimental, not validated`):** Both instructor-only `copied_indicator` and communication `confidence` (`0–10`, hedging phrases/fillers/STT pauses/pace variance/Whisper probabilities) are **unvalidated heuristics** (`confidence` does not change `score_out_of_10`; `copied_indicator` never alters marks, risk, or termination).
7. **Evaluation & grading limits:** No external evaluation harness was provided; PS1 bandwidth/quota/cloud are **simulated**; identity and malpractice false-rejection/false-positive rates were measured only on our own small self-recorded sets (`2` same-person + `1` impostor photo; `17` proctoring + `8` normal clips across `v1+v2+v3`); and subject-scoring agreement with human faculty grades was **not measured**.

---

### 7. What would you improve next?
1. **Custom fine-tuned object class (`notebook` / `open_book` / `earbud`):** Fine-tune `YOLOv8s` on a small targeted exam-desk dataset to replace COCO's weak `book` class.
2. **Periodic in-session identity re-verification + liveness:** Periodic `different_person` face re-checking every `5 min` (`3` misses) is now live; adding active blink/head-motion 3D liveness anti-spoofing is the next step.
3. **Managed OS kiosk / proctor shell:** Pair the browser lock with a locked kiosk profile (`scripts\start_exam_kiosk.bat` + OS policy in real lab PCs) and multilingual `faster-whisper` question packs.

---

### 8. How are incident photos, access control, and student privacy handled?
- **Storage & Git/Docker hygiene:** Every monitor flag, browser-integrity violation (including `identity_mismatch` and `different_person`), 5 s animated `.webp` clip (`3 s` before + `2 s` after, `~83.6 KB`), and spoken answer `.wav` (`~312.5 KB` / `10 s`) stores media under `data/incidents/`, alongside each student's required 1-face reference photo under `data/uploads/`. These are **student face photos and voice personal data**; `data/incidents/` and `data/uploads/` are gitignored and excluded from the Docker image (`.dockerignore`), mounted only as runtime volumes.
- **Retention, Cleanup & Hard Student Deletion:** `data/risk_config.json` sets `"incident_retention_days": 30`, and `scripts/purge_incidents.py` removes incident photos older than the retention window and clears their DB references. Instructors can also hard-delete any non-active student (including locked / `terminated_violations` records, while keeping active sessions protected until ended) via typed ID confirmation: this permanently removes SQLite rows, reference photos, answer audio, and `data/incidents/` photos & clips (so personal media cannot linger) and writes a **PII-free** audit log entry (`DeletionAuditLog`, shown on `/dashboard/tools`) recording only timestamp, instructor, student ID, counts deleted, and termination reason.
- **Access Control & Role Isolation:** The offline front page `/` offers separate **Instructor login** (`VIVA_INSTRUCTOR_USERNAME` default `"instructor"` + `VIVA_INSTRUCTOR_PASSWORD` via constant-time `hmac.compare_digest`, issuing an `HttpOnly`, `SameSite=Strict`, `8 h` signed `role=instructor` cookie, `5/min` per IP+username limit; startup fails if password unset unless `VIVA_DEV_MODE=1`) and **Student login** (`username=<Student ID>`, checks ID exists in roster while discarding any password, issuing an `HttpOnly`, `SameSite=Strict`, `4 h` signed `role=student` cookie to `/student`, `10/min` per IP limit). Instructor views, reports, `/dashboard*`, `/sessions*`, `/api/students*`, `/api/questions*`, `/router/status`, `/monitor/config`, `/stt/config`, and `/incidents/{filename}` require `role=instructor` (student cookies get `403` or redirect to `/`). Student pages (`/student`, `/exam`) and `/session/start` require `role=student` (instructor cookies get `403`; student ID is read strictly from the signed cookie and tampered IDs/sets are logged as `tamper_attempt`). Exam scores remain hidden on `/student` unless the instructor turns ON `"Release results"` (OFF by default). `/api/v1/*` and `/health` retain their existing contract behavior.
- **Honest security & spoofing limits:** Authentication protects against a student using the browser page or calling instructor/other-student endpoints, **not** against someone with administrative/OS access to the host machine or direct access to the SQLite database file; since student passwords are not checked, anyone knowing a Student ID can open `/student`, and 2D face verification cannot stop a printed/screen photo held to the webcam without liveness checks.
