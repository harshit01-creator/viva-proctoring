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
- **Router under real RAM load (PS1):** Transitioned automatically from `full_llm` (`20.1%` RAM) -> `similarity_fallback` (`71.3%`) -> `queue` (`88.7%`) -> `full_llm` (`19.7%`).

---

### 6. What are the honest limitations right now?
1. **COCO `book` / `book_open` misses:** Generic COCO weights (`YOLOv8s`) are weak on open textbooks and handwritten pages (`book` missed on `v1`, `v2`, and `book_open` missed on `v3`, though `notebook_closed` and `notebook_open` passed on `v3` and all 4 phone scenarios passed).
2. **Earbuds / fully hidden devices:** Tiny in-ear audio devices or phones out of camera FOV cannot be reliably seen by a single webcam.
3. **Browser lock scope:** Our page locks, detects, flags, and beeps on tab switches, window blur, fullscreen exit, devtools shortcuts, and copy/paste — **no standard web page can block OS-level shortcuts (`Alt+Tab`, `Win` key), a second device, or a VM**.
4. **English-only & single-frame identity:** STT (`faster-whisper`) and grammar checks target English; enrollment matching checks a photo frame (does not include dedicated 3D liveness/anti-spoofing).
5. **Copied / AI-read answer indicator (`Experimental, not validated`):** Instructor-only signals (model-answer similarity, verbatim overlap, and speech cadence) are **experimental, not validated** against recorded spoken vs AI-read audio clips; **no accuracy figure is claimed**, and it never alters marks, risk, or termination.

---

### 7. What would you improve next?
1. **Custom fine-tuned object class (`notebook` / `open_book` / `earbud`):** Fine-tune `YOLOv8s` on a small targeted exam-desk dataset to replace COCO's weak `book` class.
2. **Continuous identity re-verification + basic liveness:** Periodically compare active speaker frames against the enrollment embedding and add blink/head-motion liveness prompts.
3. **Managed OS kiosk / proctor shell:** Pair the browser lock with a locked kiosk profile (`scripts\start_exam_kiosk.bat` + OS policy in real lab PCs) and multilingual `faster-whisper` question packs.

---

### 8. How are incident photos, access control, and student privacy handled?
- **Storage & Git/Docker hygiene:** Every monitor flag **and** browser-integrity violation stores a camera JPEG under `data/incidents/`. These are **student face photos and personal data**; `data/incidents/` is gitignored and excluded from the Docker image (`.dockerignore`), mounted only as a runtime volume.
- **Retention & Cleanup:** `data/risk_config.json` sets `"incident_retention_days": 30`, and `scripts/purge_incidents.py` removes incident photos older than the retention window and clears their DB references.
- **Access Control & Token Isolation:** Instructor views, reports, configuration APIs, CSV exports, `/dashboard/students`, and `/incidents/{filename}` photos require an instructor password (`VIVA_INSTRUCTOR_PASSWORD` env var; startup fails if unset unless `VIVA_DEV_MODE=1`) via an `HttpOnly`, `SameSite=Strict`, `8 h` signed cookie (`5` failed logins/min limit). Students authenticate only via one-time access codes (`404`/`409`/`410`, server ignores and logs `tamper_attempt` if ID/paper overrides are sent) and receive a per-session `X-Session-Token` that cannot read reports, photos, or other students.
- **Honest security limit:** These controls protect against a student using the browser page or calling student endpoints; they do **not** protect against someone who already has administrative/OS access to the host machine or direct access to the SQLite database file.
