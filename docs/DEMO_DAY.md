# Live Demo Day Guide (Offline Venue)

This guide covers everything needed to run the **Offline Viva Proctoring System** live for the jury with **zero internet access**.

---

## 1. Pre-Flight Checklist (10 Minutes Before Demo)

### Hardware & OS Setup
- [ ] **Laptop charger plugged in** (do not run CPU-only YOLO + MiniLM + Whisper + Ollama on battery power-saver mode).
- [ ] **Close heavy background apps** (IDE builds, extra browser tabs, cloud sync tools) so host RAM stays below the `70%` router threshold (`full_llm` path active).
- [ ] **Speaker volume raised to 75–100% (CRITICAL):** Confirm laptop speakers are NOT muted and volume is high so the start-click **"Sound check"** (`1000 Hz` square-wave double pulse, gain `1.0`) and violation alerts are clearly audible to the jury.
- [ ] **Instructor password (`VIVA_INSTRUCTOR_PASSWORD`):** Set `VIVA_INSTRUCTOR_PASSWORD` in your environment (or uncomment locally in `docker-compose.yml` — never commit real passwords). The server refuses to start without it unless `VIVA_DEV_MODE=1`.
- [ ] **Rehearsal note:** Student options/toggles are hidden in production. If rehearsing without fullscreen lock/beeps, uncomment `# - VIVA_DEV_MODE=1` in `docker-compose.yml` and run `docker compose up -d --wait` (re-comment it before the jury arrives!). Use `/dashboard/tools` (after logging in) on a separate tab only if you need the instructor debug preview.
- [ ] **Fresh start (built-in default fallback):** Fresh volumes start with **0 students, 0 sessions, and 0 incidents**, plus the built-in **"General viva (default)"** 8-question fallback set (`general-viva-default`) so unattended starts still run real generic viva questions without fake roster data. Before a real demo, run `python scripts/reset_data.py` to wipe old student/session/incident records, photos/clips, and uploaded sets cleanly while preserving `General viva (default)`. (Only under `VIVA_DEV_MODE=1` can `python scripts/load_demo_data.py` load fixture data for rehearsal; sample watermarked PDFs can be generated into `docs/samples/` via `python scripts/make_sample_pdfs.py`.)
- [ ] **Upload Question Paper PDF (`/dashboard/questions`) & Student List PDF (`/dashboard/students`):**
  1. Sign in at `http://localhost:8000/login` -> open **`/dashboard/questions`** -> verify **"General viva (default)"** (editable/duplicable, protected from deletion), or choose **Set 1** / **Set 2..4** / **Custom name** -> click **Upload question paper (PDF)** (or `+ Manual Entry`), verify `qwen2.5:3b` concept rubrics (`suggested, please verify`), and click **Save Question Set**. Duplicate into `Set 2` if desired; once a session starts with `Set 1`, editing creates `Set 1 v2` cleanly.
  2. Open **`/dashboard/students`** -> click **Upload student list (PDF)** (or CSV + template, or add manually — leaving Question Set on **Auto** selects `Set 1` if present else `General viva (default)`, labeled `Set 1 (auto)` or `General viva (default, auto)` for instructors). Columns `"Set 1"`, `"1"`, and `"set-1"` resolve automatically; unknown set names are flagged on the review table before saving. You can also select multiple students to **Assign Set 1 to all selected**, **Distribute evenly across Set 1..N**, or **Delete selected** / **Delete student** (even if `Assignment Locked` / `terminated_violations`, once not `active`, with CSV/HTML download-first prompt, typed Student ID confirmation, permanent photo/clip removal, and PII-free audit entry on `/dashboard/tools`).
  3. Supported student PDF layouts:
     - **Table layout:** Columns `ID` / `Roll No` / `Reg No`, `Name`, `Question Set` / `Set`, plus embedded face photos aligned in each row.
     - **One student per page:** Lines `Student ID: ...`, `Name: ...`, `Question Set: ...` plus 1 embedded photo on that page.
     - *(Text-based PDFs only, max `20 MB` / `200` pages — scanned image-only PDFs are rejected.)*
- [ ] **Live demo violation limit:** For the live demo, set `"max_violations": 3` in `data/risk_config.json` (and restart with `docker compose up -d --wait`) so forced termination triggers quickly in 3 violations, and set it back to `5` afterwards.
- [ ] **Wi-Fi / internet off (optional offline proof):** You may enable Airplane Mode or turn off Wi-Fi; `/docs`, `/dashboard`, `/dashboard/session-demo`, and all 6 AI models run 100% locally with zero CDN or runtime download calls.
- [ ] **Edge browser permissions checked:** On `http://localhost:8000`, confirm **Camera** and **Microphone** permissions are set to **Allow**.

### Software Artifacts Ready
- [ ] **Docker Desktop running:** Engine status shows **Running**.
- [ ] **Docker image pre-built:** `srce-api:latest` is present (`docker images srce-api:latest`).
- [ ] **Local Ollama model present:** `ollama list` shows `qwen2.5:3b` (`~1.9 GB` / `Q4_K_M`).
- [ ] **Fresh demo workspace (optional):** Ensure old test incidents aren't cluttering the screen if desired.

### Physical Demo Props
- [ ] **Smartphone** (for live phone-detection flag demo).
- [ ] **Second person / teammate** ready just off-camera to step into frame for the `multiple_faces` test.
- [ ] **Notebook** (for closed/open notebook detection — note known limitation on open textbooks).

### One-Click Launch
1. Double-click **`scripts\start_demo.bat`**.
2. Wait for steps `[1/6]` through `[6/6]` (checks Docker Desktop, starts `ollama serve` if needed, runs `docker compose up -d --wait`, polls `/health`, warms up router + `qwen2.5:3b`, and opens Microsoft Edge at the offline front page `http://localhost:8000/`).
3. Confirm the terminal prints green:
   `READY - Offline Viva Proctoring System is running at http://localhost:8000/`
4. From `http://localhost:8000/`, sign in on **Instructor login** (`VIVA_INSTRUCTOR_USERNAME` default `"instructor"` + `VIVA_INSTRUCTOR_PASSWORD` -> `/dashboard`) to set up papers/students, or use **Student login** (`<Student ID>` + any/empty password -> `/student` -> **Start exam** at `/exam`). Keep an instructor tab or log back in via `/` after ending the student exam.

---

## 2. Five-Minute Live Demo Script (With Exact Clicks)

| Time | Segment | Exact Actions / Clicks | Expected Output to Point Out to Jury |
|---|---|---|---|
| **0:00 – 0:30** | **Offline Proof & Front Page** | Show Wi-Fi off / `start_demo.bat` green `READY` window; point out the offline front page at `http://localhost:8000/` with **Instructor login**, **Student login**, and `"Offline viva proctoring. Nothing leaves this computer."` | Emphasize **zero cloud APIs, zero external CDNs** (`/`, `/student`, `/exam`, `/docs`, and dashboards use local assets only) and CPU-only footprint under 4 GB total RAM. |
| **0:30 – 1:30** | **PDF Upload, Student Login, Portal & Face Check** | Log in via **Instructor login** (`instructor` + password -> `/dashboard`), show `/dashboard/questions` & `/dashboard/students` PDF uploads, then click **Logout** (or use a second browser session). On `/` **Student login**, enter a registered Student ID + any password -> arrive at `/student`, click **Test camera and microphone** to show live preview & mic level meter, then click **Start exam** (`/exam`) and **Start Session & Verify Face**. | Fresh DB has zero fake students (`General viva (default)` built-in fallback). Server checks ID exists in roster (`Student ID not found. Ask your instructor.`), verifies face on `/exam` using Student ID strictly from signed cookie (logs `tamper_attempt` on forged ID/set, `identity_mismatch` locks after `3` fails), plays **"Sound check"**, enters fullscreen, shows top `3 s` face-centering outline, and settles cleanly. *(Honest note: student password is not checked — ID existence, 2D face match without liveness, and one-attempt limit are the gates.)* |
| **1:30 – 2:30** | **Voice Viva & Two-Stage Async Scoring** | Click **Start Recording Audio Answer**, speak a partial or paraphrased answer (e.g., *"Normalization removes duplicate data and puts it into linked tables"*), click **Stop & Submit Audio Answer** (or use **Submit Text Answer**). Wait 2–4 seconds. | Point out `faster-whisper` (`base`, `int8`) transcript + **instant** similarity marks (`< 450 ms`), `"refining..."` badge for borderline concepts, and automatic update once `qwen2.5:3b` finalizes (`via: llm_refined`) alongside **Communication Score** (`0–10`). |
| **2:30 – 3:30** | **Fast Phone & Multi-Face Flags + Beeps** | 1) Hold up the **smartphone** (`~1 s`).<br>2) Look sharply **sideways** for `> 3 s`.<br>3) Have the **second person** lean into frame (`~1 s`). | `300 ms` parallel capture (`2-of-3` frames) flags the phone rapidly (`~140–192 ms` frame time). Each newly raised episode counts once toward `5` (`warn_at = 3`) and triggers a loud **`1000 Hz` two-pulse alert beep** + red flash. (Optionally open `/dashboard/tools` separately to show instructor YOLO/yaw debug boxes.) |
| **3:30 – 4:15** | **Exam Lock, 5-Violation Limit & Safe Unlock** | 1) Right-click or press `Ctrl+C` (`copy_paste_attempt`).<br>2) Press `Esc` (`fullscreen_exit`) -> show full-screen `"Return to fullscreen to continue"` blocker -> click **Re-enter Fullscreen** (notice red warning banner at `3/5` and final warning at `4/5`).<br>3) Click **End Session** (before `5/5`, or hit `5/5` to demo automatic termination `"Your exam was ended because of repeated violations"`). | Counter updates live (`N / 5`), warnings escalate at `3/5` and `4/5`, and ending/termination cleanly unlocks keyboard, exits fullscreen, and stops all beeps/listeners. |
| **4:15 – 5:00** | **Live Tables, 5s Clips, Audio WAV & Multi-Attempt History** | Switch to the logged-in instructor tab (`/dashboard`), point out the session appearing at the top of **Recently Finished** (`3 s` refresh + brief row flash alongside live **In Progress** + any red **Face-Locked** alerts), click the row to play the candidate's answer **WAV audio** + **Play 5s Clip** (`3 s` before + `2 s` after WebP) alongside still thumbnails + `Confidence (Heuristic, not validated)`, and open `/dashboard/student/{id}` for multi-attempt history. *(Optional PS1 demo: run `scripts\simulate_conditions.py --scenario offline` and query `GET /api/v1/resource-status` + `POST /api/v1/route`.)* | Confirms immediate post-exam finalization, `3 s` auto-refresh without reload, 5 s clip + WAV auditability (`data/incidents/`), PS1 simulated scenario degradation, and strict instructor/student isolation (`Logout` locks reports & media). |

After the demo concludes, double-click **`scripts\stop_demo.bat`** to cleanly stop the container while preserving the SQLite volume.

---

## 3. Live Recovery Table (What If Something Goes Wrong?)

| Failure Scenario | Symptoms | Immediate Recovery Action |
|---|---|---|
| **Camera fails / shows black feed** | Edge blocks camera or webcam busy in another app (Teams/Zoom/Camera app). | 1. Close any other app using the webcam.<br>2. Click the camera icon in Edge's address bar -> set **Allow** -> refresh (`Ctrl+R`).<br>3. If hardware webcam fails completely, run `docker compose logs api` / use pre-saved test frames or type answers in **Submit Text Answer** while explaining the webcam check. |
| **Ollama is down / unreachable** | Borderline concepts stay on similarity fallback (`ollama_unreachable` / `similarity_only`), no crash. | 1. **System keeps working automatically** (fails safe to MiniLM cosine thresholds without crashing).<br>2. To restore LLM judging: open a terminal and run `ollama serve`, verify `http://127.0.0.1:11434/api/tags` returns 200. No container restart needed! |
| **A model is slow (> 30s or RAM spike)** | CPU spikes near `70–85%`, `/answer` stays `"refining..."` longer than `6 s`. | 1. Point directly to the **PS1 Adaptive Router** panel — this proves the system *intentionally* degrades to `similarity_fallback` above `70%` RAM/CPU and `queue` above `85%` rather than freezing!<br>2. Close background apps or refresh `/dashboard` if host RAM was saturated. |
| **Browser page freezes / stuck in fullscreen overlay** | UI unresponsive or fullscreen blocker stuck during rehearsal. | 1. Press `Alt+Tab` (OS shortcut) to switch out, or click **Re-enter Fullscreen** then **End Session**.<br>2. For rehearsal without strict lock/beeps, uncomment `# - VIVA_DEV_MODE=1` in `docker-compose.yml` and restart with `docker compose up -d --wait`.<br>3. Hard-refresh (`Ctrl+Shift+R`) `http://localhost:8000/dashboard/session-demo` — container state and past reports remain safely stored in SQLite. |
