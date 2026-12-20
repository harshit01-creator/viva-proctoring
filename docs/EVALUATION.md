# Evaluation Report — Offline Viva Proctoring System

All metrics below are taken directly from actual test and benchmark executions on Windows 11 (`Python 3.11.9`, CPU-only, `16.79 GB` host RAM, local Ollama `qwen2.5:3b`).

## 1. Automated Test Suite Summary
- **Command:** `python -m pytest -v`
- **Result:** **68 passed, 0 failed** across 12 test files (`test_api.py`, `test_async_flow.py`, `test_browser_integrity.py`, `test_dashboard.py`, `test_flow.py`, `test_identity.py`, `test_monitor.py`, `test_report.py`, `test_router.py`, `test_scorer.py`, `test_security.py`, `test_stt.py`).
- **Dependency consistency (`python -m pip check`):** `No broken requirements found.`

## 2. Concept-Based Scorer Results (`DBMS-01` & `DBMS-02`, 16 Cases)
Measured on `all-MiniLM-L6-v2` + keyword-candidate verification + Adaptive Resource Router (`router.py`) + offline `LanguageTool 6.8` (Java 17):

| Question | Answer Type | Marks | Covered Concepts | Comm/10 | Concept Paths (`via`) |
|---|---|---:|---|---:|---|
| DBMS-01 | `exact` | 5.0/5.0 | 4/4 (`c1,c2,c3,c4`) | 7.82 | `c1:keyword+semantic(0.67)`, `c2:keyword+semantic(1.00)`, `c3:keyword+semantic(0.71)`, `c4:keyword+semantic(0.77)` |
| DBMS-01 | `paraphrased_1` | 5.0/5.0 | 4/4 (`c1,c2,c3,c4`) | 9.05 | `c1:fallback_router_queue(0.54)`, `c2:minilm(0.79)`, `c3:fallback_router_queue(0.56)`, `c4:minilm(0.74)` |
| DBMS-01 | `paraphrased_2` | 5.0/5.0 | 4/4 (`c1,c2,c3,c4`) | 9.81 | `c1:minilm(0.96)`, `c2:minilm(0.95)`, `c3:minilm(0.90)`, `c4:minilm(0.77)` |
| DBMS-01 | `paraphrased_3` | 4.0/5.0 | 3/4 (`c1,c2,c3`) | 9.72 | `c1:minilm(0.71)`, `c2:fallback_router_queue(0.56)`, `c3:minilm(0.91)`, `c4:missed(0.27)` |
| DBMS-01 | `paraphrased_4` | 5.0/5.0 | 4/4 (`c1,c2,c3,c4`) | 9.38 | `c1:minilm(0.66)`, `c2:minilm(0.70)`, `c3:minilm(0.85)`, `c4:minilm(0.85)` |
| DBMS-01 | `partial` | 2.0/5.0 | 1/4 (`c1`) | 8.30 | `c1:keyword+semantic(0.56)`, `c2:missed(0.32)`, `c3:missed(0.35)`, `c4:missed(0.20)` |
| DBMS-01 | `wrong` | 0.0/5.0 | 0/4 (`-`) | 9.12 | `c1:missed(0.00)`, `c2:missed(0.10)`, `c3:missed(0.03)`, `c4:missed(0.14)` |
| DBMS-01 | `empty` | 0.0/5.0 | 0/4 (`-`) | 0.00 | `c1:empty(0.00)`, `c2:empty(0.00)`, `c3:empty(0.00)`, `c4:empty(0.00)` |
| DBMS-02 | `exact` | 5.0/5.0 | 4/4 (`c1,c2,c3,c4`) | 8.75 | `c1:keyword+semantic(0.61)`, `c2:keyword+semantic(0.82)`, `c3:keyword+semantic(0.96)`, `c4:keyword+semantic(0.90)` |
| DBMS-02 | `paraphrased_1` | 5.0/5.0 | 4/4 (`c1,c2,c3,c4`) | 9.79 | `c1:minilm(1.00)`, `c2:minilm(0.93)`, `c3:minilm(1.00)`, `c4:minilm(1.00)` |
| DBMS-02 | `paraphrased_2` | 5.0/5.0 | 4/4 (`c1,c2,c3,c4`) | 9.59 | `c1:minilm(1.00)`, `c2:minilm(0.72)`, `c3:minilm(1.00)`, `c4:minilm(1.00)` |
| DBMS-02 | `paraphrased_3` | 5.0/5.0 | 4/4 (`c1,c2,c3,c4`) | 9.62 | `c1:minilm(0.86)`, `c2:minilm(1.00)`, `c3:minilm(1.00)`, `c4:minilm(0.99)` |
| DBMS-02 | `paraphrased_4` | 3.0/5.0 | 2/4 (`c1,c2`) | 9.38 | `c1:fallback_router_queue(0.57)`, `c2:minilm(0.68)`, `c3:fallback_router_queue(0.41)`, `c4:fallback_router_queue(0.47)` |
| DBMS-02 | `partial` | 2.0/5.0 | 1/4 (`c1`) | 8.75 | `c1:keyword+semantic(0.75)`, `c2:missed(0.23)`, `c3:fallback_router_queue(0.43)`, `c4:missed(0.36)` |
| DBMS-02 | `wrong` | 0.0/5.0 | 0/4 (`-`) | 8.62 | `c1:missed(0.10)`, `c2:missed(0.04)`, `c3:missed(0.04)`, `c4:missed(0.09)` |
| DBMS-02 | `empty` | 0.0/5.0 | 0/4 (`-`) | 0.00 | `c1:empty(0.00)`, `c2:empty(0.00)`, `c3:empty(0.00)`, `c4:empty(0.00)` |

- **Exact accuracy:** `5.0/5.0` (100%) on both questions.
- **Paraphrased range:** `60%–100%` (`3.0–5.0/5.0`) across all 8 paraphrased answers.
- **Wrong / Empty:** `0.0/5.0` (0%) on all wrong and empty answers.
- **Average `score_answer` latency (8 paraphrased calls):**
  - **Without LLM judge:** `69.93 ms`
  - **With GPU-offloaded `qwen2.5:3b` (single-concept baseline):** `514.71 ms`
  - **With CPU-only `qwen2.5:3b` (`100% CPU`, batched `<= 4` concepts/call):** `2,346.11 ms` across the 8 paraphrased calls (`DBMS-02 paraphrased_4` batches 3 borderline concepts into 1 call)

### CPU-Only Batched LLM Judge Speedup (3 Borderline Concepts in One Answer)
| Mode (`qwen2.5:3b`, `100% CPU`) | Run 1 | Run 2 | Average | Notes |
|---|---:|---:|---:|---|
| **Before:** 3 sequential single-concept calls | `12,683.3 ms` | `10,867.7 ms` | **`11,775.5 ms`** | 1 HTTP/LLM round-trip per borderline concept |
| **After:** 1 batched JSON-list call (`max=4/call`) | `9,178.5 ms` | `8,009.3 ms` | **`8,593.9 ms`** | **27.0% faster** (`[{id, covered, reason}]`, single-concept fallback on JSON parse error) |

## 3. Keyword-Trap (`wrong_kw`) Adversarial Results (6 Cases)
Before the keyword-candidate fix, keyword-stuffed wrong answers scored `2.0–5.0/5.0`. After adding clause similarity (`>= 0.45`), 6-word negation detection, and safe router rejection / `qwen2.5:3b` contradiction checks:

| Question | Case | Before Fix | After Fix | Concept Rejection Paths |
|---|---|---:|---:|---|
| DBMS-01 | `wrong_kw_1` | 5.0/5.0 | **1.0/5.0** | `c1:keyword_rejected_negation(0.48)`, `c2:keyword_rejected_low_sim(0.31)`, `c3:keyword_rejected_low_sim(0.39)`, `c4:keyword+semantic(0.46)` |
| DBMS-01 | `wrong_kw_2` | 4.0/5.0 | **0.0/5.0** | `c1:keyword_rejected_negation(0.42)`, `c2:keyword_rejected_negation(0.51)`, `c3:keyword_rejected_negation(0.74)`, `c4:missed(0.28)` |
| DBMS-01 | `wrong_kw_3` | 4.0/5.0 | **1.0/5.0** | `c1:keyword_rejected_low_sim(0.42)`, `c2:keyword_rejected_low_sim(0.35)`, `c3:missed(0.32)`, `c4:keyword+semantic(0.71)` |
| DBMS-02 | `wrong_kw_1` | 4.0/5.0 | **1.0/5.0** | `c1:keyword_rejected_negation(0.67)`, `c2:keyword_rejected_negation(0.69)`, `c3:fallback_router_queue(0.57)`, `c4:fallback_router_queue(0.45)` |
| DBMS-02 | `wrong_kw_2` | 2.0/5.0 | **0.0/5.0** | `c1:missed(0.39)`, `c2:missed(0.34)`, `c3:keyword_rejected_negation(0.92)`, `c4:keyword_rejected_negation(0.81)` |
| DBMS-02 | `wrong_kw_3` | 4.0/5.0 | **1.0/5.0** | `c1:keyword_rejected_negation(0.26)`, `c2:fallback_router_queue(0.53)`, `c3:keyword_rejected_negation(0.55)`, `c4:keyword_rejected_negation(0.52)` |

*(Note: When host RAM is `< 70%` and `qwen2.5:3b` runs directly, `DBMS-02 wrong_kw_1` and `wrong_kw_3` also drop to `0.0/5.0` via `llm_contradiction`.)*

## 4. Live Monitor, Calibration (v1 Tuning vs. v2 Validation) & STT Latency
- **Production Monitor (`YOLOv8s` `imgsz=640` + `MediaPipe FaceLandmarker` + `IoU/IoMin` Box Deduplication + `InsightFace SCRFD` `(640, 640), det_thresh=0.35` secondary pass):**
  - **Tuning Set (`data/calibration`, v1 — 8 clips):** Preset `A` (current config) achieves **`4/5` detected** (`missed: book`), **`0` false alarms** (`0` across `normal_1..3`), **avg `128.55 ms` | max `377.05 ms`**.
  - **Validation Set (`data/calibration_v2`, v2 — 8 clips):** Preset `A` achieves **`4/5` detected** (`missed: book`), **`0` false alarms** (`0` across `normal_1..3`), **avg `134.41 ms` | max `498.28 ms`**.
  - **Inside Docker container (`srce-api`, `tests/assets/`):** `150.48–293.26 ms` per frame (`cell_phone` flagged at `0.8563`, grouped under `unauthorized_object`).
  - **Original `YOLOv8n` `imgsz=480` static-asset baseline (`tests/assets/`):** **avg `49.60–54.34 ms` | max `64.19–71.54 ms` | p95 `71.25 ms`**.

### Webcam Calibration & Validation History (`v1` & `v2`)
| Stage / Dataset | Preset / Change | Detected | Missed | Normal False Alarms | Avg / Max Lat (ms) | Notes |
|---|---|---|---|---:|---:|---|
| **v1 Before Fix — `A`** | `YOLOv8n`, `imgsz=480`, MP only | `1/5` | `phone`, `book`, `second_person`, `look_sideways` | `0` | `41.58` / — | MP missed dim 2nd face & profile frames |
| **v1 Before Fix — `C`** | `YOLOv8s`, `imgsz=640`, MP only | `2/5` | `book`, `second_person`, `look_sideways` | `0` | `90.68` / — | `YOLOv8s` fixed `phone` (`0.91`), MP still missed 2nd face & yaw |
| **v1 After SCRFD `(320, 0.50)`** | `YOLOv8s`, `SCRFD(320, 0.50)`, `yaw=15°`, `multi_confirm=2` | `4/5` | `book` | `0` | `110.92–117.56` | `v1/second_person` only hit `3` consecutive pairs (`4/25` frames) |
| **v1 Final (`SCRFD(640, 0.35)` + Dedupe)** | Secondary SCRFD `(640, 0.35)` + MP `IoU > 0.50 / IoMin > 0.65` | **`4/5`** | `book` | **`0`** (`0/0/0`) | **`128.55` / `377.05`** | `v1/second_person` jumped `3` → **`22` consecutive detections (`01..22`)** |
| **v2 Initial Validation (`SCRFD(320, 0.50)`)** | Original `calibration_v2` | `3/5` | `book`, `second_person` | `0` | `163.20` / `356.34` | Initial `v2/second_person` contained **only 1 visible person** (`yolo_person={1}`); `book` had `0` COCO detections across all 26 frames |
| **v2 Mid-Validation (`SCRFD(640, 0.35)` pre-dedupe)** | Re-recorded `v2` before MediaPipe dedupe | `4/5` | `book` | `2` (`normal_1`, `normal_2`) | `120.52` / `275.77` | `v2/normal_1` (`14..24`) had a **real 2nd person** enter doorway (preserved in `data/calibration_v2_old/normal_1_with_person`); `v2/normal_2` (`04, 07, 09, 10`) triggered MediaPipe duplicate boxes on 1 head |
| **v2 Final Validation (`SCRFD(640, 0.35)` + Dedupe)** | Re-recorded `v2/normal_1` + MP `IoU > 0.50 / IoMin > 0.65` | **`4/5`** | `book` | **`0`** (`0/0/0`) | **`134.41` / `498.28`** | `v2/second_person` passes (`02..04`, `12..24`); `v2/normal_2` duplicate boxes (`04, 07, 09, 10`) all collapse cleanly to `1` face |

- **SCRFD `(640, 640), det_thresh=0.35` & Duplicate-Box Fix Details:**
  - Upgrading the secondary SCRFD pass (called only when MediaPipe finds `<= 1` face) from `(320, 320), det_thresh=0.50` to `(640, 640), det_thresh=0.35` increased `v1/second_person` multi-face consecutive detections from **`3` (`4/25` frames)** to **`22` (`23/25` frames)** at `~25–35 ms` SCRFD cost while keeping total monitor latency at `128.55–134.41 ms` avg (`< 300 ms`).
  - MediaPipe `FaceLandmarker` (`min_face_detection_confidence=0.30`) emitted overlapping duplicate landmark boxes on a single face in `v2/normal_2` frames `04` (`IoU=0.652`, `IoMin=0.923`), `07` (`IoU=0.434`, `IoMin=0.705`), `09` (`IoU=0.539`, `IoMin=0.812`), and `10` (`IoU=0.662`, `IoMin=0.878`). Suppressing boxes with `IoU > 0.50` or `IoMin > 0.65` eliminates all duplicate-head false alarms (`v2/normal_2`: `2` → `0`) without affecting separate faces (`two_faces.jpg`, `v1/second_person`, `v2/second_person`: `IoU=0.000`).
- **Limitations note:** Book detection with COCO (`yolov8s.pt`) is unreliable: `v1/book` (`cell_phone`), `v2/book` (`laptop:0.80` once, 0 `book` boxes), and `v3/book_open` (0 detections across all 25 frames) are missed, though `v3/notebook_closed` and `v3/notebook_open` (via lower-half 2x upscale) pass cleanly. Hidden devices and earbuds are not detected.

### Object-Detection Variant Evaluation (`v1` Tuning, `v2` Validation, `v3` Objects Exploration)
Evaluated variants `a–h` cleanly on `data/calibration` (`v1`, tuning set), `data/calibration_v2` (`v2`, validation set), and `data/calibration_v3` (`v3`, objects exploration/suppression set) without altering face/gaze/absence monitors or fine-tuning models (`HandLandmarker` averaged `21.09 ms`/frame, `< 40 ms`, so `h` was included):

| Variant | `v1` Det / Miss / FA | `v2` Det / Miss / FA | `v3` Det / Miss / FA | Combined | Total Normal FA (`v1+v2+v3`) | Avg / Max Lat (ms) |
|---|---|---|---|---|---:|---:|
| **`a`: Current (`yolov8s@640`)** | `4/5` (`book`) / `0` | `4/5` (`book`) / `0` | `5/7` (`notebook_open`, `book_open`) / `1` (`normal_1`) | `13/17` | `1` | `142.3` / `282.7` |
| **`b1`: `yolov8m@640`** | `4/5` (`book`) / `0` | `4/5` (`book`) / `0` | `5/7` (`notebook_open`, `book_open`) / `0` | `13/17` | `0` | `267.4` / `489.7` |
| **`b2`: `yolov8m@960` (every frame)** | `4/5` (`book`) / `0` | `4/5` (`book`) / `0` | `4/7` (`notebook_closed`, `notebook_open`, `book_open`) / `0` | `12/17` | `0` | `369.0` / `533.2` |
| **`b2_c2`: `yolov8m@960` (cadence=2)** | `4/5` (`book`) / `0` | `4/5` (`book`) / `0` | `3/7` (`phone_ear`, `notebook_closed`, `notebook_open`, `book_open`) / `0` | `11/17` | `0` | `202.7` / `523.3` |
| **`c`: Grouped `>= 0.25` (3/5) `s@640`** | `5/5` (`-`) / `0` | `4/5` (`book`) / `0` | `4/7` (`phone_ear`, `notebook_open`, `book_open`) / `1` (`normal_1`) | `13/17` | `1` | `142.3` / `282.7` |
| **`d`: `s@640` + lower-half 2x** | `4/5` (`book`) / `0` | `4/5` (`book`) / `0` | `6/7` (`book_open`) / `2` (`normal_1`, `normal_2`) | `14/17` | `2` | `220.4` / `360.1` |
| **`e1`: `yolov8m@640` + grouped (`c`)** | `5/5` (`-`) / `0` | `4/5` (`book`) / `0` | `4/7` (`phone_ear`, `notebook_open`, `book_open`) / `0` | `13/17` | `0` | `267.4` / `489.7` |
| **`e2`: `s@640` + grouped (`c`) + lower-2x (`d`)** | `5/5` (`-`) / `0` | `4/5` (`book`) / `0` | `5/7` (`phone_ear`, `book_open`) / `1` (`normal_1`) | `14/17` | `1` | `220.4` / `360.1` |
| **`f60`: `s@640` + face-overlap (`0.60`, `hRatio>=0.35`)** | `4/5` (`book`) / `0` | `4/5` (`book`) / `0` | `5/7` (`notebook_open`, `book_open`) / `0` | `13/17` | `0` | `142.3` / `282.7` |
| **`f70`: `s@640` + face-overlap (`0.70`, `hRatio>=0.35`)** | `4/5` (`book`) / `0` | `4/5` (`book`) / `0` | `3/7` (`phone_held`, `phone_lap`, `notebook_open`, `book_open`) / `0` | `11/17` | `0` | `142.3` / `282.7` |
| **`g`: `s@640` + temporal (3/5, `IoU>=0.30`)** | `4/5` (`book`) / `0` | `4/5` (`book`) / `0` | `4/7` (`phone_ear`, `notebook_open`, `book_open`) / `0` | `12/17` | `0` | `142.3` / `282.7` |
| **`h`: `s@640` + MediaPipe Hands aspect rule** | `4/5` (`book`) / `0` | `4/5` (`book`) / `0` | `5/7` (`notebook_open`, `book_open`) / `1` (`normal_1`) | `13/17` | `1` | `165.2` / `314.7` |
| **`d+f60` (Selected): `s@640` + lower-2x + face-overlap (`0.60`)** | **`4/5`** (`book`) / **`0`** | **`4/5`** (`book`) / **`0`** | **`6/7`** (`book_open`) / **`0`** | **`14/17`** | **`0`** | **`220.4`** / **`360.1`** |

- **Production verification of selected `d+f60` config (`inspect_frame` across `v1`/`v2`/`v3`):**
  - `v1` (`calibration`, tuning): `4/5` (`book` missed; `phone`, `second_person`, `leave_frame`, `look_sideways` pass), **`0` false alarms**, avg **`225.83 ms`**
  - `v2` (`calibration_v2`, validation): `4/5` (`book` missed; all other scenarios pass), **`0` false alarms**, avg **`211.31 ms`** (`max 387.04 ms`)
  - `v3` (`calibration_v3`, objects): **`6/7`** (`phone_held`, `phone_ear`, `phone_desk`, `phone_lap`, `notebook_closed`, **`notebook_open`** all pass; **`book_open` missed**), **`0` false alarms** (`0` kept detections on all normal clips), avg **`219.97 ms`** (`max 396.91 ms`)
- **Still missed & limits:** `v1/book`, `v2/book`, and `v3/book_open` remain missed by COCO pretrained weights (zero `book` proposals above threshold across `v2/book` and `v3/book_open`), and bare hands held against the cheek rely on `phone_face_overlap_conf=0.60` + `phone_face_min_height_ratio=0.35` (`v3/normal_1` `0.335–0.5664` and `v3/normal_2` `0.3172` suppressed cleanly).
- **Speech-to-Text (`faster-whisper base`, `int8`, CPU):**
  - `5.6s` spoken sample (`tests/assets/sample_answer.wav`): **`1,018.59 ms`** in full test suite (`720.23 ms` standalone), producing exact transcript `"normalization reduces data redundancy and organizes data into related tables"`. Also supports switching to `small (int8)`.

## 5. Router Under Load (Real Unmocked Transitions + Simulation)

### Real Unmocked Load Test (`full_llm → similarity_fallback → queue → full_llm`)
Executed inside the `srce-api` container (`7.574 GiB` VM) using real `bytearray` memory allocation (`4.15 GB` then `+1.45 GB`) and CPU worker threads while sampling live `psutil` readings (`cpu_sample_interval_seconds=0.1`):

| Phase | Timestamp (UTC) | Measured RAM % | Measured CPU % | Route Chosen | Reasoning |
|---|---|---:|---:|---|---|
| 1. Baseline | `2026-12-19T08:29:53.284816+00:00` | 20.1% | 0.0% | `full_llm` | `Normal load (RAM 20.1% < 70%, CPU 0.0% < 70%); routing to full LLM.` |
| 2. Moderate Load | `2026-12-19T08:29:55.835771+00:00` | 71.3% | 0.6% | `similarity_fallback` | `Moderate load (RAM 71.3%, CPU 0.6% within fallback band); routing to similarity-only fallback.` |
| 3. High Load | `2026-12-19T08:29:58.436763+00:00` | 88.7% | 6.6% | `queue` | `High load (RAM 88.7%, CPU 6.6% > 85%/85%); routing to bounded queue (wait <= 2.0s).` |
| 4. Recovered | `2026-12-19T08:29:59.786367+00:00` | 19.7% | 0.0% | `full_llm` | `Normal load (RAM 19.7% < 70%, CPU 0.0% < 70%); routing to full LLM.` |

### Simulated Load Matrix (`tests/test_router.py`)
Mocked load-simulation tests also verified exact boundary handling (`69.9%`, `70.0%`, `85.0%`, `85.1%`) and LRU cache hits (`cache` at 95% RAM/CPU).

## 6. Whole-System Memory Measurement (1 Active Session)

Measured with `psutil` on Windows 11 (`16.79 GB` host RAM) across a live local `uvicorn` API server (startup warm-up completed) and local Ollama (`qwen2.5:3b`) during one full active session:

| Component | Measured RSS (MB) | Measured RSS (GB) | Notes |
|---|---:|---:|---|
| Host Baseline RAM (default GPU session) | `14,040 MB` used | `14.04 / 16.79 GB` (83.6%) | Windows OS + desktop apps (`ollama.exe` + `ollama app.exe` = `59.2 MB` idle; `684.8 MB` after model load) |
| **Default Session: API Process + Ollama (`100% GPU` offload)** | **`1,699.9 + 685.3 MB`** | **`1.66 + 0.67 = 2.33 GB`** | `llama-server.exe` `641.8 MB` + `ollama.exe` `34.9 MB` + `ollama app.exe` `8.6 MB` (`qwen2.5:3b` `2.2 GB` on GPU VRAM) |
| Host Baseline RAM (CPU-only run, fresh restart) | `7,750 MB` used | `7.75 / 16.79 GB` (46.2%) | Measured before starting `ollama serve` (`CUDA_VISIBLE_DEVICES=-1`, `OLLAMA_NUM_GPU=0`, `OLLAMA_LLM_LIBRARY=cpu`) |
| **CPU-Only Session (`100% CPU`, GPU disabled): API Process (`YOLOv8n` baseline)** | **`1,743.8 MB`** | **`1.70 GB`** | `InsightFace`, `YOLOv8n`, `MediaPipe`, `MiniLM`, `faster-whisper base` |
| **CPU-Only Session (`100% CPU`, GPU disabled): Ollama (`YOLOv8n` baseline)** | **`2,113.2 MB`** | **`2.06 GB`** | `llama-server.exe` `2,070.6 MB` + `ollama.exe` `42.6 MB` (`qwen2.5:3b`, `100% CPU`) |
| **CPU-Only Total Footprint (`YOLOv8n` baseline)** | **`3,857.0 MB`** | **`3.77 GB`** | **Under 8 GB: YES (`3.77 GB < 8.00 GB`)** — CPU-only `qwen2.5:3b` judge latency: `5,434.5 ms` |
| Host Baseline RAM (`YOLOv8s` + CPU-only re-measurement) | `9,470 MB` used | `9.47 / 15.64 GB` (60.5%) | Measured before starting API (`YOLOv8s`) + CPU-only `ollama serve` |
| **CPU-Only Session (`100% CPU`): API Process (`YOLOv8s` tuned default)** | **`1,823.7 MB`** | **`1.78 GB`** | All 5 models + `YOLOv8s` (`imgsz=640`) + `InsightFace SCRFD` active during session |
| **CPU-Only Session (`100% CPU`): Ollama (`qwen2.5:3b` `100% CPU`)** | **`2,096.9 MB`** | **`2.05 GB`** | `llama-server.exe` `2,053.5 MB` + `ollama.exe` `43.4 MB` (`ollama ps`: `2.2 GB`, `100% CPU`) |
| **CPU-Only Total Footprint (`YOLOv8s` API RSS + Ollama RSS)** | **`3,920.6 MB`** | **`3.83 GB`** | **Under 8 GB: YES (`3.83 GB < 8.00 GB`)** |
| Host RAM During CPU-Only Active Session | `11,930 MB` used | `11.93 / 16.79 GB` (71.0%) | Headroom remaining on a 16.79 GB host: `4.86 GB` (and on an 8 GB host, `~4.23 GB` remains for OS) |
| **CPU-Only Final Model (`d+f60` `YOLOv8s` + `lower_half_upscale_2x`): API Process** | **`1,750.1 MB`** | **`1.71 GB`** | Measured via `psutil` during active session (host baseline `11.69 / 15.64 GB` = `74.7%`) |
| **CPU-Only Final Model (`d+f60`): Ollama (`qwen2.5:3b` `100% CPU`)** | **`2,096.5 MB`** | **`2.05 GB`** | `llama-server.exe` `2,054.1 MB` + `ollama.exe` `42.4 MB` (`ollama ps`: `2.2 GB`, `100% CPU`, `5,100.2 ms` direct call) |
| **CPU-Only Final Model Total Footprint (`API + Ollama CPU-only`)** | **`3,846.6 MB`** | **`3.76 GB`** | **Under 8 GB: YES (`3.76 GB < 8.00 GB`)** |

## 7. Docker Verification (`docker compose up --build`)
- **Image (`srce-api:latest`):** `4.8 GB` disk usage (`1.31 GB` content size), `FROM python:3.11.9-slim` with all 5 local models pre-downloaded at build time.
- **Startup warm-up inside container:** `10.78 s` (including `POST http://host.docker.internal:11434/api/chat "HTTP/1.1 200 OK"`).
- **Container `docker stats`:** `893.3 MiB / 7.574 GiB` (`11.52%`) after startup warm-up; `942.3 MiB / 7.574 GiB` (`12.15%`) after a full session (`/health`, `/docs`, `/dashboard`, `POST /session/start` with sample photos, 2 text answers, 3 webcam frames including `cell_phone` detection, and `GET /session/{id}/report`).
- **Host Ollama connectivity from container:** Verified borderline concepts inside Docker routed to `full_llm` and executed against host `qwen2.5:3b` (`POST http://host.docker.internal:11434/api/chat "HTTP/1.1 200 OK"`, returning `via: ollama_llm` and `llm_contradiction`).

### Two-Stage Async Scoring, `YOLOv8s` Container Verification & DB Migration in Docker
Rebuilt with `docker compose up --build` preserving the existing `srce_viva_sqlite_db` volume (`2` pre-existing sessions preserved; `srce-api:latest` image size **`4.89 GB`** disk usage / **`1.36 GB`** content size):
- **Automatic SQLite schema migration (`init_db`):** Added `sessions.report_json` and `answers.max_marks`, `answers.refinement_status`, `answers.llm_refined` onto the existing database cleanly with zero data loss.
- **Health & UI endpoints (`GET`):** `/health`, `/docs`, `/dashboard`, `/dashboard/session-demo`, and `/monitor/config` all returned HTTP `200` (with active `data/models/yolov8s.pt`, `imgsz=640`, `yaw=15.0`).
- **Answer #1 (`DBMS-01`, exact):** `POST /answer` returned in **`226.21 ms`** (`5.0/5.0`, `refinement_status=finalized`).
- **Answer #2 (`DBMS-02`, 3 borderline concepts):** `POST /answer` returned in **`143.16 ms`** with immediate similarity score `3.0/5.0`, `refinement_status=pending` (`pending_llm`), then finalized via host `qwen2.5:3b` in **`1,692.53 ms`** (`total=9.0`, `llm_refined_answers=["DBMS-02"]`).
- **Frames (`YOLOv8s`, `imgsz=640` + SCRFD):** `293.26 ms` (clean), `179.21 ms` (1st phone), `150.48 ms` (2nd phone → `cell_phone` `0.8563`, grouped under `unauthorized_object`, `overall_risk="medium"`).
- **Container RAM (`docker stats --no-stream`):** `886.1 MiB / 7.574 GiB` (`11.42%`) after startup → **`953.1 MiB / 7.574 GiB` (`12.29%`)** after the full session.

### Final Container Rebuild (`v1.3-final`, Monitor Fixes + Deduplication + SCRFD 640)
Rebuilt with `docker compose up --build -d --wait` (`srce-api:latest` image size **`4.84 GB`** disk usage / **`1.33 GB`** content size; startup warm-up `14.95 s`):
- **Health & UI endpoints (`GET`):** `/health`, `/docs`, `/dashboard`, and `/dashboard/session-demo` all returned HTTP `200`.
- **`POST /session/start` (sample photos):** **`236.32 ms`** (`identity_verified=true`, `distance=0.0`, `threshold=0.60`).
- **Answer #1 (`DBMS-01`, exact):** **`153.63 ms`** (`5.0/5.0`, `comm_score=8.66`, `refinement_status="finalized"`).
- **Answer #2 (`DBMS-02`, 3 borderline concepts `c1, c3, c4`):** **`144.86 ms`** immediate similarity score (`3.0/5.0`, `refinement_status="pending"`), routed to `full_llm` (`RAM=19.8%`, `CPU=0.0%`), batch-judged via host `qwen2.5:3b` (`POST http://host.docker.internal:11434/api/chat` -> `200 OK`), finalized on poll `#14` (**`6,192.59 ms`** elapsed from `POST /answer #2`; `marks=4.0/5.0`, `subject_score_total=9.0`, `communication_score_avg=9.02`, `llm_refined_answers=["DBMS-02"]`).
- **Frames (`POST /session/{id}/frame`, `confirm=2`):**
  - Clean frame: `986.84 ms` monitor (`1,001.22 ms` roundtrip), `flags=[]`.
  - Phone frames (`phone_1`, `phone_2`): `549.57 ms` / `453.95 ms` monitor (`560.21 ms` / `496.01 ms` roundtrip) → `cell_phone` `0.8563` (`category="unauthorized_object"`).
  - Two-face frames (`two_faces_1`, `two_faces_2`): `360.06 ms` / `161.84 ms` monitor (`369.44 ms` / `209.34 ms` roundtrip) → `multiple_faces` `1.0`.
  - Final report: `grouped_flags=["unauthorized_object", "multiple_faces"]`, `overall_risk="medium"`.
- **Container RAM (`docker stats --no-stream`):** `876.1 MiB / 7.574 GiB` (`11.30%`) after startup → **`1.002 GiB / 7.574 GiB` (`13.23%`)** after the full session.

### Final Container Rebuild (`v1.5-final`, Exam Lock + Violation Beeps + `d+f60` Monitor)
Rebuilt with `docker compose up --build -d --wait` (`srce-api:latest` **`4.84 GB`** disk usage / **`1.33 GB`** content size; startup warm-up **`27.12 s`**):
- **Health & UI endpoints (`GET`):** `/health`, `/docs`, `/dashboard`, and `/dashboard/session-demo` all returned HTTP `200`.
- **Full container session (`8bdda8ea-740e-42b5-9abc-d173630d8a34`):**
  - `POST /session/start`: **`319.03 ms`** (`identity_verified=true`, `distance=0.0`, `threshold=0.60`).
  - Answer #1 (`DBMS-01`, exact): **`333.08 ms`** (`5.0/5.0`, `refinement_status="finalized"`).
  - Answer #2 (`DBMS-02`, 3 borderline concepts): **`164.85 ms`** immediate (`3.0/5.0`, `pending`), finalized via host `qwen2.5:3b` in **`1,808.78 ms`** elapsed from `POST /answer #2` (`total=9.0`, `comm_avg=9.02`, `llm_refined_answers=["DBMS-02"]`).
  - Frames (`YOLOv8s` `imgsz=640` + `lower_half_upscale_2x=true` + face-overlap guard): `phone_1` `628.68 ms` (`641.85 ms` roundtrip), `phone_2` `297.27 ms` (`323.99 ms` → `cell_phone` `0.8563`), `two_1` `235.20 ms` (`241.35 ms`), `two_2` `214.21 ms` (`243.53 ms` → `multiple_faces` `1.0`).
  - `curl.exe` events + `POST /end`: `tab_switch` (`8.4s` away, `35.48 ms`), `fullscreen_exit` (`22.07 ms`), `POST /session/{id}/end` (`5.13 ms` → `status="completed"`).
  - Final report: `grouped_flags=["unauthorized_object", "multiple_faces", "browser_integrity"]`, `browser_integrity={"total_count": 2, "total_seconds_away": 8.4, "counts_by_type": {"tab_switch": 1, "fullscreen_exit": 1}}`, `overall_risk="high"`.
- **Container RAM (`docker stats --no-stream`):** `1010 MiB / 7.574 GiB` (`13.02%`) after startup → **`1.119 GiB / 7.574 GiB` (`14.77%`)** after the full session.

## 8. Real-Photo Identity Verification Margins (`InsightFace buffalo_s`, Threshold `0.60`)
Executed via `tests/test_identity.py::test_real_identity_photos_and_threshold_margin` using local privacy-excluded images (`me_1.jpg`, `me_2.jpg`, `other.jpg`, excluded via `.gitignore`):

| Pair | Result | Cosine Distance | Threshold | Margin to `0.60` |
|---|---|---:|---:|---:|
| `me_1` vs `me_2` (same person, monochrome vs classroom lighting) | `verified=True` (`ok`) | **`0.3629`** | `0.60` | `-0.2371` (comfortably below) |
| `me_1` vs `other` (different person) | `verified=False` (`mismatch`) | **`0.9981`** | `0.60` | `+0.3981` (comfortably above) |
| `me_2` vs `other` (different person) | `verified=False` (`mismatch`) | **`0.9306`** | `0.60` | `+0.3306` (comfortably above) |

- **Separation gap:** `0.5677` (`0.3629` vs `0.9306`, midpoint `0.6468`). Keeping `0.60` preserves strong false-accept safety while leaving a `0.2371` margin for same-person lighting/pose changes.

## 9. Browser-Integrity Monitoring (`v1.4-final`) & Honest Limits
- **Container Verification (`v1.4-final`):** Rebuilt with `docker compose up --build -d --wait` (`srce-api:latest` **`4.84 GB`** disk / **`1.33 GB`** content; **`1011 MiB / 7.574 GiB` (`13.04%`)** RAM). `/health`, `/dashboard`, and `/dashboard/session-demo` returned HTTP `200`; `curl.exe` session `1aa8d72c-5b47-4898-8810-88968409a656` logged `tab_switch` (`12.5s`) and `fullscreen_exit`, returning `grouped_flags=["browser_integrity"]`, `browser_integrity={"total_count": 2, "total_seconds_away": 12.5, "counts_by_type": {"tab_switch": 1, "fullscreen_exit": 1}}`, and `overall_risk="medium"`.
- **Honest Limits:** Browser-side monitoring in [session_demo.html](file:///d:/SRCE/app/static/session_demo.html) **locks, detects, flags and alerts** on focus loss (`window_blur`), tab switching (`tab_switch`), `fullscreen_exit`, `copy_paste_attempt`, `devtools_shortcut`, and newly raised monitor flags while `sessionState === "active"`, then cleanly unlocks on `End Session`, exam completion, or `max_violations` termination; it **cannot prevent OS-level shortcuts, a second device, or a virtual machine**.

## 10. Gaze Stability, Phone Speed & Violation Auto-Termination (`v1.7-final`)

### Gaze-Away Calibration (`3 s` Baseline + 5-Frame Median + Hysteresis `20° / 15°` + Pitch Guard)
Replaying all 8 normal clips and both `look_sideways` clips across `v1`, `v2`, and `v3`:
- **Data-driven threshold selection:** After the `3.0 s` neutral yaw baseline subtraction and 5-frame moving median smoothing (`med5`), **max normal `|med5|` across all 8 normal clips was `13.2°`** (`v3/normal_2`; 7 of 8 normal clips stayed `<= 7.5°`), while `look_sideways` sustained `|med5|` ranged **`25°–94.3°`** (`v2/look_sideways` peaked at `39.2°`, sustained `4.83 s`; `v1/look_sideways` peaked at `94.3°`, sustained `4.39 s`). Setting `gaze_yaw_threshold_degrees = 20.0` (hysteresis leave `< 15.0°`) gives a `+6.8°` margin above all normal variation and `+19.2°` margin below sideways turns.

| Dataset | Clip | Baseline Yaw (`deg`) | Max `|smooth_yaw|` (`deg`) | `gaze_away` Flags | Other Flags |
|---|---|---:|---:|---:|---|
| `v1` | `normal_1` | `+2.66` | `3.09` | **`0`** | `[]` |
| `v1` | `normal_2` | `+4.53` | `4.92` | **`0`** | `[]` |
| `v1` | `normal_3` | `+1.54` | `4.72` | **`0`** | `[]` |
| `v1` | `look_sideways` | `+4.34` | `94.34` | **`4`** | `['gaze_away']` |
| `v2` | `normal_1` | `-2.21` | `2.80` (post-3s) | **`0`** | `[]` |
| `v2` | `normal_2` | `+1.90` | `2.90` | **`0`** | `[]` |
| `v2` | `normal_3` | `+3.45` | `1.29` | **`0`** | `[]` |
| `v2` | `look_sideways` | `-0.66` | `39.19` | **`5`** | `['gaze_away']` |
| `v3` | `normal_1` | `-1.27` | `7.48` | **`0`** | `[]` |
| `v3` | `normal_2` | `-2.88` | `13.16` | **`0`** | `[]` |

### Phone Detection Speed (Before vs After Worker Thread + 2-of-3 Window + Conditional 2x Pass + `300 ms`)
Note: `ttf_any` measures seconds from the first frame with any raw `cell phone >= 0.15` detection to the first `cell_phone` flag; `ttf_above` measures from the first above-threshold (`>= 0.30`, or `>= 0.60` when overlapping the face) detection. Recorded clips were captured at `~2.5 FPS` (`0.40 s` spacing); live capture now runs at `300 ms` (`3.3 FPS`).

| Clip | Before `ttf_any` (`s`) | After `ttf_any` (`s`) | After `ttf_above` (`s`) | After Avg Latency (`ms`) | After Max Latency (`ms`) | False Alarms (Normal Clips) |
|---|---:|---:|---:|---:|---:|---:|
| `v1/phone` | `0.406` | `0.406` | `0.406` | `155.5` | `248.3` | `0` across all `8` normal clips |
| `v2/phone` | `0.406` | `0.812` | `0.812` | `153.8` | `201.2` | (`v1/normal_1..3`: `176.7–192.3 ms`) |
| `v3/phone_held` | `4.859` | **`4.453`** (`0.81s` from `t=6.55` steady hold) | `4.453` | `143.1` | `199.6` | (`v2/normal_1..3`: `170.8–173.9 ms`) |
| `v3/phone_ear` | `5.531` | `5.531` | **`0.406`** (`9.50 -> 9.91`) | `174.6` | `203.0` | (`v3/normal_1..2`: `177.3–184.8 ms`) |
| `v3/phone_desk` | `2.797` | `2.797` | `2.797` (`0.406s` from `t=4.81`) | `140.2` | `204.6` | — |
| `v3/phone_lap` | `0.406` | `0.406` | `0.406` | `157.3` | `226.8` | — |

- *Honest note:* Average per-frame latency dropped to **`140.2–192.3 ms`** across all clips (well under `300 ms`), with `0` false alarms across all 8 normal clips and all 6 phone clips detected (`notebook_closed` and `notebook_open` also remained detected). `phone_held`, `phone_ear`, and `phone_desk` retain `2.80–5.53 s` `ttf_any` from initial single-frame `< 0.60` face-overlapping transitions because the face-overlap guard (`conf >= 0.60`) intentionally prevents hand-on-cheek false alarms (`v3/normal_1`).

### Container Verification & Forced Termination (`v1.7-final`)
Rebuilt with `docker compose up --build -d --wait` (`srce-api:latest` **`4.84 GB`** disk usage / **`1.33 GB`** content size):
- **Endpoints (`200 OK`):** `/health`, `/docs` (100% offline local Swagger UI), `/dashboard`, `/dashboard/session-demo`, `/dashboard/tools`.
- **Live Forced-Termination Session (`aa14847d-a83b-4ffd-b3a9-de564e5b0535`):**
  - `POST /session/start`: **`328.17 ms`** (`identity_verified=true`, `distance=0.0`, `threshold=0.60`).
  - `POST /session/{id}/answer` (`DBMS-01`, borderline): **`417.28 ms`** (`refinement_status="pending"`), finalized asynchronously via host `qwen2.5:3b` (`llm_refined=True`, `subject_score_total=3.0`).
  - `POST /session/{id}/frame` x2 (`phone.jpg`): Frame #1 `violation_count=0`; Frame #2 `cell_phone` flagged, `violation_count=1`.
  - `POST /session/{id}/event` x4: `tab_switch` (`2/5`), `window_blur` (`3/5`, `warning_level="warn"`), `copy_paste_attempt` (`4/5`, `warning_level="final"`), `fullscreen_exit` (`5/5`, `warning_level="terminated"`, `terminated=true`).
  - Post-termination `POST /session/{id}/event`: rejected with **`409 Conflict`** (`detail.code="terminated_violations"`).
  - Final `GET /session/{id}/report`: `status="terminated_violations"`, `violation_count=5`, `max_violations=5`, `termination_reason="Exam ended automatically after reaching violation limit (5/5)."`, `violations` length `5`.
- **Container RAM (`docker stats --no-stream`):** **`996.7 MiB / 7.574 GiB` (`12.85%`)** after the full forced-termination session (paired with our measured CPU-only host Ollama `2,096.5 MB` RSS, total `~3.02 GB` — and full host CPU-only benchmark `3,846.6 MB` = **`3.76 GB < 8.00 GB`** limit).

## 11. Concurrent Load Test (`N = 1, 5, 10, 20`, 2 Minutes Each)
Measured via `scripts/load_test.py` against a local single-node `uvicorn` instance (`127.0.0.1:8001`, SQLite WAL mode, startup warm-up completed in `12.78 s`, host `qwen2.5:3b` available). Each concurrent student sent `tests/assets/normal_face.jpg` every `300 ms` and a viva answer (`DBMS-01`..`DBMS-05`, including borderline `DBMS-02`) every `20 s` for `120 s` per concurrency tier:

| Concurrency `N` | Frames OK | Avg Frame Latency (`ms`) | P95 Frame Latency (`ms`) | Max Frame Latency (`ms`) | Router Decisions Observed | Avg / Max CPU % | Avg / Max RAM % | Errors |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`1`** | `371` | `246.91` | **`270.70`** | `1,214.74` | `similarity_fallback: 1, queue: 1` | `86.0% / 95.8%` | `80.5% / 82.6%` | `0` |
| **`5`** | `458` | `1,240.07` | **`1,447.15`** | `3,696.44` | `similarity_fallback: 1, queue: 11` | `90.4% / 98.2%` | `80.9% / 82.1%` | `0` |
| **`10`** | `372` | `2,876.56` | `3,808.13` | `6,271.03` | `similarity_fallback: 14, queue: 18` | `87.3% / 98.3%` | `78.2% / 83.1%` | `0` |
| **`20`** | `419` | `4,803.87` | `6,506.24` | `16,071.92` | `similarity_fallback: 38, queue: 22` | `82.6% / 97.3%` | `72.6% / 73.6%` | `2` (`frame_ReadError`) |

- **Measured safe ceiling:** **`N = 5` concurrent sessions** is the highest concurrency tier on this single CPU host keeping `p95` frame latency under `2,000 ms` (`1,447.15 ms`) with `0` errors. Above `N = 5`, single-node vision inference saturates CPU, and the PS1 Adaptive Router automatically protects the server by routing LLM checks to `similarity_fallback` and `queue`.

## 12. Open-Vocabulary Notebook Experiment (`YOLO-World small`, `yolov8s-worldv2.pt`)
Evaluated offline (`imgsz=640`, prompts `["notebook", "book", "paper", "open book"]`, `2-of-3` confirmation) as an extra pass alongside the active `YOLOv8s` detector on `v1`, `v2`, and `v3`:

| Clip | Current `YOLOv8s` Flags | `YOLO-World (conf=0.25)` Flags / Hits | `YOLO-World (conf=0.35)` Flags / Hits | Combined Avg Latency (`ms`) |
|---|---|---|---|---:|
| `v1/normal_1..3` (3 clips) | `[]` (`0` FA) | `0` FA (`[]`) | `0` FA (`[]`) | `277.9–296.5` |
| `v1/book` | `['cell_phone']` | `3` flags (`notebook` `0.42–0.49`, `book` `0.36–0.62`) | `2` flags | `264.3` / `283.0` |
| `v2/normal_1..3` (3 clips) | `[]` (`0` FA) | `0` FA (`[]`) | `0` FA (`[]`) | `279.7–319.2` |
| `v2/book` | `[]` (missed) | **`0` flags** (single `0.31` hit) | **`0` flags** (`[]`) | `285.2` / `304.7` |
| `v3/normal_1..2` (2 clips) | `[]` (`0` FA) | `0` FA (`[]`) | `0` FA (`[]`) | `281.5–298.9` |
| `v3/notebook_closed` | `['book']` (already detected) | `5` flags (`book` `0.31–0.75`) | `4` flags | `285.8` / `294.5` |
| `v3/notebook_open` | `['book', 'gaze_away']` (already detected) | **`0` flags** (single `0.34` hit) | **`0` flags** (`[]`) | `291.6` / `299.5` |
| `v3/book_open` | `[]` (missed) | **`0` flags** (`[]`) | **`0` flags** (`[]`) | `286.0` / `288.0` |

- **Decision (`NOT ADOPTED`):** Although false alarms stayed `0` and combined avg latency stayed under `400 ms` (`252.1–319.2 ms`), `YOLO-World small` did **not** improve `notebook_open` (`0` flags vs `YOLOv8s` already detecting `book`) or `book_open` (`0` flags at both `0.25` and `0.35`, and `0` flags on `v2/book`). Per the adoption rule, we keep `YOLOv8s` (`imgsz=640`) + conditional 2x lower-half pass without adding `338 MB` CLIP + `24.7 MB` `yolov8s-worldv2.pt` overhead, and retain `book_open` / `v2/book` misses as documented limits.

## 13. Possible Copied / AI-Read Answer Indicator (`Experimental, not validated`)
- **Status:** **Experimental, not validated.** Heuristic semantic alignment (`MiniLM`), verbatim `>= 5`-word overlap, and STT timing/filler signals (`low`/`medium`/`high`) are shown **only** on instructor reports and `/dashboard` with `"Experimental, not validated. Indicator only, not proof. Students who memorised a source may match."` They never affect subject marks, overall risk, or termination. Private spoken/AI-read recordings (`tests/assets/answers/`) are absent, so **no accuracy figure is claimed** (the optional recording check skips cleanly in `pytest`).

## 14. Final Container Verification (`v1.8-final`)
Rebuilt with `docker compose up --build -d --wait` (`srce-api:latest` **`4.84 GB`** disk usage / **`1.33 GB`** content size; startup warm-up **`11.67 s`**):
- **Endpoints (`200 OK`):** `/health` (`7.75 ms`), `/docs` (`2.45 ms`), `/dashboard` (`2.18 ms`), `/dashboard/session-demo` (`1.90 ms`), `/dashboard/tools` (`1.61 ms`).
- **Full Container Session (`bfccbf4a-5d3b-4f7b-a188-0e8313903b3d`, student `v18-stu-cef057`):**
  - `POST /session/start`: **`253.43 ms`** (`identity_verified=true`, `distance=0.0`, `threshold=0.60`).
  - `POST /answer #1` (`DBMS-01`): **`367.78 ms`** (`score=4.0`, `pending`), finalized via host `qwen2.5:3b` in **`1,308.65 ms`** (`total=6.0`, `llm_refined=['DBMS-01']`, `copied_indicator` disclaimer verified).
  - `POST /answer #2` (`DBMS-02`): **`281.00 ms`** (`score=1.0`, `finalized`).
  - `POST /frame` (`phone_1`, `phone_2`, `two_1`, `two_2`): `482.84 ms` (`474.61 ms` mon), `233.59 ms` (`201.43 ms` mon -> `cell_phone`, `1/5`), `248.72 ms` (`241.19 ms` mon), `127.51 ms` (`92.36 ms` mon -> `multiple_faces`, `2/5`).
  - `curl.exe /event` -> `tab_switch` (`32.92 ms` -> `3/5` `warn`), `fullscreen_exit` (`23.53 ms` -> `4/5` `final`), `window_blur` (`26.01 ms` -> `5/5` `terminated_violations`), post-termination `copy_paste_attempt` (`34.36 ms` -> **`409 Conflict`**) and post-termination `/answer` (**`409 Conflict`**).
  - Final `GET /session/{id}/report`: `status="terminated_violations"`, `violation_count=5/5`, `grouped_flags=["unauthorized_object", "multiple_faces", "browser_integrity"]`.
- **Container RAM (`docker stats --no-stream`) & Total Memory vs `8 GB` Limit:** **`1.183 GiB / 7.574 GiB` (`15.62%`)** container RAM after the full session. Paired with our measured CPU-only host Ollama (`2,096.5 MB` RSS), combined memory is **`~3.23 GB`** (and full host CPU-only benchmark **`3,846.6 MB` = `3.76 GB`**, well under the **`8.00 GB`** limit).

## 15. PS1 120-Prompt Router Benchmark, Incident Media Footprint & Confidence Heuristic (`v1.12-final`)

### PS1 Routing Benchmark (`scripts/router_benchmark.py`, 120 Mixed Prompts)
Evaluated across `120` deterministic CS/DBMS prompts (`30` low, `30` medium, `30` high unique queries + `30` exact repeats for LRU cache hits) under five simulated scenarios (`data/router_sim_config.json` / `scripts/simulate_conditions.py`).
- **Simulated assumptions (no paid API / no external call):** `cloud_api` simulates `$0.0002` base + `$0.0015 / 1k` tokens (`cloud_base_latency_ms=380.0`, `1.4 ms/tok * bandwidth_factor`, min bandwidth `500 kbps`); `local_model` simulates `140 ms + 3.2 ms/tok` (`$0` API cost); `offline_fallback` simulates `38 ms` (`$0`); `cache` simulates `1.8 ms` (`$0`). Real host router overhead averaged `12.08–13.14 ms`.
- **Optimal rule table (oracle):** (1) repeated prompt -> `cache`; (2) unseen `high` complexity with `bandwidth >= 500 kbps` and `quota > 0` -> `cloud_api`; (3) unseen non-cloud with `RAM >= 70%` or `CPU >= 70%` -> `offline_fallback`; (4) otherwise -> `local_model`.

| Scenario | Router Cost | Router Avg / p95 ms | Always-Cloud Cost | Always-Cloud Blocked | Always-Local Avg / p95 ms | Route Mix | Oracle Agreement |
|---|---:|---:|---:|---:|---:|---|---:|
| `normal` | `$0.0154` | `325.61 / 511.20` | `$0.0464` | `0/120` | `537.92 / 815.36` | `cache:30, cloud_api:30, local_model:60` | **`100.0%`** |
| `ram_pressure` | `$0.0154` | `143.70 / 498.16` | `$0.0464` | `0/120` | `860.67 / 1304.58` | `cache:30, cloud_api:30, offline_fallback:60` | **`100.0%`** |
| `bandwidth_drop` | `$0.0000` | `403.50 / 815.20` | `$0.0464` | `120/120` | `537.92 / 815.36` | `cache:30, local_model:90` | **`100.0%`** |
| `quota_exhausted` | `$0.0000` | `403.50 / 815.20` | `$0.0464` | `120/120` | `537.92 / 815.36` | `cache:30, local_model:90` | **`100.0%`** |
| `offline` | `$0.0000` | `403.50 / 815.20` | `$0.0464` | `120/120` | `537.92 / 815.36` | `cache:30, local_model:90` | **`100.0%`** |

### Ring Buffer, 5s Incident Clips & Spoken WAV Audio Footprint
Measured directly in `tests/test_incident_clips_and_audio.py`:
- **Per-session 5s JPEG ring buffer (`480 px` max width, Q75):** `17` frames in RAM = **`373.8 KB`** (`0.37 MB` per active session).
- **Animated WebP incident clip (`3 s` before + `2 s` after = `17` distinct frames):** **`83.6 KB`** on disk (`data/incidents/*.webp`, instructor-only, purged by `scripts/purge_incidents.py` under `30`-day retention).
- **Spoken Answer WAV audio (`16 kHz` mono PCM16, `10.0 s` sample):** **`312.5 KB`** on disk (`data/incidents/*_ans.wav`, instructor-only, covered by the same `30`-day purge).

### Communication Confidence Heuristic (`0–10`, Unvalidated)
`communication_score(...)` now reports a separate `confidence` sub-score (`0.30 * hedge_score + 0.25 * filler_score + 0.20 * pause_score + 0.15 * pace_stability_score + 0.10 * acoustic_prob_score`) derived from hedging words (`maybe`, `i think`, `i guess`, etc.), filler ratio, STT pauses (`>= 1.5 s`), Whisper segment `wpm_cv`, and word probabilities. Explicitly labelled **"Heuristic sub-score only; not validated."**

### Honest Evaluation Limits
- **No external evaluation harness was provided:** All `/api/v1` contract tests, end-to-end flows, and load benchmarks were authored and executed locally.
- **Simulated PS1 environment:** Bandwidth, API quota, and `cloud_api` pricing/latency are simulated via `data/router_sim_config.json` and `scripts/simulate_conditions.py` without real paid APIs.
- **Small self-recorded biometric/malpractice sample sizes:** False-rejection and false-positive rates were measured only on our own small self-recorded sets (`tests/assets/identity/`: `2` same-person + `1` impostor photo; `17` proctoring clips + `8` normal clips across `data/calibration` [`v1`: `5+3`], `calibration_v2` [`v2`: `5+3`], and `calibration_v3` [`v3`: `7+2`]), yielding `0` false alarms on those `8` normal clips and `14/17` proctoring detections (`book` / `book_open` missed).
- **No human-grade correlation study:** Subject-scoring agreement against human faculty grading was **not measured** (tested on `16` synthetic cases + `6` `wrong_kw` traps on `DBMS-01` and `DBMS-02`).
