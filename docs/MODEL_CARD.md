# Model Card — Offline Viva Proctoring System

All models run **100% locally on CPU** with zero external paid or cloud AI APIs.

| Model | Module | Purpose | Approx. Disk / Artifact Size | Licence | CPU / RAM Profile | Key Limitations |
|---|---|---|---|---|---|---|
| **InsightFace `buffalo_s` (ArcFace + SCRFD)** | `app/identity.py`, `app/monitor.py` | Face detection (`det_model` SCRFD: `det_size=(320, 320)`, `det_thresh=0.50` for identity; secondary `det_size=(640, 640)`, `det_thresh=0.35` fallback when MediaPipe sees `<= 1` face) + 512-d embedding (`ONNXRuntime` CPU) for candidate identity verification | ~125 MB (`buffalo_s.zip` extracted) | Non-commercial research / InsightFace model terms (code: MIT) | ~180–250 MB RAM; ~3.5 ms (320) / ~25–35 ms (640 secondary) | Vulnerable to 2D photo/screen presentation attacks without active liveness checks; fails on extreme occlusion/darkness |
| **YOLOv8s (`yolov8s.pt`)** | `app/monitor.py` | Parallel worker-thread object detection (`imgsz=640` full frame + conditional `lower_half_upscale_2x` when pass 1 finds no phone/remote `>= 0.15`; `cell phone=0.30`, `laptop=0.35`, `book=0.25`, `2-of-3` frame window) with face-overlap phone guard (`conf >= 0.60`, `h >= 0.35x` face height); grouped under `unauthorized_object` | 21.5 MB (`22,588,772` bytes) | AGPL-3.0 (Ultralytics) | ~230 MB RAM; combined with MediaPipe + SCRFD averages **`140.2–192.3 ms`/frame** across `v1`/`v2`/`v3` (`< 300 ms`) | Open printed books (`book_open` on `v3`, `book` on `v2`) may be missed by COCO pretraining (extra `YOLOWorld small` pass `yolov8s-worldv2.pt` tested and rejected after `0` flags on `book_open`/`notebook_open`); earbuds are not detected |
| **MediaPipe `FaceLandmarker` (+ SCRFD fallback)** | `app/monitor.py` | Multi-face detection (`IoU > 0.50` / `IoMin > 0.65` duplicate-box deduplication + SCRFD `(640, 0.35)` secondary pass, `confirm=2`), face absence (`no_face > 3s`), and 3D head-pose yaw (`3 s` neutral baseline subtraction + 5-frame median + `20° / 15°` hysteresis for `3 s` + downward-pitch guard) | 3.6 MB (`3,758,596` bytes) | Apache-2.0 | ~40–60 MB RAM (TFLite XNNPACK CPU delegate) | Eye-only glances without head rotation (`> 20°` yaw relative to baseline) may not trigger `gaze_away`; side profiles rely on SCRFD 5-keypoint yaw fallback |
| **`faster-whisper` (`base` / `small`, `int8`)** | `app/stt.py` | Offline English speech-to-text transcription (`.webm`, `.wav`, `.mp3` via `PyAV` + `CTranslate2`) | ~145 MB (`base`) / ~480 MB (`small`) INT8 weights | MIT (`faster-whisper` / Whisper) | ~200–350 MB RAM; ~0.72–1.40 s (`base`) for a 5.6 s WAV clip | English only (`language="en"`); background noise or heavy domain jargon can introduce transcription errors |
| **`all-MiniLM-L6-v2`** | `app/scorer.py` | Sentence-to-concept & `alt_phrases` cosine similarity (`384`-d embeddings) | ~90 MB (`sentence-transformers`) | Apache-2.0 | ~150–200 MB RAM; ~65–79 ms per `score_answer` without LLM | Bi-encoder cosine similarity cannot reliably detect logical negation or antonym inversion on its own |
| **Ollama `qwen2.5:3b` (`Q4_K_M`)** | `app/scorer.py` | Strict JSON judge (`temperature=0`, batched `<= 4` concepts/call) for semantic borderline (`0.40–0.60`) and negated/low-similarity keyword candidates | 1.9 GB (`1,929,912,432` bytes) | Apache-2.0 (Qwen 2.5 3B) | `2.05 GB` CPU-only RSS (`llama-server.exe` + `ollama.exe`) | Small 3B model can be overly strict on terse fragments; bypassed cleanly via `router.py` when host RAM/CPU is high |

- **Combined Process Footprint (`YOLOv8s` + CPU-Only Ollama):** **`1,823.7 MB` (`1.78 GB`)** API RSS + **`2,096.9 MB` (`2.05 GB`)** CPU-only Ollama = **`3,920.6 MB` (`3.83 GB`)** total (`< 8.00 GB`), plus **`373.8 KB`** RAM per active session for the `5 s` (`17`-frame) ring buffer and **`~83.6 KB` / `~312.5 KB`** disk per WebP clip / `10 s` answer WAV.

## Library & Component Licences (Copyleft Flags)

Every runtime Python library and local model weight used by the system is listed below; **copyleft and restricted weights are flagged explicitly**:

| Component / Library | Version | Licence | Flag / Commercial & Distribution Note |
|---|---|---|---|
| `fastapi` | `0.168.3` | `MIT` | Permissive |
| `uvicorn` | `0.58.0` | `BSD-3-Clause` | Permissive |
| `pydantic` | `2.14.4` | `MIT` | Permissive |
| `sqlalchemy` | `2.0.36` | `MIT` | Permissive |
| `psutil` | `7.2.2` | `BSD-3-Clause` | Permissive |
| `numpy` | `2.4.6` | `BSD-3-Clause / 0BSD / MIT` | Permissive |
| `opencv-python` | `5.1.0.95` | `Apache-2.0` | Permissive |
| `mediapipe` (+ `FaceLandmarker`) | `1.4.0` | `Apache-2.0` | Permissive |
| `onnxruntime` | `1.32.0` | `MIT` | Permissive |
| `faster-whisper` (+ `base`/`small`) | `1.2.1` | `MIT` | Permissive |
| `sentence-transformers` (+ `all-MiniLM-L6-v2`) | `3.4.1` | `Apache-2.0` | Permissive |
| `ollama` (client) / `qwen2.5:3b` | `0.6.5` | `MIT` / `Apache-2.0` | Permissive (Ollama binary/runtime: MIT; Qwen 2.5 3B: Apache-2.0) |
| `pillow` | `13.0.0` | `MIT-CMU` | Permissive |
| `pyyaml` | `6.0.5` | `MIT` | Permissive |
| `matplotlib` | `3.11.2` | `PSF` | Permissive |
| `httpx`, `pytest` | `0.29.0` / `9.2.0` | `BSD-3-Clause` / `MIT` | Permissive |
| **`ultralytics` (`YOLOv8s`)** | `8.4.247` | **`AGPL-3.0`** | **FLAGGED — STRONG NETWORK COPYLEFT:** Requires source disclosure under AGPL-3.0 when modified/distributed or offered over a network unless a commercial Ultralytics Enterprise licence is obtained. |
| **`language-tool-python` + LanguageTool JVM** | `3.4.0` | **`GPL-3.0-only` / `LGPL-2.1+`** | **FLAGGED — COPYLEFT:** Copyleft terms apply if bundled/redistributed (`scorer.py` automatically falls back to a permissive local regex/punctuation rule grammar checker if LanguageTool is omitted). |
| **`insightface` `buffalo_s` weights** | `2.2` | **Non-commercial research** (Python package code: `MIT`) | **FLAGGED — RESTRICTED WEIGHTS:** Pretrained `buffalo_s` model weights are restricted to non-commercial research use; commercial deployment requires training or licensing commercial weights. |

## Known Limitations
- Closed notebooks, open printed books (`book_open`), and hidden or partly hidden devices may be mislabeled or missed; an extra open-vocabulary `YOLO-World small` (`yolov8s-worldv2.pt`) pass was benchmarked on `v1`/`v2`/`v3` (`252–319 ms`/frame) and **not adopted** because `book_open` and `notebook_open` scored `0` flags. Small wireless earbuds are not detected. Extreme hand-on-cheek gestures without an object are suppressed up to `conf < 0.60` near the face region.
- **Small evaluation datasets & human-grade gap:** No external evaluation harness was provided. Identity and malpractice false-rejection / false-positive numbers were measured only on our own small self-recorded sets (`2` same-person + `1` impostor photo; `17` proctoring + `8` normal clips across `v1+v2+v3`), and subject-scoring agreement with human grades was **not measured**.
- **Simulated PS1 conditions:** `/api/v1/route` (`cloud_api`) and `/api/v1/resource-status` simulate bandwidth, API quota, and cloud pricing/latency from `data/router_sim_config.json` with zero real external network or paid API calls.
- Browser-integrity checks lock fullscreen, shortcuts, and copy/paste within the active tab and alert via Web Audio beep, detecting and flagging departures, but cannot prevent OS-level shortcuts (`Alt+Tab`/Win key), secondary external devices, or virtual machines.
- Both instructor-only `copied_indicator` and communication `confidence` (`0–10`, hedging/fillers/pauses/pace variance/Whisper probabilities) are **unvalidated heuristics** — `confidence` does not alter `score_out_of_10`, and `copied_indicator` never alters marks, risk classification, or termination.
