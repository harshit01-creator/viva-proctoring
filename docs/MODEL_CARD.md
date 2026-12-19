# Model Card — Offline Viva Proctoring System

All models run **100% locally on CPU** with zero external paid or cloud AI APIs.

| Model | Module | Purpose | Approx. Disk / Artifact Size | Licence | CPU / RAM Profile | Key Limitations |
|---|---|---|---|---|---|---|
| **InsightFace `buffalo_s` (ArcFace + SCRFD)** | `app/identity.py`, `app/monitor.py` | Face detection (`det_model` SCRFD: `det_size=(320, 320)`, `det_thresh=0.50` for identity; secondary `det_size=(640, 640)`, `det_thresh=0.35` fallback when MediaPipe sees `<= 1` face) + 512-d embedding (`ONNXRuntime` CPU) for candidate identity verification | ~125 MB (`buffalo_s.zip` extracted) | Non-commercial research / InsightFace model terms (code: MIT) | ~180–250 MB RAM; ~3.5 ms (320) / ~25–35 ms (640 secondary) | Vulnerable to 2D photo/screen presentation attacks without active liveness checks; fails on extreme occlusion/darkness |
| **YOLOv8s (`yolov8s.pt`)** | `app/monitor.py` | Real-time object detection (`cell phone=0.30`, `laptop=0.35`, `book=0.25`) at `imgsz=640`, `consec=2` (grouped under `unauthorized_object` in reports) | 21.5 MB (`22,588,772` bytes) | AGPL-3.0 (Ultralytics) | ~230 MB RAM; combined with MediaPipe + SCRFD averages **`128.55–134.41 ms`/frame** on `v1`/`v2` calibration clips | Book detection with COCO is unreliable (closed/partial notebooks missed or mislabeled); hidden devices and earbuds are not detected |
| **MediaPipe `FaceLandmarker` (+ SCRFD fallback)** | `app/monitor.py` | Multi-face detection (`IoU > 0.50` / `IoMin > 0.65` duplicate-box deduplication + SCRFD `(640, 0.35)` secondary pass, `confirm=2`), face absence (`no_face > 3s`), and 3D head-pose yaw (`gaze_away > 15°` for `> 3s`) | 3.6 MB (`3,758,596` bytes) | Apache-2.0 | ~40–60 MB RAM (TFLite XNNPACK CPU delegate) | Eye-only glances without head rotation (`> 15°` yaw) may not trigger `gaze_away`; side profiles rely on SCRFD 5-keypoint yaw fallback |
| **`faster-whisper` (`base` / `small`, `int8`)** | `app/stt.py` | Offline English speech-to-text transcription (`.webm`, `.wav`, `.mp3` via `PyAV` + `CTranslate2`) | ~145 MB (`base`) / ~480 MB (`small`) INT8 weights | MIT (`faster-whisper` / Whisper) | ~200–350 MB RAM; ~0.72–1.40 s (`base`) for a 5.6 s WAV clip | English only (`language="en"`); background noise or heavy domain jargon can introduce transcription errors |
| **`all-MiniLM-L6-v2`** | `app/scorer.py` | Sentence-to-concept & `alt_phrases` cosine similarity (`384`-d embeddings) | ~90 MB (`sentence-transformers`) | Apache-2.0 | ~150–200 MB RAM; ~65–79 ms per `score_answer` without LLM | Bi-encoder cosine similarity cannot reliably detect logical negation or antonym inversion on its own |
| **Ollama `qwen2.5:3b` (`Q4_K_M`)** | `app/scorer.py` | Strict JSON judge (`temperature=0`, batched `<= 4` concepts/call) for semantic borderline (`0.40–0.60`) and negated/low-similarity keyword candidates | 1.9 GB (`1,929,912,432` bytes) | Apache-2.0 (Qwen 2.5 3B) | `2.05 GB` CPU-only RSS (`llama-server.exe` + `ollama.exe`) | Small 3B model can be overly strict on terse fragments; bypassed cleanly via `router.py` when host RAM/CPU is high |

## Combined Process Footprint (`YOLOv8s` + CPU-Only Ollama)
- **Single Python API process (all vision + `YOLOv8s` + `buffalo_s` + speech + MiniLM + LanguageTool JVM loaded):** **`1,823.7 MB` (`1.78 GB`)** RSS measured via `psutil`.
- **Total CPU-only runtime with host Ollama (`qwen2.5:3b`, `100% CPU`):** **`3,920.6 MB` (`3.83 GB`)** (`1,823.7 MB` API + `2,096.9 MB` Ollama), well within the **`8 GB`** limit (with `router.py` throttling `qwen2.5:3b` calls above `70%` host RAM/CPU).

## Known Limitations
- Closed notebooks and hidden or partly hidden devices may be mislabeled or missed; small wireless earbuds are not detected.
