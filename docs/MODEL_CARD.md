# Model Card — Offline Viva Proctoring System

All models run **100% locally on CPU** with zero external paid or cloud AI APIs.

| Model | Module | Purpose | Approx. Disk / Artifact Size | Licence | CPU / RAM Profile | Key Limitations |
|---|---|---|---|---|---|---|
| **InsightFace `buffalo_s`** | `app/identity.py` | Face detection + 512-d face embedding (`ONNXRuntime` CPU) for candidate identity verification | ~125 MB (`buffalo_s.zip` extracted) | Non-commercial research / InsightFace model terms (code: MIT) | ~180–250 MB RAM; fast single-frame verification | Vulnerable to 2D photo/screen presentation attacks without active liveness checks; fails on extreme occlusion/darkness |
| **YOLOv8n (`yolov8n.pt`)** | `app/monitor.py` | Real-time object detection (`cell phone`, `laptop`, `book`) at `imgsz=480`, `conf=0.45` | 6.2 MB (`6,549,796` bytes) | AGPL-3.0 (Ultralytics) | ~150 MB RAM; combined with MediaPipe averages ~54 ms/frame | Limited to COCO classes; does not detect small earbuds, smartwatches, or off-camera notes |
| **MediaPipe `FaceLandmarker`** | `app/monitor.py` | Multi-face detection (`multiple_faces`), face absence (`no_face > 3s`), and 3D head-pose yaw (`gaze_away > 3s`) | 3.6 MB (`3,758,596` bytes) | Apache-2.0 | ~40–60 MB RAM (TFLite XNNPACK CPU delegate) | Eye-only glances without head rotation (>25° yaw) may not trigger `gaze_away`; side profiles can miss landmarks |
| **`faster-whisper` (`base`, `int8`)** | `app/stt.py` | Offline English speech-to-text transcription (`.webm`, `.wav`, `.mp3` via `PyAV` + `CTranslate2`) | ~145 MB (INT8 weights) | MIT (`faster-whisper` / Whisper) | ~200–300 MB RAM; ~0.72–1.02s for a 5.6s WAV clip | English only (`language="en"`); background noise or heavy domain jargon can introduce transcription errors |
| **`all-MiniLM-L6-v2`** | `app/scorer.py` | Sentence-to-concept & `alt_phrases` cosine similarity (`384`-d embeddings) | ~90 MB (`sentence-transformers`) | Apache-2.0 | ~150–200 MB RAM; ~65–79 ms per `score_answer` without LLM | Bi-encoder cosine similarity cannot reliably detect logical negation or antonym inversion on its own |
| **Ollama `qwen2.5:3b` (`Q4_K_M`)** | `app/scorer.py` | Strict JSON judge (`temperature=0`) for semantic borderline (`0.40–0.60`) and negated/low-similarity keyword candidates | 1.9 GB (`1,929,912,432` bytes) | Apache-2.0 (Qwen 2.5 3B) | ~2.2–2.8 GB RAM inside Ollama daemon; ~465–515 ms total per `score_answer` call | Small 3B model can be overly strict on terse fragments; bypassed cleanly via `router.py` when host RAM/CPU is high |

## Combined Process Footprint
- **Single Python API process (all vision + speech + MiniLM models loaded):** `1,028.7 MB` RSS measured via `psutil.Process().memory_info().rss`.
- **Total runtime with host Ollama (`qwen2.5:3b`):** ~3.3–3.8 GB combined RAM, fitting within an `8 GB` CPU-only constraint (with `router.py` automatically throttling `qwen2.5:3b` calls above `70%` host RAM/CPU).
