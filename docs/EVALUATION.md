# Evaluation Report — Offline Viva Proctoring System

All metrics below are taken directly from actual test and benchmark executions on Windows 11 (`Python 3.11.9`, CPU-only, `16.79 GB` host RAM, local Ollama `qwen2.5:3b`).

## 1. Automated Test Suite Summary
- **Command:** `python -m pytest -v -s`
- **Result:** **43 passed, 0 failed** in `46.98s` across 8 test suites (`test_api.py`, `test_dashboard.py`, `test_flow.py`, `test_identity.py`, `test_monitor.py`, `test_report.py`, `test_router.py`, `test_scorer.py`, `test_stt.py`).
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
  - **Without LLM judge:** `79.10 ms` (observed `65.51–79.10 ms` across runs)
  - **With live `qwen2.5:3b` LLM judge:** `514.71 ms` (observed `465.74–514.71 ms` across runs)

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

## 4. Live Monitor & STT Latency
- **Monitor (`YOLOv8n` `imgsz=480` + `MediaPipe FaceLandmarker`):**
  - Dedicated 12-frame benchmark (`tests/assets/`): **avg `54.34 ms` | max `71.54 ms` | p95 `71.25 ms`** (well below the 2,000 ms flagging budget and supports 2–3 FPS easily).
  - Pytest 6-frame run: **avg `54.69 ms` | max `70.91 ms`**.
- **Speech-to-Text (`faster-whisper base`, `int8`, CPU):**
  - `5.6s` spoken sample (`tests/assets/sample_answer.wav`): **`1,018.59 ms`** in full test suite (`720.23 ms` standalone), producing exact transcript `"normalization reduces data redundancy and organizes data into related tables"`.

## 5. Adaptive Resource Router (`psutil` Load Simulation & Live Behaviour)
Mocked load-simulation matrix (`tests/test_router.py`) verified 100% deterministic routing across all thresholds:

| Simulated RAM % | Simulated CPU % | Cache Hit? | Selected Route |
|---:|---:|---|---|
| 35.0% | 25.0% | No | `full_llm` |
| 69.9% | 69.9% | No | `full_llm` |
| 70.0% | 40.0% | No | `similarity_fallback` |
| 50.0% | 78.5% | No | `similarity_fallback` |
| 85.0% | 85.0% | No | `similarity_fallback` |
| 85.1% | 40.0% | No | `queue` |
| 55.0% | 91.0% | No | `queue` |
| 95.0% | 95.0% | Yes (LRU similarity ≥ 0.85) | `cache` |

During live pytest execution on the host (`RAM = 94.5%–96.3%` with background desktop apps + Ollama loaded), the router automatically protected system stability by routing borderline LLM calls to `fallback_router_queue` instead of overloading memory.

## 6. Whole-System Footprint (1 Active Session)
Measured with `psutil` immediately after running `verify_identity`, `process_frame_with_details` (`YOLOv8n` + `FaceLandmarker`), `transcribe` (`faster-whisper base`), and `score_answer` (`MiniLM`):
- **Python API Process RSS:** `1,028.7 MB`
- **Host RAM:** `91.3%` (`15.34 / 16.79 GB` including OS + desktop + Ollama)
- **Host CPU:** `17.8%`
- **Docker Container Build & `docker stats`:** Pending Docker Desktop daemon startup (`open //./pipe/docker_engine` unavailable during this run).
