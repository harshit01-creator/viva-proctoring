"""Concept-based answer scorer (MiniLM + alt_phrases + Ollama judge) and communication scorer."""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import ollama
from pydantic import BaseModel, Field

from app import router

logger = logging.getLogger(__name__)

DEFAULT_QUESTION_BANK_PATH = Path("data/question_bank.json")
DEFAULT_SCORER_CONFIG_PATH = Path("data/scorer_config.json")


class ScorerConfig(BaseModel):
    """Configurable thresholds and model settings for answer scoring."""

    minilm_model_name: str = Field(default="all-MiniLM-L6-v2")
    covered_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    borderline_min_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    fallback_borderline_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    ollama_model: str = Field(default="qwen2.5:3b")
    ollama_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    ollama_timeout_seconds: float = Field(default=15.0, gt=0.0)
    filler_words: list[str] = Field(
        default_factory=lambda: ["um", "uh", "like", "you know", "basically", "actually"]
    )


_model_lock = threading.Lock()
_minilm_cache: dict[str, Any] = {}

_lt_lock = threading.Lock()
_lt_instance: Any = None
_lt_init_failed = False


def load_scorer_config(config_path: Path = DEFAULT_SCORER_CONFIG_PATH) -> ScorerConfig:
    """Load scorer configuration from JSON or fall back to defaults."""
    if not config_path.exists():
        return ScorerConfig()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return ScorerConfig.model_validate(raw)


def load_question_bank(path: Path = DEFAULT_QUESTION_BANK_PATH) -> list[dict[str, Any]]:
    """Load all questions from the JSON question bank."""
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def get_question_by_id(
    question_id: str,
    path: Path = DEFAULT_QUESTION_BANK_PATH,
) -> dict[str, Any] | None:
    """Look up a single question dictionary by q_id."""
    for item in load_question_bank(path):
        if item.get("q_id") == question_id:
            return item
    return None


def _get_minilm_model(model_name: str) -> Any:
    """Lazily load and cache the local SentenceTransformer model on CPU."""
    with _model_lock:
        if model_name not in _minilm_cache:
            from sentence_transformers import SentenceTransformer

            _minilm_cache[model_name] = SentenceTransformer(model_name, device="cpu")
        return _minilm_cache[model_name]


def _get_language_tool() -> Any | None:
    """Lazily initialize offline LanguageTool if Java is available on the host."""
    global _lt_instance, _lt_init_failed
    with _lt_lock:
        if _lt_instance is not None:
            return _lt_instance
        if _lt_init_failed:
            return None
        try:
            import language_tool_python

            _lt_instance = language_tool_python.LanguageTool("en-US")
            return _lt_instance
        except Exception:
            _lt_init_failed = True
            return None


def _split_sentences(transcript: str) -> list[str]:
    """Split a student transcript into non-empty sentence fragments."""
    parts = [part.strip() for part in re.split(r"[.!?\n]+", transcript) if part.strip()]
    if parts:
        return parts
    stripped = transcript.strip()
    return [stripped] if stripped else []


def _match_keywords(transcript_lower: str, keywords: list[str]) -> bool:
    """Check case-insensitive word-boundary keyword presence in transcript."""
    for keyword in keywords:
        pattern = rf"\b{re.escape(keyword.lower().strip())}\b"
        if re.search(pattern, transcript_lower):
            return True
    return False


def _encode_normalized(model: Any, texts: list[str]) -> np.ndarray:
    """Encode texts with MiniLM and L2-normalize vectors for cosine similarity."""
    vectors = np.asarray(model.encode(texts, convert_to_numpy=True), dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return vectors / norms


def _snapshot_router_load() -> tuple[float, float]:
    """Capture the latest router RAM and CPU percentages used for the decision."""
    with router.default_router._history_lock:
        if router.default_router._history:
            latest = router.default_router._history[-1]
            return float(latest["ram_percent"]), float(latest["cpu_percent"])
    metrics = router.default_router.collect_metrics()
    return float(metrics["ram_percent"]), float(metrics["cpu_percent"])


def _judge_borderline_with_ollama(
    transcript: str,
    concept_text: str,
    config: ScorerConfig,
) -> tuple[bool, str]:
    """Ask local Ollama qwen2.5:3b (temperature 0) whether a borderline concept is covered."""
    prompt = (
        "You are grading a technical viva answer strictly.\n"
        f'Concept required: "{concept_text}"\n'
        f'Student transcript: "{transcript}"\n'
        'Reply ONLY with JSON matching {"covered": boolean, "evidence": "<short phrase>"}.'
    )
    client = ollama.Client(timeout=config.ollama_timeout_seconds)
    response = client.chat(
        model=config.ollama_model,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": config.ollama_temperature},
    )
    content = response["message"]["content"]
    parsed = json.loads(content)
    if "covered" not in parsed or not isinstance(parsed["covered"], bool):
        raise ValueError("Ollama JSON response missing boolean 'covered' field.")
    evidence = str(parsed.get("evidence", ""))
    return parsed["covered"], evidence


def _resolve_borderline(
    transcript: str,
    concept_text: str,
    similarity: float,
    config: ScorerConfig,
) -> tuple[bool, str, str | None]:
    """Resolve borderline concept via Adaptive Resource Router and optional Ollama judge."""
    decision = router.route_request("llm_judge")
    routed_to = decision["routed_to"]
    ram, cpu = _snapshot_router_load()

    if routed_to == "full_llm":
        try:
            covered, evidence = _judge_borderline_with_ollama(transcript, concept_text, config)
            logger.info(
                "Borderline concept judged via Ollama '%s' (RAM=%.1f%%, CPU=%.1f%%, covered=%s)",
                config.ollama_model,
                ram,
                cpu,
                covered,
            )
            return covered, "ollama_llm", evidence
        except Exception as exc:
            logger.warning(
                "Ollama unreachable/failed; forced similarity fallback (RAM=%.1f%%, CPU=%.1f%%): %s",
                ram,
                cpu,
                exc,
            )
            return (
                similarity >= config.fallback_borderline_threshold,
                f"fallback_ollama_unreachable(ram={ram:.1f}%,cpu={cpu:.1f}%)",
                f"ollama_error: {exc}",
            )

    logger.info(
        "Router forced '%s' fallback (RAM=%.1f%%, CPU=%.1f%%): %s",
        routed_to,
        ram,
        cpu,
        decision.get("reasoning", ""),
    )
    return (
        similarity >= config.fallback_borderline_threshold,
        f"fallback_router_{routed_to}(ram={ram:.1f}%,cpu={cpu:.1f}%)",
        None,
    )


def score_answer(
    transcript: str,
    question: dict[str, Any],
    config: ScorerConfig | None = None,
) -> dict[str, Any]:
    """Score a student answer against a question's concepts across 3 verification layers."""
    cfg = config or load_scorer_config()
    concepts = question.get("concepts", [])
    max_marks = float(question.get("max_marks", 0))
    cleaned = transcript.strip()

    if not cleaned:
        return {
            "subject_score": 0.0,
            "max_marks": max_marks,
            "concepts": [
                {
                    "id": str(concept["id"]),
                    "covered": False,
                    "via": "empty",
                    "similarity": 0.0,
                    "evidence": None,
                }
                for concept in concepts
            ],
        }

    transcript_lower = cleaned.lower()
    sentences = _split_sentences(cleaned)
    sentence_vecs: np.ndarray | None = None
    model: Any = None

    results: list[dict[str, Any]] = []
    earned_marks = 0.0

    for concept in concepts:
        concept_id = str(concept["id"])
        concept_text = str(concept["text"])
        alt_phrases = [str(p).strip() for p in concept.get("alt_phrases", []) if str(p).strip()]
        concept_marks = float(concept.get("marks", 0))
        keywords = [str(kw) for kw in concept.get("keywords", [])]

        # Layer 1: fast deterministic keyword check.
        if _match_keywords(transcript_lower, keywords):
            results.append(
                {
                    "id": concept_id,
                    "covered": True,
                    "via": "keyword",
                    "similarity": 1.0,
                    "evidence": None,
                }
            )
            earned_marks += concept_marks
            continue

        # Layer 2: MiniLM similarity against concept text AND all alt_phrases (take max).
        if model is None:
            model = _get_minilm_model(cfg.minilm_model_name)
        if sentence_vecs is None:
            sentence_vecs = _encode_normalized(model, sentences)

        targets = [concept_text, *alt_phrases]
        target_vecs = _encode_normalized(model, targets)
        raw_sim = float(np.max(sentence_vecs @ target_vecs.T))
        similarity = round(max(0.0, min(1.0, raw_sim)), 4)

        evidence: str | None = None
        if similarity >= cfg.covered_threshold:
            covered = True
            via = "minilm"
        elif similarity < cfg.borderline_min_threshold:
            covered = False
            via = "missed"
        else:
            # Layer 3: borderline (0.40 - 0.60) routed via Adaptive Resource Router.
            covered, via, evidence = _resolve_borderline(cleaned, concept_text, similarity, cfg)

        if covered:
            earned_marks += concept_marks

        results.append(
            {
                "id": concept_id,
                "covered": covered,
                "via": via,
                "similarity": similarity,
                "evidence": evidence,
            }
        )

    subject_score = round(min(earned_marks, max_marks), 2)
    return {
        "subject_score": subject_score,
        "max_marks": max_marks,
        "concepts": results,
    }


def _find_fillers(transcript_lower: str, filler_words: list[str]) -> list[str]:
    """Return ordered list of filler word/phrase occurrences in the transcript."""
    if not filler_words:
        return []
    escaped = sorted((re.escape(fw.lower()) for fw in filler_words), key=len, reverse=True)
    pattern = re.compile(rf"\b(?:{'|'.join(escaped)})\b")
    return pattern.findall(transcript_lower)


def _count_grammar_errors_fallback(transcript: str) -> int:
    """Rule-based fallback grammar check used if Java/LanguageTool fails to start.

    Checks:
    1. Repeated adjacent words (e.g., "the the").
    2. Missing capital letter at the start of a sentence.
    3. Very short sentence fragments (< 3 words).
    """
    errors = 0
    errors += len(re.findall(r"\b([a-z]+)\s+\1\b", transcript.lower()))

    sentences = _split_sentences(transcript)
    for sentence in sentences:
        alpha_match = re.search(r"[A-Za-z]", sentence)
        if alpha_match and alpha_match.group(0).islower():
            errors += 1
        words = re.findall(r"[A-Za-z0-9']+", sentence)
        if 0 < len(words) < 3:
            errors += 1
    return errors


def _count_grammar_errors(transcript: str) -> int:
    """Check grammar offline via language_tool_python, falling back safely if Java is absent."""
    tool = _get_language_tool()
    if tool is not None:
        try:
            return len(tool.check(transcript))
        except Exception:
            pass
    return _count_grammar_errors_fallback(transcript)


def _compute_pace_score(words_per_minute: float) -> float:
    """Score speaking pace on 0-10 where 110-160 WPM is ideal for technical vivas."""
    if words_per_minute <= 0.0:
        return 0.0
    if 110.0 <= words_per_minute <= 160.0:
        return 10.0
    if words_per_minute < 110.0:
        return max(0.0, 10.0 * (words_per_minute - 30.0) / 80.0)
    return max(0.0, 10.0 * (240.0 - words_per_minute) / 80.0)


def communication_score(
    transcript: str,
    duration_seconds: float,
    config: ScorerConfig | None = None,
) -> dict[str, Any]:
    """Compute offline communication score and speech-delivery metrics.

    Formula (all sub-scores normalized to 0..10):
    1. words_per_minute = (word_count / duration_seconds) * 60
    2. pace_score (0..10): 10.0 inside ideal viva band [110, 160] WPM, decaying
       linearly to 0.0 at <=30 WPM or >=240 WPM.
    3. filler_score (0..10): 10.0 * max(0, 1 - (filler_count / word_count) / 0.15),
       penalizing filler density up to 15% of spoken words.
    4. grammar_score (0..10): 10.0 * max(0, 1 - (grammar_errors / word_count) / 0.20),
       using offline LanguageTool error count (with local heuristic fallback).
    5. fluency (0.0..1.0): 0.5 * (pace_score / 10) + 0.5 * (filler_score / 10).
    6. score_out_of_10 = 0.45 * grammar_score + 0.35 * filler_score + 0.20 * pace_score.
    """
    cfg = config or load_scorer_config()
    cleaned = transcript.strip()
    tokens = re.findall(r"[A-Za-z0-9']+", cleaned)
    word_count = len(tokens)

    if word_count == 0 or duration_seconds <= 0.0:
        return {
            "score_out_of_10": 0.0,
            "fluency": 0.0,
            "grammar_errors": 0,
            "words_per_minute": 0.0,
            "filler_count": 0,
            "fillers_found": [],
        }

    wpm = round((word_count / duration_seconds) * 60.0, 2)
    fillers_found = _find_fillers(cleaned.lower(), cfg.filler_words)
    filler_count = len(fillers_found)
    grammar_errors = _count_grammar_errors(cleaned)

    pace_score = _compute_pace_score(wpm)
    filler_ratio = filler_count / word_count
    filler_score = max(0.0, 10.0 * (1.0 - filler_ratio / 0.15))
    error_ratio = grammar_errors / word_count
    grammar_score = max(0.0, 10.0 * (1.0 - error_ratio / 0.20))

    fluency = round(0.5 * (pace_score / 10.0) + 0.5 * (filler_score / 10.0), 3)
    total = round(
        max(0.0, min(10.0, 0.45 * grammar_score + 0.35 * filler_score + 0.20 * pace_score)),
        2,
    )

    return {
        "score_out_of_10": total,
        "fluency": fluency,
        "grammar_errors": grammar_errors,
        "words_per_minute": wpm,
        "filler_count": filler_count,
        "fillers_found": fillers_found,
    }
