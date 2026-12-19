"""Instructor-only heuristic indicator for possible copied or AI-read viva answers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import threading
from typing import Any

import numpy as np
import ollama

from app.scorer import _get_minilm_model, _split_sentences, load_scorer_config

INDICATOR_DISCLAIMER = (
    "Experimental, not validated. Indicator only, not proof. "
    "Students who memorised a source may match."
)
DEFAULT_MODEL_ANSWERS_CACHE_PATH = Path("data/model_answers_cache.json")

_cache_lock = threading.Lock()
_model_answer_memory: dict[str, str] = {}


def _normalize_words(text: str) -> list[str]:
    """Extract lowercase alphanumeric word tokens."""
    return re.findall(r"[a-z0-9']+", text.lower())


def _load_disk_cache(cache_path: Path = DEFAULT_MODEL_ANSWERS_CACHE_PATH) -> dict[str, str]:
    """Load persisted qwen2.5:3b reference model answers from disk if present."""
    if not cache_path.is_file():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _save_disk_cache(data: dict[str, str], cache_path: Path = DEFAULT_MODEL_ANSWERS_CACHE_PATH) -> None:
    """Persist cached model answers cleanly."""
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


def reset_model_answer_cache() -> None:
    """Clear in-memory cached model answers (for unit tests)."""
    with _cache_lock:
        _model_answer_memory.clear()


def has_cached_model_answer(
    question_id: str,
    cache_path: Path = DEFAULT_MODEL_ANSWERS_CACHE_PATH,
) -> bool:
    """Return True when a generated model answer is already cached in RAM or disk."""
    with _cache_lock:
        if question_id in _model_answer_memory:
            return True
        disk = _load_disk_cache(cache_path)
        if question_id in disk:
            _model_answer_memory.update(disk)
            return True
        return False


def get_or_generate_model_answer(
    question: dict[str, Any],
    allow_live_ollama: bool = True,
    cache_path: Path = DEFAULT_MODEL_ANSWERS_CACHE_PATH,
) -> tuple[str, bool]:
    """Return a locally generated qwen2.5:3b model answer (temperature=0, cached per question).

    Returns (model_answer_text, from_llm). Falls back to concatenated reference concepts when
    Ollama is unavailable or disabled.
    """
    q_id = str(question.get("q_id") or "")
    ref_fallback = ". ".join(str(c.get("text", "")).strip() for c in question.get("concepts", []) if c.get("text"))

    with _cache_lock:
        if q_id in _model_answer_memory:
            return _model_answer_memory[q_id], True
        disk = _load_disk_cache(cache_path)
        if q_id in disk and disk[q_id].strip():
            _model_answer_memory[q_id] = disk[q_id]
            return disk[q_id], True

    if not allow_live_ollama:
        return ref_fallback, False

    cfg = load_scorer_config()
    prompt = (
        f"Question: {question.get('question', '')}\n"
        f"Key points: {ref_fallback}\n"
        "Write one concise, fluent 50-word spoken model answer explaining all key points clearly."
    )
    try:
        ollama_host = os.environ.get("OLLAMA_HOST", "").strip() or None
        client = ollama.Client(host=ollama_host, timeout=min(cfg.ollama_timeout_seconds, 12.0))
        resp = client.chat(
            model=cfg.ollama_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.0},
        )
        text = str(resp["message"]["content"]).strip()
        if text:
            with _cache_lock:
                _model_answer_memory[q_id] = text
                merged = _load_disk_cache(cache_path)
                merged[q_id] = text
                _save_disk_cache(merged, cache_path)
            return text, True
    except Exception:
        pass

    return ref_fallback, False


def _longest_verbatim_overlap(transcript: str, references: list[str]) -> tuple[int, str]:
    """Find longest contiguous matching word n-gram between transcript and reference texts."""
    t_words = _normalize_words(transcript)
    if len(t_words) < 4:
        return 0, ""

    best_len = 0
    best_phrase = ""
    for ref in references:
        r_words = _normalize_words(ref)
        if not r_words:
            continue
        # Dynamic programming longest common contiguous substring on word tokens.
        dp = [0] * (len(r_words) + 1)
        for i, tw in enumerate(t_words):
            next_dp = [0] * (len(r_words) + 1)
            for j, rw in enumerate(r_words):
                if tw == rw:
                    length = dp[j] + 1
                    next_dp[j + 1] = length
                    if length > best_len:
                        best_len = length
                        best_phrase = " ".join(t_words[i - length + 1 : i + 1])
            dp = next_dp
    return best_len, best_phrase


def _cosine_similarity(text_a: str, text_b: str, model_name: str) -> float:
    """Compute MiniLM cosine similarity between two texts."""
    if not text_a.strip() or not text_b.strip():
        return 0.0
    model = _get_minilm_model(model_name)
    emb = model.encode([text_a, text_b], normalize_embeddings=True)
    sim = float(np.dot(emb[0], emb[1]))
    return round(max(0.0, min(1.0, sim)), 4)


def evaluate_copied_indicator(
    transcript: str,
    question: dict[str, Any],
    comm_result: dict[str, Any] | None = None,
    speech_timing: dict[str, Any] | None = None,
    allow_live_ollama: bool = True,
    cache_path: Path = DEFAULT_MODEL_ANSWERS_CACHE_PATH,
) -> dict[str, Any]:
    """Compute instructor-only copied/AI-read answer likelihood (low / medium / high + evidence).

    Never modifies subject marks, risk classification, or violation termination.
    """
    cleaned = transcript.strip()
    if not cleaned:
        return {
            "level": "low",
            "evidence": [],
            "disclaimer": INDICATOR_DISCLAIMER,
            "signals": {
                "sim_concepts": 0.0,
                "sim_model_answer": 0.0,
                "max_verbatim_words": 0,
                "matched_phrase": "",
                "word_count": 0,
                "filler_count": 0,
                "grammar_errors": 0,
                "words_per_minute": 0.0,
                "wpm_cv": None,
                "leading_pause_seconds": 0.0,
                "avg_sentence_words": 0.0,
            },
        }

    cfg = load_scorer_config()
    concepts_meta = question.get("concepts", [])
    concept_texts = [str(c.get("text", "")).strip() for c in concepts_meta if c.get("text")]
    ref_concepts_text = ". ".join(concept_texts)
    model_answer_text, used_llm_ref = get_or_generate_model_answer(
        question,
        allow_live_ollama=allow_live_ollama,
        cache_path=cache_path,
    )

    sim_concepts = _cosine_similarity(cleaned, ref_concepts_text, cfg.minilm_model_name)
    sim_model = (
        _cosine_similarity(cleaned, model_answer_text, cfg.minilm_model_name)
        if model_answer_text and model_answer_text != ref_concepts_text
        else sim_concepts
    )

    refs_for_overlap = concept_texts + ([ref_concepts_text] if ref_concepts_text else [])
    if model_answer_text:
        refs_for_overlap.append(model_answer_text)
    max_verbatim_words, matched_phrase = _longest_verbatim_overlap(cleaned, refs_for_overlap)

    words = _normalize_words(cleaned)
    word_count = len(words)
    sentences = _split_sentences(cleaned)
    sentence_word_counts = [len(_normalize_words(s)) for s in sentences if _normalize_words(s)]
    avg_sentence_words = (
        round(sum(sentence_word_counts) / len(sentence_word_counts), 2)
        if sentence_word_counts
        else float(word_count)
    )

    filler_count = int((comm_result or {}).get("filler_count", 0))
    grammar_errors = int((comm_result or {}).get("grammar_errors", 0))
    wpm = float((comm_result or {}).get("words_per_minute", 0.0))
    timing = speech_timing or {}
    leading_pause = float(timing.get("leading_pause_seconds") or 0.0)
    segment_count = int(timing.get("segment_count") or 0)
    wpm_cv = timing.get("wpm_cv")

    score_pts = 0
    evidence: list[str] = []

    # (a) Reference & model-answer semantic similarity
    best_sim = max(sim_concepts, sim_model)
    if best_sim >= 0.78:
        score_pts += 2
        evidence.append(
            f"High semantic similarity to reference/model answer (concepts={sim_concepts:.2f}, model={sim_model:.2f})"
        )
    elif best_sim >= 0.65:
        score_pts += 1
        evidence.append(
            f"Moderate semantic alignment with reference/model answer (concepts={sim_concepts:.2f}, model={sim_model:.2f})"
        )

    # (b) Long verbatim phrase overlap
    if max_verbatim_words >= 7:
        score_pts += 2
        evidence.append(f"Long verbatim overlap ({max_verbatim_words} words: '{matched_phrase}')")
    elif max_verbatim_words >= 5:
        score_pts += 1
        evidence.append(f"Verbatim phrase overlap ({max_verbatim_words} words: '{matched_phrase}')")

    # (c) Speech & phrasing signals
    if word_count >= 30 and filler_count == 0:
        score_pts += 1
        evidence.append(f"No filler words over extended answer ({word_count} words)")

    if segment_count >= 2 and wpm_cv is not None and wpm_cv <= 0.18 and word_count >= 25:
        score_pts += 1
        evidence.append(f"Very even speaking pace across segments (WPM CV={wpm_cv:.2f})")
    elif segment_count == 0 and word_count >= 35 and 115.0 <= wpm <= 165.0:
        score_pts += 1
        evidence.append(f"Steady read-aloud pacing ({wpm:.1f} WPM across {word_count} words)")

    if (len(sentence_word_counts) >= 2 and avg_sentence_words >= 14.0 and grammar_errors <= 1) or (
        word_count >= 20 and grammar_errors == 0 and avg_sentence_words >= 16.0
    ):
        score_pts += 1
        evidence.append(
            f"Long fully formed sentences (avg {avg_sentence_words:.1f} words/sentence, {grammar_errors} grammar issues)"
        )

    if leading_pause >= 2.0:
        score_pts += 1
        evidence.append(f"Unusual initial pause before speaking ({leading_pause:.2f}s)")

    if score_pts >= 4:
        level = "high"
    elif score_pts >= 2:
        level = "medium"
    else:
        level = "low"

    return {
        "level": level,
        "evidence": evidence,
        "disclaimer": INDICATOR_DISCLAIMER,
        "signals": {
            "sim_concepts": sim_concepts,
            "sim_model_answer": sim_model,
            "used_llm_model_answer": used_llm_ref,
            "max_verbatim_words": max_verbatim_words,
            "matched_phrase": matched_phrase,
            "word_count": word_count,
            "filler_count": filler_count,
            "grammar_errors": grammar_errors,
            "words_per_minute": wpm,
            "wpm_cv": wpm_cv,
            "leading_pause_seconds": leading_pause,
            "avg_sentence_words": avg_sentence_words,
        },
    }
