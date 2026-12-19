"""Concept-based answer scorer (keyword-candidate + MiniLM + Ollama judge) and comm scorer."""

from __future__ import annotations

import json
import logging
import os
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
    keyword_min_similarity: float = Field(default=0.45, ge=0.0, le=1.0)
    negation_window_words: int = Field(default=6, ge=1)
    negation_patterns: list[str] = Field(
        default_factory=lambda: [
            "not",
            "no",
            "never",
            "increases",
            "instead of",
            "opposite",
            "without",
            "doesn't",
            "don't",
            "cannot",
            "can't",
            "violate",
            "deletes",
            "drops",
            "disappears",
            "overwrite",
            "maximize",
            "merge",
            "partial",
            "interfere",
        ]
    )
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


def _split_clauses(transcript: str) -> list[str]:
    """Split compound sentences into clauses when both sides have at least 3 words."""
    clauses: list[str] = []
    for sentence in _split_sentences(transcript):
        # First split on semicolons, then iteratively split on ', ' or conjunctions
        # only when both resulting halves contain >= 3 word tokens.
        queue = [s.strip() for s in sentence.split(";") if s.strip()]
        while queue:
            chunk = queue.pop(0)
            split_done = False
            for match in re.finditer(r",\s+|\s+(?:and|while|whereas)\s+", chunk, flags=re.IGNORECASE):
                left = chunk[: match.start()].strip()
                right = chunk[match.end() :].strip()
                if len(re.findall(r"[A-Za-z0-9']+", left)) >= 4 and len(
                    re.findall(r"[A-Za-z0-9']+", right)
                ) >= 4:
                    queue.insert(0, right)
                    queue.insert(0, left)
                    split_done = True
                    break
            if not split_done and chunk:
                clauses.append(chunk)
    return clauses or _split_sentences(transcript)


def _find_keyword_sentence_indices(
    sentences: list[str],
    keywords: list[str],
) -> list[tuple[int, list[str]]]:
    """Return (sentence_index, matched_keywords) for sentences containing concept keywords."""
    matches: list[tuple[int, list[str]]] = []
    for idx, sentence in enumerate(sentences):
        lower = sentence.lower()
        hit_kws: list[str] = []
        for keyword in keywords:
            kw_clean = keyword.lower().strip()
            if not kw_clean:
                continue
            if re.search(rf"\b{re.escape(kw_clean)}\b", lower):
                hit_kws.append(kw_clean)
        if hit_kws:
            matches.append((idx, hit_kws))
    return matches


def _token_indices_for_phrase(
    token_spans: list[tuple[int, int]],
    sentence_lower: str,
    phrase: str,
) -> list[int]:
    """Return word-token indices corresponding to regex word-boundary matches of phrase."""
    indices: list[int] = []
    for m in re.finditer(rf"\b{re.escape(phrase.lower().strip())}\b", sentence_lower):
        start_c, end_c = m.start(), m.end()
        for tok_idx, (t_start, t_end) in enumerate(token_spans):
            if t_start < end_c and t_end > start_c:
                indices.append(tok_idx)
    return indices


def _find_nearby_negations(
    sentence: str,
    matched_keywords: list[str],
    negation_patterns: list[str],
    window_words: int,
) -> list[str]:
    """Return negation/contradiction patterns appearing within window_words of a keyword."""
    if not matched_keywords or not negation_patterns:
        return []
    lower = sentence.lower()
    token_spans = [(m.start(), m.end()) for m in re.finditer(r"[a-z0-9']+", lower)]
    if not token_spans:
        return []

    kw_indices: list[int] = []
    for kw in matched_keywords:
        kw_indices.extend(_token_indices_for_phrase(token_spans, lower, kw))
    if not kw_indices:
        return []

    matched_negs: list[str] = []
    for pat in negation_patterns:
        pat_indices = _token_indices_for_phrase(token_spans, lower, pat)
        if any(
            abs(n_idx - k_idx) <= window_words
            for k_idx in kw_indices
            for n_idx in pat_indices
        ):
            matched_negs.append(pat)
    return matched_negs


def _pattern_in_concept_wording(pattern: str, concept_text: str, alt_phrases: list[str]) -> bool:
    """Return True if a negation/verb pattern belongs to the concept's own wording."""
    corpus = " ".join([concept_text, *alt_phrases]).lower()
    pat_clean = pattern.lower().strip()
    if re.search(rf"\b{re.escape(pat_clean)}\b", corpus):
        return True
    # Match shared morphological stem (e.g., "interfere" <-> "interfering") for >=6-char words.
    if len(pat_clean) >= 6 and " " not in pat_clean:
        stem = pat_clean[:-1] if pat_clean.endswith(("e", "s")) else pat_clean
        if len(stem) >= 5 and re.search(rf"\b{re.escape(stem)}[a-z]*\b", corpus):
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


def _judge_with_ollama(
    sentence: str,
    concept_text: str,
    config: ScorerConfig,
) -> tuple[bool, str]:
    """Ask local Ollama qwen2.5:3b (temperature 0) whether student sentence states concept."""
    prompt = (
        f"Concept: {concept_text}.\n"
        f"Student sentence: {sentence}.\n"
        "Does the student state or paraphrase this concept accurately?\n"
        "- Reply covered=true if the student expresses the core idea (no extra detail needed).\n"
        "- Reply covered=false if it is contradicted, reversed, or only the keyword is mentioned without the meaning.\n"
        'JSON only: {"covered": bool, "reason": "<short>"}'
    )
    ollama_host = os.environ.get("OLLAMA_HOST", "").strip() or None
    client = ollama.Client(host=ollama_host, timeout=config.ollama_timeout_seconds)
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
    reason = str(parsed.get("reason", parsed.get("evidence", "")))
    return parsed["covered"], reason


def _resolve_keyword_candidate_via_judge(
    sentence: str,
    concept_text: str,
    similarity: float,
    has_negation: bool,
    config: ScorerConfig,
) -> tuple[bool, str, str | None]:
    """Route a suspicious keyword candidate (negation or low sim) to LLM judge or safe reject."""
    decision = router.route_request("llm_judge")
    routed_to = decision["routed_to"]
    ram, cpu = _snapshot_router_load()
    reject_prefix = "keyword_rejected_negation" if has_negation else "keyword_rejected_low_sim"

    if routed_to == "full_llm":
        try:
            covered, reason = _judge_with_ollama(sentence, concept_text, config)
            logger.info(
                "Keyword candidate judged via Ollama '%s' (RAM=%.1f%%, CPU=%.1f%%, covered=%s)",
                config.ollama_model,
                ram,
                cpu,
                covered,
            )
            if covered:
                return True, "llm_verified", reason
            via_label = "llm_contradiction" if has_negation else "llm_rejected_low_sim"
            return False, via_label, reason
        except Exception as exc:
            logger.warning(
                "Ollama unreachable on keyword candidate (RAM=%.1f%%, CPU=%.1f%%): %s",
                ram,
                cpu,
                exc,
            )
            if similarity >= 0.75 and not has_negation:
                return True, f"keyword_high_sim_ollama_down(ram={ram:.1f}%,cpu={cpu:.1f}%)", None
            return False, f"{reject_prefix}_ollama_down(ram={ram:.1f}%,cpu={cpu:.1f}%)", f"ollama_error: {exc}"

    logger.info(
        "Router '%s' fallback on keyword candidate (RAM=%.1f%%, CPU=%.1f%%, sim=%.2f, neg=%s)",
        routed_to,
        ram,
        cpu,
        similarity,
        has_negation,
    )
    if similarity >= 0.75 and not has_negation:
        return True, f"keyword_high_sim(router={routed_to},ram={ram:.1f}%,cpu={cpu:.1f}%)", None
    return False, f"{reject_prefix}(router={routed_to},ram={ram:.1f}%,cpu={cpu:.1f}%)", None


def _resolve_borderline(
    sentence: str,
    concept_text: str,
    similarity: float,
    config: ScorerConfig,
) -> tuple[bool, str, str | None]:
    """Resolve semantic borderline concept (0.40-0.60) via Adaptive Resource Router."""
    decision = router.route_request("llm_judge")
    routed_to = decision["routed_to"]
    ram, cpu = _snapshot_router_load()

    if routed_to == "full_llm":
        try:
            covered, reason = _judge_with_ollama(sentence, concept_text, config)
            logger.info(
                "Borderline concept judged via Ollama '%s' (RAM=%.1f%%, CPU=%.1f%%, covered=%s)",
                config.ollama_model,
                ram,
                cpu,
                covered,
            )
            return covered, ("ollama_llm" if covered else "llm_contradiction"), reason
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
    """Score a student answer using keyword-candidate + MiniLM + Ollama judge layers."""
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

    sentences = _split_clauses(cleaned)
    model = _get_minilm_model(cfg.minilm_model_name)
    sentence_vecs = _encode_normalized(model, sentences)

    results: list[dict[str, Any]] = []
    earned_marks = 0.0

    for concept in concepts:
        concept_id = str(concept["id"])
        concept_text = str(concept["text"])
        alt_phrases = [str(p).strip() for p in concept.get("alt_phrases", []) if str(p).strip()]
        concept_marks = float(concept.get("marks", 0))
        keywords = [str(kw) for kw in concept.get("keywords", [])]

        targets = [concept_text, *alt_phrases]
        target_vecs = _encode_normalized(model, targets)
        sim_matrix = sentence_vecs @ target_vecs.T  # shape: (num_sentences, num_targets)
        sent_max_sims = np.max(sim_matrix, axis=1)

        kw_hits = _find_keyword_sentence_indices(sentences, keywords)
        evidence: str | None = None

        if kw_hits:
            # Layer 1: keyword candidate verified by sentence semantic similarity + negation window.
            best_idx, best_kws = max(kw_hits, key=lambda pair: float(sent_max_sims[pair[0]]))
            matched_sentence = sentences[best_idx]
            similarity = round(max(0.0, min(1.0, float(sent_max_sims[best_idx]))), 4)
            nearby_negs = _find_nearby_negations(
                matched_sentence,
                best_kws,
                cfg.negation_patterns,
                cfg.negation_window_words,
            )
            # High-similarity override: ignore negation tokens that belong to the concept's own wording.
            if similarity >= 0.80 and nearby_negs:
                nearby_negs = [
                    pat
                    for pat in nearby_negs
                    if not _pattern_in_concept_wording(pat, concept_text, alt_phrases)
                ]
            has_neg = bool(nearby_negs)

            if similarity >= cfg.keyword_min_similarity and not has_neg:
                covered = True
                via = "keyword+semantic"
            else:
                covered, via, evidence = _resolve_keyword_candidate_via_judge(
                    matched_sentence,
                    concept_text,
                    similarity,
                    has_neg,
                    cfg,
                )
        else:
            # Layer 2 & 3: pure semantic similarity across all sentences.
            best_idx = int(np.argmax(sent_max_sims))
            best_sentence = sentences[best_idx]
            similarity = round(max(0.0, min(1.0, float(sent_max_sims[best_idx]))), 4)

            if similarity >= cfg.covered_threshold:
                covered = True
                via = "minilm"
            elif similarity < cfg.borderline_min_threshold:
                covered = False
                via = "missed"
            else:
                covered, via, evidence = _resolve_borderline(
                    best_sentence, concept_text, similarity, cfg
                )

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
