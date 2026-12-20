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
    ollama_timeout_seconds: float = Field(default=25.0, gt=0.0)
    ollama_judge_batch_size: int = Field(default=4, ge=1, le=4)
    filler_words: list[str] = Field(
        default_factory=lambda: ["um", "uh", "like", "you know", "basically", "actually"]
    )
    hedging_phrases: list[str] = Field(
        default_factory=lambda: [
            "maybe",
            "i think",
            "i guess",
            "perhaps",
            "probably",
            "not sure",
            "kind of",
            "sort of",
            "i suppose",
        ]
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


def _row_to_question_dict(row: Any) -> dict[str, Any]:
    """Serialize a Question ORM row into the runtime scorer question format."""
    concepts_raw = getattr(row, "concepts_json", "[]") or "[]"
    try:
        concepts = json.loads(concepts_raw)
        if not isinstance(concepts, list):
            concepts = []
    except json.JSONDecodeError:
        concepts = []
    return {
        "q_id": row.q_id,
        "question_set_id": row.question_set_id,
        "question": row.question,
        "max_marks": float(row.max_marks or 0.0),
        "model_answer": getattr(row, "model_answer", None),
        "concepts": concepts,
    }


def load_question_bank(
    path: Path | None = None,
    db: Any = None,
) -> list[dict[str, Any]]:
    """Load questions from an explicit JSON file (tests) or SQLite (empty on fresh install)."""
    resolved_path = path if path is not None else DEFAULT_QUESTION_BANK_PATH
    if resolved_path is not None and resolved_path.is_file():
        return json.loads(resolved_path.read_text(encoding="utf-8"))

    from app.database import SessionLocal
    from app.models import Question

    owns = db is None
    session_db = db or SessionLocal()
    try:
        rows = (
            session_db.query(Question)
            .order_by(Question.question_set_id.asc(), Question.order_index.asc(), Question.id.asc())
            .all()
        )
        return [_row_to_question_dict(r) for r in rows]
    except Exception:
        return []
    finally:
        if owns:
            session_db.close()


def get_question_by_id(
    question_id: str,
    path: Path | None = None,
    db: Any = None,
    question_set_id: str | None = None,
) -> dict[str, Any] | None:
    """Look up a single question dictionary by q_id (optional question_set_id scope)."""
    resolved_path = path if path is not None else DEFAULT_QUESTION_BANK_PATH
    if resolved_path is not None and resolved_path.is_file():
        for item in load_question_bank(resolved_path):
            if item.get("q_id") == question_id:
                return item
        return None

    from app.database import SessionLocal
    from app.models import Question

    owns = db is None
    session_db = db or SessionLocal()
    try:
        query = session_db.query(Question).filter(Question.q_id == question_id)
        if question_set_id:
            scoped = query.filter(Question.question_set_id == question_set_id).first()
            if scoped is not None:
                return _row_to_question_dict(scoped)
        row = query.first()
        return _row_to_question_dict(row) if row is not None else None
    except Exception:
        return None
    finally:
        if owns:
            session_db.close()


def _get_minilm_model(model_name: str) -> Any:
    """Lazily load and cache the local SentenceTransformer model on CPU."""
    with _model_lock:
        if model_name not in _minilm_cache:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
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


_BATCH_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "covered": {"type": "boolean"},
            "reason": {"type": "string", "maxLength": 45},
        },
        "required": ["id", "covered", "reason"],
    },
}


def _judge_batch_with_ollama(
    items: list[dict[str, Any]],
    config: ScorerConfig,
) -> dict[str, tuple[bool, str]]:
    """Judge 2-4 borderline/candidate concepts in one Ollama call returning [{id, covered, reason}]."""
    lines = [
        f'{idx}. id="{item["id"]}" | Concept: "{item["concept_text"]}" | Student sentence: "{item["sentence"]}"'
        for idx, item in enumerate(items, start=1)
    ]
    prompt = (
        "Evaluate each concept against the paired student sentence.\n"
        'Return ONLY a JSON array: [{"id": "<id>", "covered": bool, "reason": "<max 5 words>"}].\n'
        "- Reply covered=true if the student expresses the core idea in plain or technical words.\n"
        "- Reply covered=false if it is contradicted, reversed, unrelated, or only mentions keywords without meaning.\n\n"
        "Items:\n" + "\n".join(lines)
    )
    ollama_host = os.environ.get("OLLAMA_HOST", "").strip() or None
    client = ollama.Client(host=ollama_host, timeout=config.ollama_timeout_seconds)
    response = client.chat(
        model=config.ollama_model,
        messages=[{"role": "user", "content": prompt}],
        format=_BATCH_JUDGE_SCHEMA,
        options={"temperature": config.ollama_temperature, "num_predict": 160},
    )
    content = response["message"]["content"]
    parsed = json.loads(content)
    if not isinstance(parsed, list):
        raise ValueError("Batch Ollama JSON response must be a list of {id, covered, reason} objects.")

    verdicts: dict[str, tuple[bool, str]] = {}
    for entry in parsed:
        if not isinstance(entry, dict):
            raise ValueError("Batch Ollama JSON list entry is not an object.")
        cid = entry.get("id")
        covered = entry.get("covered")
        if not isinstance(cid, str) or not cid or not isinstance(covered, bool):
            raise ValueError("Batch Ollama entry missing valid 'id' or boolean 'covered'.")
        verdicts[cid] = (covered, str(entry.get("reason", entry.get("evidence", ""))))

    expected_ids = {str(item["id"]) for item in items}
    if not expected_ids.issubset(verdicts.keys()):
        missing = sorted(expected_ids - verdicts.keys())
        raise ValueError(f"Batch Ollama JSON missing expected concept ids: {missing}")
    return verdicts


def _format_ollama_verdict(
    item: dict[str, Any],
    covered: bool,
    reason: str,
    via_override: str | None = None,
) -> tuple[bool, str, str]:
    """Map an LLM verdict to (covered, via, evidence) based on item kind."""
    if via_override:
        return covered, via_override, reason
    if item["kind"] == "kw_candidate":
        if covered:
            return True, "llm_verified", reason
        via = "llm_contradiction" if item["has_neg"] else "llm_rejected_low_sim"
        return False, via, reason
    return covered, ("ollama_llm" if covered else "llm_contradiction"), reason


def _apply_deterministic_fallback(
    item: dict[str, Any],
    config: ScorerConfig,
    source_tag: str,
    ram: float,
    cpu: float,
    error_detail: str | None = None,
) -> tuple[bool, str, str | None]:
    """Resolve one pending concept without LLM when router falls back or Ollama is down."""
    similarity = float(item["similarity"])
    if item["kind"] == "kw_candidate":
        has_neg = bool(item["has_neg"])
        reject_prefix = "keyword_rejected_negation" if has_neg else "keyword_rejected_low_sim"
        if similarity >= 0.75 and not has_neg:
            via = (
                f"keyword_high_sim_ollama_down(ram={ram:.1f}%,cpu={cpu:.1f}%)"
                if source_tag == "ollama_down"
                else f"keyword_high_sim(router={source_tag},ram={ram:.1f}%,cpu={cpu:.1f}%)"
            )
            return True, via, None
        via = (
            f"{reject_prefix}_ollama_down(ram={ram:.1f}%,cpu={cpu:.1f}%)"
            if source_tag == "ollama_down"
            else f"{reject_prefix}(router={source_tag},ram={ram:.1f}%,cpu={cpu:.1f}%)"
        )
        return False, via, error_detail

    covered = similarity >= config.fallback_borderline_threshold
    via = (
        f"fallback_ollama_unreachable(ram={ram:.1f}%,cpu={cpu:.1f}%)"
        if source_tag == "ollama_down"
        else f"fallback_router_{source_tag}(ram={ram:.1f}%,cpu={cpu:.1f}%)"
    )
    return covered, via, error_detail


def _provisional_covered(item: dict[str, Any], config: ScorerConfig) -> bool:
    """Compute immediate similarity-based provisional coverage before background LLM refinement."""
    similarity = float(item["similarity"])
    if item["kind"] == "kw_candidate":
        return similarity >= 0.75 and not bool(item["has_neg"])
    return similarity >= config.fallback_borderline_threshold


def _resolve_pending_batch(
    batch: list[dict[str, Any]],
    config: ScorerConfig,
    refined_via: str | None = None,
) -> tuple[list[tuple[bool, str, str | None]], bool]:
    """Resolve 1..4 pending concepts via router, batched Ollama call, and single-call fallback."""
    decision = router.route_request("llm_judge")
    routed_to = decision["routed_to"]
    ram, cpu = _snapshot_router_load()

    if routed_to != "full_llm":
        logger.info(
            "Router forced '%s' fallback for %d pending concept(s) (RAM=%.1f%%, CPU=%.1f%%): %s",
            routed_to,
            len(batch),
            ram,
            cpu,
            decision.get("reasoning", ""),
        )
        return (
            [_apply_deterministic_fallback(item, config, routed_to, ram, cpu) for item in batch],
            False,
        )

    if len(batch) > 1:
        try:
            verdicts = _judge_batch_with_ollama(batch, config)
            resolved: list[tuple[bool, str, str | None]] = []
            for item in batch:
                covered, reason = verdicts[str(item["id"])]
                resolved.append(
                    _format_ollama_verdict(item, covered, reason, via_override=refined_via)
                )
            logger.info(
                "Batch judged %d concepts via Ollama '%s' (RAM=%.1f%%, CPU=%.1f%%)",
                len(batch),
                config.ollama_model,
                ram,
                cpu,
            )
            return resolved, True
        except (json.JSONDecodeError, ValueError, TypeError, KeyError) as parse_exc:
            logger.warning(
                "Batch Ollama JSON parse failed (%s); falling back to single-concept calls",
                parse_exc,
            )
        except Exception as exc:
            logger.warning(
                "Ollama unreachable on batch judge (RAM=%.1f%%, CPU=%.1f%%): %s",
                ram,
                cpu,
                exc,
            )
            err = f"ollama_error: {exc}"
            return (
                [
                    _apply_deterministic_fallback(item, config, "ollama_down", ram, cpu, err)
                    for item in batch
                ],
                False,
            )

    # Single-concept path (when batch has 1 item or batched JSON parsing failed).
    single_results: list[tuple[bool, str, str | None]] = []
    any_llm_used = False
    for item in batch:
        try:
            covered, reason = _judge_with_ollama(item["sentence"], item["concept_text"], config)
            logger.info(
                "Concept '%s' judged via Ollama '%s' (RAM=%.1f%%, CPU=%.1f%%, covered=%s)",
                item["id"],
                config.ollama_model,
                ram,
                cpu,
                covered,
            )
            any_llm_used = True
            single_results.append(
                _format_ollama_verdict(item, covered, reason, via_override=refined_via)
            )
        except Exception as exc:
            logger.warning(
                "Ollama unreachable on concept '%s' (RAM=%.1f%%, CPU=%.1f%%): %s",
                item["id"],
                ram,
                cpu,
                exc,
            )
            single_results.append(
                _apply_deterministic_fallback(
                    item, config, "ollama_down", ram, cpu, f"ollama_error: {exc}"
                )
            )
    return single_results, any_llm_used


def score_answer_initial(
    transcript: str,
    question: dict[str, Any],
    config: ScorerConfig | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute immediate similarity-based score and collect pending concepts for LLM judge."""
    cfg = config or load_scorer_config()
    concepts = question.get("concepts", [])
    max_marks = float(question.get("max_marks", 0))
    cleaned = transcript.strip()

    if not cleaned:
        return (
            {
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
            },
            [],
        )

    sentences = _split_clauses(cleaned)
    model = _get_minilm_model(cfg.minilm_model_name)
    sentence_vecs = _encode_normalized(model, sentences)

    results: list[dict[str, Any]] = []
    pending_judges: list[dict[str, Any]] = []
    concept_marks_by_idx: list[float] = []

    for concept in concepts:
        concept_id = str(concept["id"])
        concept_text = str(concept["text"])
        alt_phrases = [str(p).strip() for p in concept.get("alt_phrases", []) if str(p).strip()]
        concept_marks = float(concept.get("marks", 0))
        concept_marks_by_idx.append(concept_marks)
        keywords = [str(kw) for kw in concept.get("keywords", [])]

        targets = [concept_text, *alt_phrases]
        target_vecs = _encode_normalized(model, targets)
        sim_matrix = sentence_vecs @ target_vecs.T  # shape: (num_sentences, num_targets)
        sent_max_sims = np.max(sim_matrix, axis=1)

        kw_hits = _find_keyword_sentence_indices(sentences, keywords)
        idx = len(results)

        if kw_hits:
            best_idx, best_kws = max(kw_hits, key=lambda pair: float(sent_max_sims[pair[0]]))
            matched_sentence = sentences[best_idx]
            similarity = round(max(0.0, min(1.0, float(sent_max_sims[best_idx]))), 4)
            nearby_negs = _find_nearby_negations(
                matched_sentence,
                best_kws,
                cfg.negation_patterns,
                cfg.negation_window_words,
            )
            if similarity >= 0.80 and nearby_negs:
                nearby_negs = [
                    pat
                    for pat in nearby_negs
                    if not _pattern_in_concept_wording(pat, concept_text, alt_phrases)
                ]
            has_neg = bool(nearby_negs)

            if similarity >= cfg.keyword_min_similarity and not has_neg:
                results.append(
                    {
                        "id": concept_id,
                        "covered": True,
                        "via": "keyword+semantic",
                        "similarity": similarity,
                        "evidence": None,
                    }
                )
            else:
                item = {
                    "result_idx": idx,
                    "id": concept_id,
                    "concept_text": concept_text,
                    "sentence": matched_sentence,
                    "similarity": similarity,
                    "kind": "kw_candidate",
                    "has_neg": has_neg,
                }
                pending_judges.append(item)
                results.append(
                    {
                        "id": concept_id,
                        "covered": _provisional_covered(item, cfg),
                        "via": "pending_llm",
                        "similarity": similarity,
                        "evidence": None,
                    }
                )
        else:
            best_idx = int(np.argmax(sent_max_sims))
            best_sentence = sentences[best_idx]
            similarity = round(max(0.0, min(1.0, float(sent_max_sims[best_idx]))), 4)

            if similarity >= cfg.covered_threshold:
                results.append(
                    {
                        "id": concept_id,
                        "covered": True,
                        "via": "minilm",
                        "similarity": similarity,
                        "evidence": None,
                    }
                )
            elif similarity < cfg.borderline_min_threshold:
                results.append(
                    {
                        "id": concept_id,
                        "covered": False,
                        "via": "missed",
                        "similarity": similarity,
                        "evidence": None,
                    }
                )
            else:
                item = {
                    "result_idx": idx,
                    "id": concept_id,
                    "concept_text": concept_text,
                    "sentence": best_sentence,
                    "similarity": similarity,
                    "kind": "borderline",
                    "has_neg": False,
                }
                pending_judges.append(item)
                results.append(
                    {
                        "id": concept_id,
                        "covered": _provisional_covered(item, cfg),
                        "via": "pending_llm",
                        "similarity": similarity,
                        "evidence": None,
                    }
                )

    earned_marks = sum(
        concept_marks_by_idx[i] for i, entry in enumerate(results) if entry["covered"]
    )
    return (
        {
            "subject_score": round(min(earned_marks, max_marks), 2),
            "max_marks": max_marks,
            "concepts": results,
        },
        pending_judges,
    )


def refine_pending_concepts(
    question: dict[str, Any],
    initial_concepts: list[dict[str, Any]],
    pending_items: list[dict[str, Any]],
    config: ScorerConfig | None = None,
    *,
    refined_via: str | None = "llm_refined",
) -> tuple[dict[str, Any], bool]:
    """Resolve pending concepts via batched LLM judge (or fallback) and recompute marks."""
    cfg = config or load_scorer_config()
    concepts_meta = question.get("concepts", [])
    max_marks = float(question.get("max_marks", 0))
    results = [dict(entry) for entry in initial_concepts]

    batch_size = max(1, min(4, cfg.ollama_judge_batch_size))
    any_llm_used = False
    for start in range(0, len(pending_items), batch_size):
        batch = pending_items[start : start + batch_size]
        resolved_batch, batch_used_llm = _resolve_pending_batch(
            batch, cfg, refined_via=refined_via
        )
        any_llm_used = any_llm_used or batch_used_llm
        for item, (covered, via, evidence) in zip(batch, resolved_batch, strict=True):
            r_idx = item["result_idx"]
            results[r_idx]["covered"] = covered
            results[r_idx]["via"] = via
            results[r_idx]["evidence"] = evidence

    earned_marks = sum(
        float(concepts_meta[i].get("marks", 0))
        for i, entry in enumerate(results)
        if i < len(concepts_meta) and entry["covered"]
    )
    return (
        {
            "subject_score": round(min(earned_marks, max_marks), 2),
            "max_marks": max_marks,
            "concepts": results,
        },
        any_llm_used,
    )


def score_answer(
    transcript: str,
    question: dict[str, Any],
    config: ScorerConfig | None = None,
) -> dict[str, Any]:
    """Score a student answer using keyword-candidate + MiniLM + Ollama judge layers."""
    cfg = config or load_scorer_config()
    initial, pending_judges = score_answer_initial(transcript, question, config=cfg)
    if not pending_judges:
        return initial
    final_score, _ = refine_pending_concepts(
        question, initial["concepts"], pending_judges, config=cfg, refined_via=None
    )
    return final_score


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


def _compute_confidence_heuristic(
    cleaned_lower: str,
    word_count: int,
    filler_score: float,
    cfg: ScorerConfig,
    speech_timing: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute a heuristic (unvalidated) confidence sub-score (0..10).

    Formula (explicitly heuristic and NOT empirically validated):
    - hedge_score (0..10): 10 * max(0, 1 - (hedge_count / word_count) / 0.10)
      using hedging phrases ('maybe', 'i think', 'i guess', etc.).
    - filler_score (0..10): existing filler-density sub-score.
    - pause_score (0..10): 10 * max(0, 1 - (long_pause_count * 2.5 + max(0, leading_pause - 2.0) * 1.5) / 10)
      when STT timing is provided (neutral 7.5 when text-only).
    - pace_stability_score (0..10): 10 * max(0, 1 - max(0, wpm_cv - 0.10) / 0.45)
      from Whisper segment pace coefficient of variation (neutral 7.5 when unavailable).
    - acoustic_prob_score (0..10): 10 * clip((mean_word_probability - 0.40) / 0.50, 0, 1)
      from Whisper word confidence (neutral 7.5 when unavailable).
    - confidence = clamp(0, 10, 0.30*hedge + 0.25*filler + 0.20*pause + 0.15*pace_var + 0.10*acoustic).
    """
    hedges_found = _find_fillers(cleaned_lower, cfg.hedging_phrases)
    hedge_count = len(hedges_found)
    hedge_ratio = hedge_count / max(word_count, 1)
    hedge_score = max(0.0, 10.0 * (1.0 - hedge_ratio / 0.10))

    timing = speech_timing or {}
    long_pauses = int(timing.get("long_pause_count") or 0)
    leading_pause = float(timing.get("leading_pause_seconds") or 0.0)
    if speech_timing:
        pause_penalty = long_pauses * 2.5 + max(0.0, leading_pause - 2.0) * 1.5
        pause_score = max(0.0, min(10.0, 10.0 * (1.0 - pause_penalty / 10.0)))
    else:
        pause_score = 7.5

    raw_cv = timing.get("wpm_cv")
    if raw_cv is not None:
        pace_stability_score = max(0.0, min(10.0, 10.0 * (1.0 - max(0.0, float(raw_cv) - 0.10) / 0.45)))
    else:
        pace_stability_score = 7.5

    raw_prob = timing.get("mean_word_probability")
    if raw_prob is not None:
        acoustic_prob_score = max(0.0, min(10.0, 10.0 * (float(raw_prob) - 0.40) / 0.50))
    else:
        acoustic_prob_score = 7.5

    confidence = round(
        max(
            0.0,
            min(
                10.0,
                0.30 * hedge_score
                + 0.25 * filler_score
                + 0.20 * pause_score
                + 0.15 * pace_stability_score
                + 0.10 * acoustic_prob_score,
            ),
        ),
        2,
    )
    return {
        "confidence": confidence,
        "confidence_note": "Heuristic sub-score only; not validated.",
        "hedge_count": hedge_count,
        "hedges_found": hedges_found,
        "long_pause_count": long_pauses,
        "wpm_cv": float(raw_cv) if raw_cv is not None else None,
        "mean_word_probability": float(raw_prob) if raw_prob is not None else None,
    }


def communication_score(
    transcript: str,
    duration_seconds: float,
    config: ScorerConfig | None = None,
    speech_timing: dict[str, Any] | None = None,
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
    7. confidence (0..10, separate heuristic sub-score; NOT validated):
       0.30*hedge_score + 0.25*filler_score + 0.20*pause_score + 0.15*pace_stability + 0.10*word_prob.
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
            "confidence": 0.0,
            "confidence_note": "Heuristic sub-score only; not validated.",
            "confidence_details": {
                "confidence": 0.0,
                "confidence_note": "Heuristic sub-score only; not validated.",
                "hedge_count": 0,
                "hedges_found": [],
                "long_pause_count": 0,
                "wpm_cv": None,
                "mean_word_probability": None,
            },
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
    conf_details = _compute_confidence_heuristic(
        cleaned_lower=cleaned.lower(),
        word_count=word_count,
        filler_score=filler_score,
        cfg=cfg,
        speech_timing=speech_timing,
    )

    return {
        "score_out_of_10": total,
        "fluency": fluency,
        "grammar_errors": grammar_errors,
        "words_per_minute": wpm,
        "filler_count": filler_count,
        "fillers_found": fillers_found,
        "confidence": conf_details["confidence"],
        "confidence_note": conf_details["confidence_note"],
        "confidence_details": conf_details,
    }
