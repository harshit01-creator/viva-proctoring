"""Shared helpers for question-set slugs, aliases ('Set 1' / '1' / 'set-1'), fallback, and distribution."""

from __future__ import annotations

import random
import re
from typing import Iterable

from sqlalchemy.orm import Session as OrmSession

from app.default_questions import (
    DEFAULT_VIVA_SET_ID,
    DEFAULT_VIVA_SET_LABEL,
    ensure_default_question_set,
)
from app.models import QuestionSet

PRESET_SET_OPTIONS: list[tuple[str, str]] = [
    ("set-1", "Set 1"),
    ("set-2", "Set 2"),
    ("set-3", "Set 3"),
    ("set-4", "Set 4"),
]
PRESET_SET_LABELS: dict[str, str] = {
    **dict(PRESET_SET_OPTIONS),
    DEFAULT_VIVA_SET_ID: DEFAULT_VIVA_SET_LABEL,
}


def slugify_set_id(raw: str) -> str:
    """Convert any human set name into a safe lowercase hyphenated slug."""
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", (raw or "").strip()).strip("-").lower()


def extract_set_version_number(set_id: str, label: str = "", stored_version: int | None = None) -> int:
    """Return explicit positive version number, or infer from '-vN' / 'vN' suffix."""
    if stored_version is not None and int(stored_version) > 0:
        return int(stored_version)
    m_id = re.search(r"-v(\d+)$", (set_id or "").strip(), re.IGNORECASE)
    if m_id:
        return max(1, int(m_id.group(1)))
    m_lbl = re.search(r"\bv(\d+)$", (label or "").strip(), re.IGNORECASE)
    if m_lbl:
        return max(1, int(m_lbl.group(1)))
    return 1


def normalize_set_alias_token(raw: str | None) -> str:
    """Map numeric or 'Set N' / 'Set N vM' strings onto canonical set slugs."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    if cleaned.lower() in ("default", "general viva", "general viva (default)", DEFAULT_VIVA_SET_ID):
        return DEFAULT_VIVA_SET_ID
    m_ver = re.fullmatch(r"set[\s_-]*(\d+)[\s_-]*v(\d+)", cleaned, re.IGNORECASE)
    if m_ver:
        return f"set-{int(m_ver.group(1))}-v{int(m_ver.group(2))}"
    m_num = re.fullmatch(r"0*(\d+)", cleaned)
    if m_num:
        return f"set-{int(m_num.group(1))}"
    m_set = re.fullmatch(r"set[\s_-]*(\d+)", cleaned, re.IGNORECASE)
    if m_set:
        return f"set-{int(m_set.group(1))}"
    return slugify_set_id(cleaned)


def resolve_question_set(
    db: OrmSession,
    raw: str | None,
    *,
    fallback_set_id: str | None = None,
) -> QuestionSet | None:
    """Resolve a QuestionSet row by exact ID, case-insensitive label, or numeric/Set-N alias."""
    candidate = (raw or "").strip()
    if not candidate:
        fb = (fallback_set_id or "").strip()
        if not fb:
            return None
        candidate = fb

    sets = db.query(QuestionSet).all()
    if not sets:
        return None

    cand_lower = candidate.lower()
    cand_alias = normalize_set_alias_token(candidate)
    cand_slug = slugify_set_id(candidate)

    for qs in sets:
        if qs.id == candidate:
            return qs
    for qs in sets:
        if qs.id.lower() == cand_lower:
            return qs
    for qs in sets:
        if (qs.label or "").strip().lower() == cand_lower:
            return qs
    for qs in sets:
        if qs.id.lower() == cand_alias or qs.id.lower() == cand_slug:
            return qs
    for qs in sets:
        lbl_alias = normalize_set_alias_token(qs.label)
        if lbl_alias and lbl_alias == cand_alias:
            return qs
    return None


def resolve_effective_question_set(
    db: OrmSession,
    assigned_set_id: str | None,
    *,
    create_default_if_missing: bool = True,
) -> tuple[QuestionSet | None, bool]:
    """Resolve effective question set using: (a) assigned -> (b) Set 1 -> (c) General viva (default).

    Returns (QuestionSet, is_auto).
    """
    raw = (assigned_set_id or "").strip()
    if raw:
        return resolve_question_set(db, raw), False

    set_one = resolve_question_set(db, "set-1")
    if set_one is not None:
        return set_one, True

    default_qs = db.get(QuestionSet, DEFAULT_VIVA_SET_ID)
    if default_qs is None and create_default_if_missing:
        default_qs = ensure_default_question_set(db)
    return default_qs, True


def format_set_display(qs: QuestionSet | None, fallback_id: str = "") -> tuple[str, int]:
    """Return display (label, version) for a QuestionSet or fallback ID."""
    if qs is not None:
        ver = extract_set_version_number(qs.id, qs.label, getattr(qs, "version", None))
        label = (qs.label or "").strip() or PRESET_SET_LABELS.get(qs.id, qs.id)
        return label, ver
    clean_fb = (fallback_id or "").strip()
    ver = extract_set_version_number(clean_fb, "", None)
    base_no_v = re.sub(r"-v\d+$", "", clean_fb)
    if base_no_v in PRESET_SET_LABELS:
        base_lbl = PRESET_SET_LABELS[base_no_v]
        return (f"{base_lbl} v{ver}" if ver > 1 else base_lbl), ver
    return (clean_fb or "-"), ver


def format_instructor_set_label(
    qs: QuestionSet | None,
    fallback_id: str = "",
    *,
    is_auto: bool = False,
) -> str:
    """Format set label for instructor views (e.g. 'Set 1 (auto)' or 'General viva (default, auto)')."""
    lbl, ver = format_set_display(qs, fallback_id)
    set_id = qs.id if qs is not None else fallback_id
    if is_auto:
        if set_id == DEFAULT_VIVA_SET_ID or lbl == DEFAULT_VIVA_SET_LABEL:
            return "General viva (default, auto)"
        return f"{lbl} (auto)"
    if set_id == DEFAULT_VIVA_SET_ID and ver <= 1:
        return lbl
    return f"{lbl} (v{ver})"


def compute_even_set_distribution(
    student_ids: Iterable[str],
    target_set_ids: list[str],
    *,
    seed: str = "cohort-v1",
) -> dict[str, str]:
    """Deterministically distribute sorted students evenly across target_set_ids."""
    cleaned_sets = [s.strip() for s in target_set_ids if s and s.strip()]
    if not cleaned_sets:
        return {}
    canonical_ids = sorted({str(sid).strip() for sid in student_ids if str(sid).strip()})
    if not canonical_ids:
        return {}
    rng = random.Random(f"{seed}::{','.join(cleaned_sets)}")
    shuffled_ids = list(canonical_ids)
    rng.shuffle(shuffled_ids)
    return {
        sid: cleaned_sets[idx % len(cleaned_sets)]
        for idx, sid in enumerate(shuffled_ids)
    }
