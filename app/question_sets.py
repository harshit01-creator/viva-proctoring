"""Shared helpers for question-set slugs, aliases ("Set 1" / "1" / "set-1"), versions, and distribution."""

from __future__ import annotations

import random
import re
from typing import Iterable

from sqlalchemy.orm import Session as OrmSession

from app.models import QuestionSet

PRESET_SET_OPTIONS: list[tuple[str, str]] = [
    ("set-1", "Set 1"),
    ("set-2", "Set 2"),
    ("set-3", "Set 3"),
    ("set-4", "Set 4"),
]
PRESET_SET_LABELS: dict[str, str] = dict(PRESET_SET_OPTIONS)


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
        candidate = fb if fb else "set-1"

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
