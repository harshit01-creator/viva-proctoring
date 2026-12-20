"""Instructor routes and page for offline Question Paper PDF upload, LLM concept review, and versioning."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile, File, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session as OrmSession

from app.auth import require_instructor
from app.database import get_db
from app.identity import load_identity_config
from app.models import Question, QuestionSet, Session as VivaSession
from app.pdf_importer import (
    MAX_PDF_BYTES,
    PdfValidationError,
    parse_question_paper_pdf,
)

router = APIRouter(tags=["questions"], dependencies=[Depends(require_instructor)])
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class ConceptDraftIn(BaseModel):
    """Editable key concept rubric row inside a question."""

    id: str = Field(min_length=1, max_length=32)
    text: str = Field(default="")
    keywords: list[str] = Field(default_factory=list)
    alt_phrases: list[str] = Field(default_factory=list)
    followup: str = Field(default="")
    marks: float = Field(gt=0.0)
    llm_suggested: bool = False
    needs_manual_entry: bool = False


class QuestionDraftIn(BaseModel):
    """Editable question row submitted for saving to a QuestionSet."""

    q_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1)
    max_marks: float = Field(gt=0.0)
    model_answer: str | None = None
    concepts: list[ConceptDraftIn] = Field(default_factory=list)


class QuestionSetSaveIn(BaseModel):
    """Payload to commit a reviewed question paper PDF (or manual set) into SQLite."""

    question_set_id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=128)
    shuffle: bool = False
    confirm_overwrite: bool = False
    questions: list[QuestionDraftIn] = Field(min_length=1)


class NewVersionRequest(BaseModel):
    """Optional custom ID/label when cloning a question set to a new editable version."""

    new_set_id: str | None = None
    new_label: str | None = None


def is_question_set_locked(db: OrmSession, set_id: str) -> bool:
    """Return True if at least one non-blocked session has started with this question set."""
    return (
        db.query(VivaSession.id)
        .filter(
            VivaSession.question_set_id == set_id,
            VivaSession.status != "blocked",
        )
        .first()
        is not None
    )


def _serialize_question_row(row: Question) -> dict[str, Any]:
    try:
        concepts = json.loads(row.concepts_json or "[]")
    except json.JSONDecodeError:
        concepts = []
    return {
        "q_id": row.q_id,
        "question": row.question,
        "max_marks": float(row.max_marks or 0.0),
        "model_answer": row.model_answer,
        "concepts": concepts if isinstance(concepts, list) else [],
    }


def _validate_and_save_questions(
    db: OrmSession,
    set_id: str,
    label: str,
    shuffle: bool,
    questions: list[QuestionDraftIn],
    *,
    confirm_overwrite: bool,
) -> dict[str, Any]:
    clean_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", set_id.strip()).strip("-").lower()
    if not clean_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="question_set_id must contain letters or digits.",
        )

    existing = db.get(QuestionSet, clean_id)
    if existing is not None:
        if is_question_set_locked(db, clean_id):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "question_set_locked",
                    "message": (
                        f"Question set '{clean_id}' is locked because an exam session has started. "
                        "Use 'Create New Version' instead."
                    ),
                },
            )
        if not confirm_overwrite:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "question_set_exists",
                    "message": f"Question set '{clean_id}' already exists. Confirm overwrite or pick a new ID.",
                },
            )
        db.query(Question).filter(Question.question_set_id == clean_id).delete(synchronize_session=False)
        existing.label = label.strip()
        existing.shuffle = bool(shuffle)
        qset = existing
    else:
        qset = QuestionSet(
            id=clean_id,
            label=label.strip(),
            shuffle=bool(shuffle),
            created_at=datetime.now(timezone.utc),
        )
        db.add(qset)
        db.flush()

    seen_qids: set[str] = set()
    for idx, q in enumerate(questions):
        qid = q.q_id.strip()
        if qid in seen_qids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Duplicate question ID '{qid}' inside question set.",
            )
        seen_qids.add(qid)
        if not q.concepts:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Question '{qid}' must include at least one concept.",
            )
        for c in q.concepts:
            if not c.text.strip():
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Question '{qid}' concept '{c.id}' still needs manual text entry before saving.",
                )
        marks_sum = round(sum(float(c.marks) for c in q.concepts), 2)
        if abs(marks_sum - round(float(q.max_marks), 2)) > 0.15:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Question '{qid}' concept marks ({marks_sum}) must add up to max_marks ({q.max_marks})."
                ),
            )
        db.add(
            Question(
                q_id=qid,
                question_set_id=clean_id,
                order_index=idx,
                question=q.question.strip(),
                max_marks=float(q.max_marks),
                model_answer=q.model_answer.strip() if q.model_answer else None,
                concepts_json=json.dumps([c.model_dump() for c in q.concepts]),
            )
        )

    db.commit()
    return {
        "question_set_id": clean_id,
        "label": qset.label,
        "shuffle": bool(qset.shuffle),
        "question_count": len(questions),
        "locked": is_question_set_locked(db, clean_id),
    }


@router.get("/dashboard/questions", response_class=HTMLResponse)
def instructor_questions_page() -> HTMLResponse:
    """Serve the instructor Question Paper PDF uploader and rubric review page."""
    return HTMLResponse(content=(STATIC_DIR / "questions.html").read_text(encoding="utf-8"))


@router.get("/api/questions/sets")
def list_question_sets_detailed(db: OrmSession = Depends(get_db)) -> list[dict[str, Any]]:
    """List all question sets with question counts and session lock state."""
    sets = db.query(QuestionSet).order_by(QuestionSet.created_at.desc(), QuestionSet.id.asc()).all()
    out: list[dict[str, Any]] = []
    for qs in sets:
        count = db.query(Question.id).filter(Question.question_set_id == qs.id).count()
        out.append(
            {
                "id": qs.id,
                "label": qs.label,
                "shuffle": bool(qs.shuffle),
                "question_count": int(count),
                "locked": is_question_set_locked(db, qs.id),
                "created_at": qs.created_at.isoformat() if qs.created_at else None,
            }
        )
    return out


@router.get("/api/questions/sets/{set_id}")
def get_question_set_detail(set_id: str, db: OrmSession = Depends(get_db)) -> dict[str, Any]:
    """Fetch a single question set with ordered questions and concepts for inspection/editing."""
    qs = db.get(QuestionSet, set_id)
    if qs is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Question set '{set_id}' not found.")
    rows = (
        db.query(Question)
        .filter(Question.question_set_id == set_id)
        .order_by(Question.order_index.asc(), Question.id.asc())
        .all()
    )
    return {
        "id": qs.id,
        "label": qs.label,
        "shuffle": bool(qs.shuffle),
        "locked": is_question_set_locked(db, set_id),
        "questions": [_serialize_question_row(r) for r in rows],
    }


@router.post("/api/questions/pdf-preview")
async def preview_question_paper_pdf(
    file: UploadFile = File(...),
    set_id: str = Form(""),
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Parse an uploaded question paper PDF and return editable LLM concept proposals (zero DB writes)."""
    raw = await file.read(MAX_PDF_BYTES + 1)
    uploads_dir = Path(load_identity_config().uploads_dir)
    try:
        preview = parse_question_paper_pdf(
            raw,
            filename=file.filename,
            content_type=file.content_type,
            set_id_hint=set_id.strip() or None,
            uploads_dir=uploads_dir,
        )
    except PdfValidationError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc

    suggested_id = preview["suggested_set_id"]
    existing = db.get(QuestionSet, suggested_id)
    preview["already_exists"] = existing is not None
    preview["existing_locked"] = is_question_set_locked(db, suggested_id) if existing else False
    preview["stored_pdf_name"] = Path(preview["stored_pdf_path"]).name
    return preview


@router.post("/api/questions/pdf-commit", status_code=status.HTTP_201_CREATED)
def commit_question_set(
    body: QuestionSetSaveIn,
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Save instructor-verified question paper concepts into QuestionSet and Question tables."""
    return _validate_and_save_questions(
        db,
        body.question_set_id,
        body.label,
        body.shuffle,
        body.questions,
        confirm_overwrite=body.confirm_overwrite,
    )


@router.put("/api/questions/sets/{set_id}")
def update_question_set(
    set_id: str,
    body: QuestionSetSaveIn,
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Update an unlocked question set's metadata and questions."""
    if db.get(QuestionSet, set_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Question set '{set_id}' not found.")
    return _validate_and_save_questions(
        db,
        set_id,
        body.label,
        body.shuffle,
        body.questions,
        confirm_overwrite=True,
    )


@router.post("/api/questions/sets/{set_id}/new-version", status_code=status.HTTP_201_CREATED)
def create_question_set_version(
    set_id: str,
    body: NewVersionRequest | None = None,
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Clone an existing (usually locked) question set into a new editable version."""
    src = db.get(QuestionSet, set_id)
    if src is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Question set '{set_id}' not found.")

    base_slug = re.sub(r"-v\d+$", "", set_id)
    if body and body.new_set_id and body.new_set_id.strip():
        candidate = re.sub(r"[^a-zA-Z0-9_-]+", "-", body.new_set_id.strip()).strip("-").lower()
    else:
        ver = 2
        candidate = f"{base_slug}-v{ver}"
        while db.get(QuestionSet, candidate) is not None:
            ver += 1
            candidate = f"{base_slug}-v{ver}"

    if not candidate or db.get(QuestionSet, candidate) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Target question set ID '{candidate}' already exists.",
        )

    new_label = (body.new_label.strip() if body and body.new_label else "") or f"{src.label} ({candidate})"
    new_qset = QuestionSet(
        id=candidate,
        label=new_label,
        shuffle=bool(src.shuffle),
        created_at=datetime.now(timezone.utc),
    )
    db.add(new_qset)
    db.flush()

    src_questions = (
        db.query(Question)
        .filter(Question.question_set_id == set_id)
        .order_by(Question.order_index.asc(), Question.id.asc())
        .all()
    )
    for row in src_questions:
        db.add(
            Question(
                q_id=row.q_id,
                question_set_id=candidate,
                order_index=row.order_index,
                question=row.question,
                max_marks=row.max_marks,
                model_answer=row.model_answer,
                concepts_json=row.concepts_json,
            )
        )
    db.commit()
    return {
        "question_set_id": candidate,
        "label": new_qset.label,
        "shuffle": bool(new_qset.shuffle),
        "question_count": len(src_questions),
        "locked": False,
        "cloned_from": set_id,
    }


@router.delete("/api/questions/sets/{set_id}")
def delete_question_set(set_id: str, db: OrmSession = Depends(get_db)) -> dict[str, str]:
    """Delete an unlocked question set; returns 409 if any session has started with it."""
    qs = db.get(QuestionSet, set_id)
    if qs is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Question set '{set_id}' not found.")
    if is_question_set_locked(db, set_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "question_set_locked",
                "message": f"Cannot delete '{set_id}' after a session has started with it.",
            },
        )
    db.delete(qs)
    db.commit()
    return {"status": "deleted", "question_set_id": set_id}
