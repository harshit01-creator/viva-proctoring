"""Instructor endpoints and HTML page for student assignments, CSV import, and access codes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session as OrmSession

from app.assignments import (
    generate_access_code,
    get_student_session_summary,
    has_student_started_session,
    import_roster_csv_text,
)
from app.auth import require_instructor
from app.database import get_db
from app.flow import get_available_question_sets
from app.identity import decode_image, load_identity_config
from app.models import Student
from app.schemas import QuestionSetOut, StudentAssignmentOut

router = APIRouter(tags=["students"], dependencies=[Depends(require_instructor)])
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
MAX_STUDENT_UPLOAD_BYTES = 10 * 1024 * 1024


def _parse_optional_iso(raw: str | None, field_name: str) -> datetime | None:
    """Parse an optional ISO/datetime-local timestamp string into UTC datetime."""
    if raw is None or not raw.strip():
        return None
    cleaned = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid datetime format for '{field_name}'.",
        ) from exc
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _save_optional_student_photo(upload: UploadFile | None, student_id: str) -> str | None:
    """Validate and save an uploaded enrollment photo for a student assignment."""
    if upload is None or not upload.filename:
        return None
    raw = upload.file.read(MAX_STUDENT_UPLOAD_BYTES + 1)
    if len(raw) > MAX_STUDENT_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Enrollment photo exceeds 10 MB limit.",
        )
    if not raw:
        return None
    if decode_image(raw) is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNPROCESSABLE_MEDIA_TYPE,
            detail="Enrollment photo must be a valid image file.",
        )
    cfg = load_identity_config()
    uploads_dir = Path(cfg.uploads_dir)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(upload.filename).suffix.lower() or ".jpg"
    dest = uploads_dir / f"{student_id}_{uuid4().hex[:8]}_enroll{suffix}"
    dest.write_bytes(raw)
    return dest.as_posix()


@router.get("/dashboard/students", response_class=HTMLResponse)
def instructor_students_page() -> HTMLResponse:
    """Serve the instructor student assignment and access-code management page."""
    return HTMLResponse(content=(STATIC_DIR / "students.html").read_text(encoding="utf-8"))


@router.get("/api/question-sets", response_model=list[QuestionSetOut])
def list_question_sets() -> list[QuestionSetOut]:
    """Return available question sets for assignment dropdowns."""
    return [QuestionSetOut.model_validate(item) for item in get_available_question_sets()]


@router.get("/api/students", response_model=list[StudentAssignmentOut])
def list_assigned_students(db: OrmSession = Depends(get_db)) -> list[StudentAssignmentOut]:
    """List all student assignments, access codes, exam windows, and session lock status."""
    students = db.query(Student).order_by(Student.id.asc()).all()
    return [
        StudentAssignmentOut.model_validate(get_student_session_summary(db, stu))
        for stu in students
    ]


@router.post("/api/students", response_model=StudentAssignmentOut, status_code=status.HTTP_201_CREATED)
async def create_student_assignment(
    request: Request,
    db: OrmSession = Depends(get_db),
) -> StudentAssignmentOut:
    """Create a new assigned student with a unique one-time access code."""
    content_type = request.headers.get("content-type", "").lower()
    enrollment_photo_path: str | None = None
    if "multipart/form-data" in content_type:
        form = await request.form()
        student_id = str(form.get("student_id") or "").strip()
        name = str(form.get("name") or "").strip()
        question_set_id = str(form.get("question_set_id") or "dbms-quick").strip() or "dbms-quick"
        window_start_raw = str(form.get("window_start") or "")
        window_end_raw = str(form.get("window_end") or "")
        photo_upload = form.get("enrollment_photo")
        if isinstance(photo_upload, UploadFile) or hasattr(photo_upload, "file"):
            enrollment_photo_path = _save_optional_student_photo(photo_upload, student_id or "student")
    else:
        payload = await request.json()
        student_id = str(payload.get("student_id") or "").strip()
        name = str(payload.get("name") or "").strip()
        question_set_id = str(payload.get("question_set_id") or "dbms-quick").strip() or "dbms-quick"
        window_start_raw = str(payload.get("window_start") or "")
        window_end_raw = str(payload.get("window_end") or "")

    if not student_id or not name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Both student_id and name are required.",
        )
    if db.get(Student, student_id) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Student ID '{student_id}' already exists.",
        )

    win_start = _parse_optional_iso(window_start_raw, "window_start")
    win_end = _parse_optional_iso(window_end_raw, "window_end")
    if win_start and win_end and win_end <= win_start:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="window_end must be after window_start.",
        )

    student = Student(
        id=student_id,
        name=name,
        question_set_id=question_set_id,
        enrollment_photo_path=enrollment_photo_path,
        access_code=generate_access_code(db),
        access_code_used=False,
        window_start=win_start,
        window_end=win_end,
        created_at=datetime.now(timezone.utc),
    )
    db.add(student)
    db.commit()
    db.refresh(student)
    return StudentAssignmentOut.model_validate(get_student_session_summary(db, student))


@router.put("/api/students/{student_id}", response_model=StudentAssignmentOut)
async def update_student_assignment(
    student_id: str,
    request: Request,
    db: OrmSession = Depends(get_db),
) -> StudentAssignmentOut:
    """Update a student assignment; rejects editing ID/name/question set once session has started."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")

    locked = has_student_started_session(db, student_id)
    content_type = request.headers.get("content-type", "").lower()
    new_photo_path: str | None = None
    if "multipart/form-data" in content_type:
        form = await request.form()
        new_id = str(form.get("student_id") or student.id).strip()
        new_name = str(form.get("name") or student.name).strip()
        new_qset = str(form.get("question_set_id") or student.question_set_id).strip()
        win_start_raw = form.get("window_start")
        win_end_raw = form.get("window_end")
        photo_upload = form.get("enrollment_photo")
        if photo_upload is not None and getattr(photo_upload, "filename", None):
            new_photo_path = _save_optional_student_photo(photo_upload, student.id)
    else:
        payload = await request.json()
        new_id = str(payload.get("student_id") if "student_id" in payload else student.id).strip()
        new_name = str(payload.get("name") if "name" in payload else student.name).strip()
        new_qset = str(payload.get("question_set_id") if "question_set_id" in payload else student.question_set_id).strip()
        win_start_raw = payload.get("window_start") if "window_start" in payload else "__UNCHANGED__"
        win_end_raw = payload.get("window_end") if "window_end" in payload else "__UNCHANGED__"

    if locked and (
        new_id != student.id
        or new_name != student.name
        or new_qset != student.question_set_id
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "assignment_locked",
                "message": "Student ID, name, and question set are locked after a session has started.",
            },
        )

    if not locked:
        if new_id and new_id != student.id:
            if db.get(Student, new_id) is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Student ID '{new_id}' already exists.",
                )
            student.id = new_id
        if new_name:
            student.name = new_name
        if new_qset:
            student.question_set_id = new_qset

    if new_photo_path is not None and not locked:
        student.enrollment_photo_path = new_photo_path
    if win_start_raw != "__UNCHANGED__":
        student.window_start = _parse_optional_iso(
            str(win_start_raw) if win_start_raw is not None else None,
            "window_start",
        )
    if win_end_raw != "__UNCHANGED__":
        student.window_end = _parse_optional_iso(
            str(win_end_raw) if win_end_raw is not None else None,
            "window_end",
        )
    if student.window_start and student.window_end and student.window_end <= student.window_start:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="window_end must be after window_start.",
        )

    db.commit()
    db.refresh(student)
    return StudentAssignmentOut.model_validate(get_student_session_summary(db, student))


@router.delete("/api/students/{student_id}")
def delete_student_assignment(student_id: str, db: OrmSession = Depends(get_db)) -> dict[str, str]:
    """Delete a student assignment if no sessions have started yet."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")
    if has_student_started_session(db, student_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete a student after a session has started (audit logs exist).",
        )
    db.delete(student)
    db.commit()
    return {"status": "deleted", "student_id": student_id}


@router.post("/api/students/{student_id}/regenerate-code", response_model=StudentAssignmentOut)
def regenerate_student_access_code(
    student_id: str,
    db: OrmSession = Depends(get_db),
) -> StudentAssignmentOut:
    """Issue a new one-time access code for a student (blocked while a session is active)."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")
    summary = get_student_session_summary(db, student)
    if summary.get("session_status") == "active":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot regenerate access code while a session is active.",
        )
    student.access_code = generate_access_code(db)
    student.access_code_used = False
    db.commit()
    db.refresh(student)
    return StudentAssignmentOut.model_validate(get_student_session_summary(db, student))


@router.post("/api/students/import")
async def bulk_import_students_csv(
    file: UploadFile = File(...),
    db: OrmSession = Depends(get_db),
) -> dict[str, int]:
    """Bulk-import student_id, name, question_set_id CSV using shared import_roster logic."""
    raw = await file.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail="CSV file too large.")
    try:
        csv_text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="CSV file must be UTF-8 encoded.",
        ) from exc
    return import_roster_csv_text(csv_text, db)
