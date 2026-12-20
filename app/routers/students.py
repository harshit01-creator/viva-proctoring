"""Instructor endpoints and HTML page for student assignments, reference photos, hashed codes, and re-access."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse
from sqlalchemy.orm import Session as OrmSession

from app.assignments import (
    get_student_session_summary,
    grant_student_reaccess,
    has_student_started_session,
    import_roster_csv_text,
    prepare_access_code,
)
from app.auth import require_instructor
from app.database import get_db
from app.flow import get_available_question_sets
from app.identity import decode_image, load_identity_config, validate_reference_face
from app.models import Session, Student
from app.schemas import QuestionSetOut, StudentAssignmentOut

router = APIRouter(tags=["students"], dependencies=[Depends(require_instructor)])
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
MAX_STUDENT_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_REF_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
ALLOWED_REF_MIME = frozenset({"image/jpeg", "image/jpg", "image/png"})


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


def _validate_and_save_reference_photo(upload: UploadFile | None, student_id: str) -> str:
    """Require a JPEG/PNG reference photo containing exactly one clear face and persist it."""
    if upload is None or not getattr(upload, "filename", None):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Reference photo (JPEG/PNG with one clear face) is required.",
        )

    suffix = Path(upload.filename or "").suffix.lower()
    content_type = (upload.content_type or "").lower().split(";")[0].strip()
    if suffix not in ALLOWED_REF_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Reference photo must be JPEG or PNG.",
        )
    if content_type and content_type != "application/octet-stream" and content_type not in ALLOWED_REF_MIME:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported reference photo media type '{content_type}'. Use JPEG or PNG.",
        )

    raw = upload.file.read(MAX_STUDENT_UPLOAD_BYTES + 1)
    if len(raw) > MAX_STUDENT_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Reference photo exceeds 10 MB limit.",
        )
    if not raw or decode_image(raw) is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Reference photo could not be decoded as JPEG/PNG.",
        )

    cfg = load_identity_config()
    face_check = validate_reference_face(raw, config=cfg)
    if not face_check["valid"]:
        reason = face_check["reason"]
        if reason == "no_face":
            msg = "Reference photo rejected: no clear face detected."
        elif reason == "multiple_faces":
            msg = f"Reference photo rejected: several faces detected ({face_check['face_count']}); upload one face only."
        else:
            msg = f"Reference photo rejected: {reason}."
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": f"reference_{reason}", "message": msg, "face_count": face_check["face_count"]},
        )

    uploads_dir = Path(cfg.uploads_dir)
    uploads_dir.mkdir(parents=True, exist_ok=True)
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
    """List all student assignments (never returning plaintext access codes)."""
    students = db.query(Student).order_by(Student.id.asc()).all()
    return [
        StudentAssignmentOut.model_validate(get_student_session_summary(db, stu))
        for stu in students
    ]


@router.get("/api/students/{student_id}/photo")
def get_student_reference_photo(student_id: str, db: OrmSession = Depends(get_db)) -> FileResponse:
    """Serve the instructor-uploaded reference photo for preview on /dashboard/students."""
    student = db.get(Student, student_id)
    if student is None or not student.enrollment_photo_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Reference photo not found.")
    target = Path(student.enrollment_photo_path)
    if not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Reference photo file missing.")
    media = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(target, media_type=media)


@router.post("/api/students", response_model=StudentAssignmentOut, status_code=status.HTTP_201_CREATED)
async def create_student_assignment(
    request: Request,
    db: OrmSession = Depends(get_db),
) -> StudentAssignmentOut:
    """Create a student assignment with required 1-face reference photo and hashed access code."""
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" not in content_type:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="multipart/form-data with a JPEG/PNG reference photo (enrollment_photo) is required.",
        )

    form = await request.form()
    student_id = str(form.get("student_id") or "").strip()
    name = str(form.get("name") or "").strip()
    question_set_id = str(form.get("question_set_id") or "dbms-quick").strip() or "dbms-quick"
    custom_code = str(form.get("access_code") or "").strip() or None
    window_start_raw = str(form.get("window_start") or "")
    window_end_raw = str(form.get("window_end") or "")
    raw_max_attempts = str(form.get("max_attempts") or "2").strip()
    photo_upload = form.get("enrollment_photo")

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

    try:
        max_attempts = int(raw_max_attempts)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="max_attempts must be an integer.",
        ) from exc
    if max_attempts < 1 or max_attempts > 10:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="max_attempts must be between 1 and 10.",
        )

    win_start = _parse_optional_iso(window_start_raw, "window_start")
    win_end = _parse_optional_iso(window_end_raw, "window_end")
    if win_start and win_end and win_end <= win_start:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="window_end must be after window_start.",
        )

    enrollment_photo_path = _validate_and_save_reference_photo(
        photo_upload if hasattr(photo_upload, "file") else None,
        student_id,
    )
    plain_code, code_hash = prepare_access_code(db, custom_code=custom_code)

    student = Student(
        id=student_id,
        name=name,
        question_set_id=question_set_id,
        enrollment_photo_path=enrollment_photo_path,
        access_code=None,
        access_code_hash=code_hash,
        access_code_used=False,
        access_code_revoked=False,
        max_attempts=max_attempts,
        current_attempt_number=1,
        failed_face_attempts=0,
        face_locked=False,
        window_start=win_start,
        window_end=win_end,
        created_at=datetime.now(timezone.utc),
    )
    db.add(student)
    db.commit()
    db.refresh(student)

    summary = get_student_session_summary(db, student)
    summary["issued_access_code"] = plain_code
    return StudentAssignmentOut.model_validate(summary)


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
    raw_max_attempts: str | None = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        new_id = str(form.get("student_id") or student.id).strip()
        new_name = str(form.get("name") or student.name).strip()
        new_qset = str(form.get("question_set_id") or student.question_set_id).strip()
        win_start_raw = form.get("window_start")
        win_end_raw = form.get("window_end")
        if "max_attempts" in form and str(form.get("max_attempts") or "").strip():
            raw_max_attempts = str(form.get("max_attempts")).strip()
        photo_upload = form.get("enrollment_photo")
        if photo_upload is not None and getattr(photo_upload, "filename", None):
            new_photo_path = _validate_and_save_reference_photo(photo_upload, student.id)
    else:
        payload = await request.json()
        new_id = str(payload.get("student_id") if "student_id" in payload else student.id).strip()
        new_name = str(payload.get("name") if "name" in payload else student.name).strip()
        new_qset = str(payload.get("question_set_id") if "question_set_id" in payload else student.question_set_id).strip()
        win_start_raw = payload.get("window_start") if "window_start" in payload else "__UNCHANGED__"
        win_end_raw = payload.get("window_end") if "window_end" in payload else "__UNCHANGED__"
        if "max_attempts" in payload and payload.get("max_attempts") is not None:
            raw_max_attempts = str(payload.get("max_attempts")).strip()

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
        if new_photo_path is not None:
            student.enrollment_photo_path = new_photo_path

    if raw_max_attempts is not None:
        try:
            max_att = int(raw_max_attempts)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Invalid max_attempts.") from exc
        if max_att < int(student.current_attempt_number or 1) or max_att > 10:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"max_attempts must be between {student.current_attempt_number} and 10.",
            )
        student.max_attempts = max_att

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
    """Delete a student assignment if no non-blocked sessions have started."""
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


async def _set_or_regen_code_impl(
    student_id: str,
    custom_code: str | None,
    db: OrmSession,
) -> StudentAssignmentOut:
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")
    if db.query(Session.id).filter(Session.student_id == student.id, Session.status == "active").first() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot change access code while a session is active.",
        )
    if student.access_code_used:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This attempt's code was already used. Use 'Grant re-access' to issue a new attempt.",
        )
    plain_code, code_hash = prepare_access_code(db, custom_code=custom_code, exclude_student_id=student.id)
    student.access_code = None
    student.access_code_hash = code_hash
    student.access_code_revoked = False
    db.commit()
    db.refresh(student)
    summary = get_student_session_summary(db, student)
    summary["issued_access_code"] = plain_code
    return StudentAssignmentOut.model_validate(summary)


@router.post("/api/students/{student_id}/set-code", response_model=StudentAssignmentOut)
async def set_student_access_code(
    student_id: str,
    request: Request,
    db: OrmSession = Depends(get_db),
) -> StudentAssignmentOut:
    """Set an instructor-chosen custom access code (6-12 alnum) for the current unused attempt."""
    payload = await request.json()
    raw_code = str(payload.get("access_code") or "").strip()
    if not raw_code:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="access_code is required for set-code.",
        )
    return await _set_or_regen_code_impl(student_id, raw_code, db)


@router.post("/api/students/{student_id}/regenerate-code", response_model=StudentAssignmentOut)
async def regenerate_student_access_code(
    student_id: str,
    db: OrmSession = Depends(get_db),
) -> StudentAssignmentOut:
    """Generate a new random hashed access code for the current unused attempt."""
    return await _set_or_regen_code_impl(student_id, None, db)


@router.post("/api/students/{student_id}/revoke-code", response_model=StudentAssignmentOut)
def revoke_student_access_code(
    student_id: str,
    db: OrmSession = Depends(get_db),
) -> StudentAssignmentOut:
    """Revoke the current access code so it can no longer be used."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")
    student.access_code = None
    student.access_code_hash = None
    student.access_code_revoked = True
    db.commit()
    db.refresh(student)
    return StudentAssignmentOut.model_validate(get_student_session_summary(db, student))


@router.post("/api/students/{student_id}/grant-reaccess", response_model=StudentAssignmentOut)
async def grant_reaccess_endpoint(
    student_id: str,
    request: Request,
    db: OrmSession = Depends(get_db),
) -> StudentAssignmentOut:
    """Grant an additional numbered attempt with a mandatory reason and new hashed code."""
    payload = await request.json()
    reason = str(payload.get("reason") or "")
    custom_code = str(payload.get("access_code") or "").strip() or None
    student, plain_code = grant_student_reaccess(
        db,
        student_id=student_id,
        reason=reason,
        custom_code=custom_code,
    )
    summary = get_student_session_summary(db, student)
    summary["issued_access_code"] = plain_code
    return StudentAssignmentOut.model_validate(summary)


@router.post("/api/students/{student_id}/unlock", response_model=StudentAssignmentOut)
def unlock_student_face_lock(
    student_id: str,
    db: OrmSession = Depends(get_db),
) -> StudentAssignmentOut:
    """Clear 3-failure face lock so the candidate can verify again."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")
    student.face_locked = False
    student.failed_face_attempts = 0
    db.commit()
    db.refresh(student)
    return StudentAssignmentOut.model_validate(get_student_session_summary(db, student))


@router.post("/api/students/import")
async def bulk_import_students_csv(
    file: UploadFile = File(...),
    db: OrmSession = Depends(get_db),
) -> dict[str, object]:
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
