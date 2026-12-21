"""Instructor endpoints and HTML page for student assignments, reference photos, hashed codes, and re-access."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, Response
from sqlalchemy.orm import Session as OrmSession

from app.assignments import (
    get_student_delete_summary,
    get_student_session_summary,
    grant_student_reaccess,
    hard_delete_student,
    has_student_started_session,
    import_roster_csv_text,
)
from app.auth import require_instructor
from app.database import get_db
from app.default_questions import DEFAULT_VIVA_SET_ID
from app.flow import get_available_question_sets
from app.identity import decode_image, load_identity_config, validate_reference_face
from app.models import DeletionAuditLog, QuestionSet, Session, Student
from app.monitor import load_monitor_config
from app.pdf_importer import MAX_PDF_BYTES, PdfValidationError, parse_student_list_pdf
from app.question_sets import (
    compute_even_set_distribution,
    format_instructor_set_label,
    format_set_display,
    normalize_set_alias_token,
    resolve_effective_question_set,
    resolve_question_set,
)
from app.report import finalize_session_record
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
def list_question_sets(db: OrmSession = Depends(get_db)) -> list[QuestionSetOut]:
    """Return available question sets for assignment dropdowns."""
    return [QuestionSetOut.model_validate(item) for item in get_available_question_sets(db=db)]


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
    """Create a student assignment with required 1-face reference photo."""
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" not in content_type:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="multipart/form-data with a JPEG/PNG reference photo (enrollment_photo) is required.",
        )

    form = await request.form()
    student_id = str(form.get("student_id") or "").strip()
    name = str(form.get("name") or "").strip()
    raw_qset = str(form.get("question_set_id") or "").strip()
    if raw_qset:
        matched_qs = resolve_question_set(db, raw_qset)
        question_set_id = matched_qs.id if matched_qs is not None else raw_qset
    else:
        question_set_id = ""
    if not student_id or not name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="student_id and name are required.",
        )
    window_start_raw = str(form.get("window_start") or "")
    window_end_raw = str(form.get("window_end") or "")
    raw_max_attempts = str(form.get("max_attempts") or "2").strip()
    photo_upload = form.get("enrollment_photo")

    if not student_id or not name:
        pass  # checked above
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

    student = Student(
        id=student_id,
        name=name,
        question_set_id=question_set_id,
        enrollment_photo_path=enrollment_photo_path,
        attempt_used=False,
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
    raw_max_attempts: str | None = None

    has_qset_field = False
    if "multipart/form-data" in content_type:
        form = await request.form()
        new_id = str(form.get("student_id") or student.id).strip()
        new_name = str(form.get("name") or student.name).strip()
        has_qset_field = "question_set_id" in form
        new_qset = str(form.get("question_set_id") if has_qset_field else student.question_set_id).strip()
        win_start_raw = form.get("window_start")
        win_end_raw = form.get("window_end")
        if "max_attempts" in form and str(form.get("max_attempts") or "").strip():
            raw_max_attempts = str(form.get("max_attempts")).strip()
        raw_release = form.get("results_released") if "results_released" in form else "__UNCHANGED__"
        photo_upload = form.get("enrollment_photo")
        if photo_upload is not None and getattr(photo_upload, "filename", None):
            new_photo_path = _validate_and_save_reference_photo(photo_upload, student.id)
    else:
        payload = await request.json()
        new_id = str(payload.get("student_id") if "student_id" in payload else student.id).strip()
        new_name = str(payload.get("name") if "name" in payload else student.name).strip()
        has_qset_field = "question_set_id" in payload
        new_qset = str(payload.get("question_set_id") if has_qset_field else student.question_set_id).strip()
        win_start_raw = payload.get("window_start") if "window_start" in payload else "__UNCHANGED__"
        win_end_raw = payload.get("window_end") if "window_end" in payload else "__UNCHANGED__"
        if "max_attempts" in payload and payload.get("max_attempts") is not None:
            raw_max_attempts = str(payload.get("max_attempts")).strip()
        raw_release = payload.get("results_released") if "results_released" in payload else "__UNCHANGED__"

    if new_qset:
        matched_qs = resolve_question_set(db, new_qset)
        resolved_qset_id = matched_qs.id if matched_qs is not None else new_qset
    elif has_qset_field:
        resolved_qset_id = ""
    else:
        resolved_qset_id = student.question_set_id

    if locked and (
        new_id != student.id
        or new_name != student.name
        or resolved_qset_id != student.question_set_id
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
        if has_qset_field or new_qset:
            student.question_set_id = resolved_qset_id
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

    if raw_release != "__UNCHANGED__":
        if isinstance(raw_release, bool):
            student.results_released = raw_release
        else:
            student.results_released = str(raw_release).strip().lower() in ("1", "true", "yes", "on")

    db.commit()
    db.refresh(student)
    return StudentAssignmentOut.model_validate(get_student_session_summary(db, student))


@router.get("/api/students/{student_id}/delete-summary")
def get_delete_student_summary(
    student_id: str,
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Return deletion preview counts, active session status, and downloadable report URLs."""
    return get_student_delete_summary(
        db,
        student_id,
        uploads_dir=Path(load_identity_config().uploads_dir),
        incidents_dir=Path(load_monitor_config().incidents_dir),
    )


@router.post("/api/students/{student_id}/end-active-session")
def force_end_student_active_session(
    student_id: str,
    db: OrmSession = Depends(get_db),
) -> dict[str, str]:
    """Instructor action to immediately end an in-progress session for a student."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")
    active = (
        db.query(Session)
        .filter(Session.student_id == student_id, Session.status == "active")
        .order_by(Session.started_at.desc())
        .all()
    )
    if not active:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No active session in progress.")
    now = datetime.now(timezone.utc)
    ended_ids: list[str] = []
    for sess in active:
        sess.status = "completed"
        sess.ended_at = now
        finalize_session_record(db, sess)
        ended_ids.append(sess.id)
    db.commit()
    return {"status": "ended", "student_id": student_id, "session_id": ended_ids[0]}


@router.delete("/api/students/{student_id}")
async def delete_student_assignment(
    student_id: str,
    request: Request,
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Hard-delete a student (including locked students), all sessions/files, and log non-PII audit."""
    if db.get(Student, student_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")

    confirm_id = str(request.query_params.get("confirm_student_id") or "").strip()
    if not confirm_id:
        try:
            body_raw = await request.body()
            if body_raw:
                parsed = await request.json()
                if isinstance(parsed, dict):
                    confirm_id = str(parsed.get("confirm_student_id") or "").strip()
        except Exception:
            confirm_id = ""

    if confirm_id != student_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "confirmation_mismatch",
                "message": f"Type exact Student ID '{student_id}' to confirm permanent deletion.",
            },
        )

    return hard_delete_student(
        db,
        student_id,
        instructor="instructor",
        uploads_dir=Path(load_identity_config().uploads_dir),
        incidents_dir=Path(load_monitor_config().incidents_dir),
    )


@router.post("/api/students/bulk-delete")
async def bulk_delete_students(
    request: Request,
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Hard-delete multiple selected students atomically after typed ID confirmation."""
    payload = await request.json()
    raw_sids = payload.get("student_ids")
    if not isinstance(raw_sids, list) or not raw_sids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="student_ids list is required.",
        )
    student_ids = list(dict.fromkeys(str(s).strip() for s in raw_sids if str(s).strip()))
    if not student_ids:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="student_ids cannot be empty.")

    raw_confirm_ids = payload.get("confirm_student_ids")
    if isinstance(raw_confirm_ids, list):
        typed_ids = [str(s).strip() for s in raw_confirm_ids if str(s).strip()]
    else:
        confirm_text = str(payload.get("confirm_text") or "")
        import re as _re

        typed_ids = [tok.strip() for tok in _re.split(r"[\s,;]+", confirm_text) if tok.strip()]

    if set(typed_ids) != set(student_ids):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "confirmation_mismatch",
                "message": f"Type all selected Student IDs to confirm bulk deletion: {', '.join(student_ids)}",
            },
        )

    # Validate existence and ensure NO student has an in-progress session before deleting any.
    active_conflicts: list[dict[str, str]] = []
    for sid in student_ids:
        if db.get(Student, sid) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{sid}' not found.")
        active = (
            db.query(Session)
            .filter(Session.student_id == sid, Session.status == "active")
            .first()
        )
        if active is not None:
            active_conflicts.append({"student_id": sid, "active_session_id": active.id})

    if active_conflicts:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "session_in_progress",
                "message": "Session in progress. End it first.",
                "active_students": active_conflicts,
            },
        )

    uploads_dir = Path(load_identity_config().uploads_dir)
    incidents_dir = Path(load_monitor_config().incidents_dir)
    deleted_results = [
        hard_delete_student(
            db,
            sid,
            instructor="instructor",
            uploads_dir=uploads_dir,
            incidents_dir=incidents_dir,
        )
        for sid in student_ids
    ]
    return {
        "status": "deleted",
        "deleted_count": len(deleted_results),
        "student_ids": student_ids,
        "sessions_deleted": sum(r["sessions_deleted"] for r in deleted_results),
        "incidents_deleted": sum(r["incidents_deleted"] for r in deleted_results),
        "files_deleted": sum(r["files_deleted"] for r in deleted_results),
        "results": deleted_results,
    }


@router.get("/api/audit/deletions")
def list_deletion_audit_logs(
    limit: int = 100,
    db: OrmSession = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return privacy-safe deletion audit entries (newest first, instructor-only)."""
    safe_limit = max(1, min(500, int(limit)))
    rows = (
        db.query(DeletionAuditLog)
        .order_by(DeletionAuditLog.id.desc())
        .limit(safe_limit)
        .all()
    )
    return [
        {
            "id": row.id,
            "timestamp": row.timestamp.isoformat() if row.timestamp else "",
            "instructor": row.instructor,
            "student_id": row.student_id,
            "sessions_deleted": int(row.sessions_deleted or 0),
            "incidents_deleted": int(row.incidents_deleted or 0),
            "files_deleted": int(row.files_deleted or 0),
            "termination_reason": row.termination_reason,
        }
        for row in rows
    ]


@router.post("/api/students/{student_id}/grant-reaccess", response_model=StudentAssignmentOut)
async def grant_reaccess_endpoint(
    student_id: str,
    request: Request,
    db: OrmSession = Depends(get_db),
) -> StudentAssignmentOut:
    """Grant an additional numbered attempt with a mandatory reason."""
    payload = await request.json()
    reason = str(payload.get("reason") or "")
    student = grant_student_reaccess(
        db,
        student_id=student_id,
        reason=reason,
    )
    return StudentAssignmentOut.model_validate(get_student_session_summary(db, student))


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


@router.post("/api/students/{student_id}/release-results", response_model=StudentAssignmentOut)
async def toggle_student_results_released(
    student_id: str,
    request: Request,
    db: OrmSession = Depends(get_db),
) -> StudentAssignmentOut:
    """Toggle whether the student may view their viva scores on /student (default False)."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Student '{student_id}' not found.")
    payload = await request.json()
    if "released" in payload:
        released_val = bool(payload.get("released"))
    elif "results_released" in payload:
        released_val = bool(payload.get("results_released"))
    else:
        released_val = not bool(getattr(student, "results_released", False))
    student.results_released = released_val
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


@router.get("/api/students/csv-template")
def download_students_csv_template() -> Response:
    """Return a clean blank CSV template for instructor bulk student upload."""
    csv_body = "student_id,name,question_set_id,enrollment_photo_path\r\n"
    return Response(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="students_template.csv"'},
    )


@router.get("/api/uploads/{filename}")
def get_instructor_uploaded_file(filename: str) -> FileResponse:
    """Serve stored original PDFs or parse JSONs strictly to authenticated instructors."""
    safe_name = Path(filename).name
    if not safe_name or safe_name != filename or ".." in filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")
    uploads_dir = Path(load_identity_config().uploads_dir).resolve()
    target = (uploads_dir / safe_name).resolve()
    if target.parent != uploads_dir or not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Uploaded file not found.")
    media = "application/pdf" if target.suffix.lower() == ".pdf" else "application/json"
    return FileResponse(target, media_type=media, filename=safe_name)


@router.post("/api/students/pdf-preview")
async def preview_student_list_pdf(
    file: UploadFile = File(...),
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Parse an offline text-based student list PDF + embedded photos without saving rows yet."""
    raw = await file.read(MAX_PDF_BYTES + 1)
    id_cfg = load_identity_config()
    uploads_dir = Path(id_cfg.uploads_dir)
    try:
        preview = parse_student_list_pdf(
            raw,
            filename=file.filename,
            content_type=file.content_type,
            uploads_dir=uploads_dir,
        )
    except PdfValidationError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc

    available_sets = get_available_question_sets(db=db)
    enriched_rows: list[dict[str, Any]] = []
    for row in preview["rows"]:
        sid = row["student_id"]
        raw_qset = str(row.get("question_set_id") or "").strip()
        if raw_qset:
            matched_qs = resolve_question_set(db, raw_qset)
            is_auto = False
        else:
            matched_qs, is_auto = resolve_effective_question_set(db, "")
        if matched_qs is not None:
            resolved_qset = "" if is_auto else matched_qs.id
            _, set_version = format_set_display(matched_qs, matched_qs.id)
            set_label = format_instructor_set_label(matched_qs, matched_qs.id, is_auto=is_auto)
            set_valid = True
            unknown_set = False
            set_error = None
        else:
            resolved_qset = raw_qset
            set_label = raw_qset or "(unassigned)"
            set_version = 1
            set_valid = False
            unknown_set = True
            set_error = f"Unknown question set '{raw_qset or '(empty)'}'. Choose a saved set before saving."

        existing = db.get(Student, sid) if sid else None
        locked = has_student_started_session(db, sid) if existing is not None else False
        changes: list[str] = []
        if existing is not None:
            if row["name"] and row["name"] != existing.name:
                changes.append(f"name: '{existing.name}' -> '{row['name']}'")
            if set_valid and resolved_qset and resolved_qset != existing.question_set_id:
                changes.append(f"question_set_id: '{existing.question_set_id}' -> '{resolved_qset}'")
            if row["staged_photo_path"]:
                changes.append("enrollment_photo")
        enriched_rows.append(
            {
                **row,
                "raw_question_set": raw_qset,
                "question_set_id": resolved_qset,
                "question_set_label": set_label,
                "question_set_version": set_version,
                "set_valid": set_valid,
                "unknown_set": unknown_set,
                "set_error": set_error,
                "already_exists": existing is not None,
                "locked": locked,
                "existing_name": existing.name if existing else None,
                "existing_question_set_id": existing.question_set_id if existing else None,
                "changes": changes,
            }
        )

    preview["rows"] = enriched_rows
    preview["available_sets"] = available_sets
    preview["unknown_set_count"] = sum(1 for r in enriched_rows if r["unknown_set"])
    preview["stored_pdf_name"] = Path(preview["stored_pdf_path"]).name
    return preview


@router.post("/api/students/pdf-staging/{batch_id}/{row_index}/photo")
async def replace_staged_pdf_student_photo(
    batch_id: str,
    row_index: int,
    photo: UploadFile = File(...),
) -> dict[str, Any]:
    """Allow an instructor to replace an invalid or missing photo on the PDF review screen."""
    raw = await photo.read(MAX_STUDENT_UPLOAD_BYTES + 1)
    if len(raw) > MAX_STUDENT_UPLOAD_BYTES:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail="Image exceeds 10 MB.")
    id_cfg = load_identity_config()
    if decode_image(raw) is None:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Invalid image file.")
    face_res = validate_reference_face(raw, config=id_cfg)
    safe_batch = Path(batch_id).name
    staging_dir = Path(id_cfg.uploads_dir) / "pdf_staging" / safe_batch
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged_path = staging_dir / f"row_{int(row_index):03d}.jpg"
    staged_path.write_bytes(raw)
    import base64

    return {
        "staged_photo_path": staged_path.as_posix(),
        "photo_preview": f"data:image/jpeg;base64,{base64.b64encode(raw).decode('ascii')}",
        "face_valid": bool(face_res.get("valid", False)),
        "face_count": int(face_res.get("face_count", 0)),
        "face_reason": str(face_res.get("reason", "unknown")),
    }


@router.post("/api/students/pdf-commit")
async def commit_student_pdf_rows(
    request: Request,
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Save instructor-reviewed student PDF rows and validated reference photos into SQLite."""
    payload = await request.json()
    batch_id = str(payload.get("batch_id") or "").strip()
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="rows list is required to commit student PDF import.",
        )

    id_cfg = load_identity_config()
    uploads_dir = Path(id_cfg.uploads_dir).resolve()
    staging_root = (uploads_dir / "pdf_staging").resolve()

    created = 0
    updated = 0
    skipped = 0
    locked_skipped = 0
    unconfirmed_skipped = 0
    rejected_invalid_face = 0
    rejected_unknown_set = 0
    saved_ids: list[str] = []
    errors: list[str] = []
    now = datetime.now(timezone.utc)

    for row in rows:
        if not isinstance(row, dict) or row.get("skip"):
            skipped += 1
            continue
        sid = str(row.get("student_id") or "").strip()
        name = str(row.get("name") or "").strip()
        raw_qset = str(row.get("question_set_id") or "").strip()
        if not sid or not name:
            skipped += 1
            errors.append(f"Row missing student_id or name (sid={sid!r}).")
            continue
        if raw_qset:
            matched_qs = resolve_question_set(db, raw_qset)
            if matched_qs is None:
                rejected_unknown_set += 1
                errors.append(f"{sid}: unknown question set {raw_qset!r}.")
                continue
            qset = matched_qs.id
        else:
            qset = ""

        existing = db.get(Student, sid)
        if existing is not None:
            if has_student_started_session(db, sid):
                locked_skipped += 1
                continue
            if not row.get("confirm_update"):
                unconfirmed_skipped += 1
                continue

        staged_raw = str(row.get("staged_photo_path") or "").strip()
        staged_path = Path(staged_raw).resolve() if staged_raw else None
        if (
            staged_path is None
            or not staged_path.is_file()
            or (staging_root not in staged_path.parents)
        ):
            rejected_invalid_face += 1
            errors.append(f"{sid}: missing staged reference photo.")
            continue

        photo_bytes = staged_path.read_bytes()
        face_res = validate_reference_face(photo_bytes, config=id_cfg)
        if not face_res.get("valid"):
            rejected_invalid_face += 1
            errors.append(f"{sid}: face check failed ({face_res.get('reason')}).")
            continue

        dest = uploads_dir / f"{sid}_{uuid4().hex[:8]}_enroll.jpg"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(staged_path, dest)

        if existing is None:
            db.add(
                Student(
                    id=sid,
                    name=name,
                    question_set_id=qset,
                    enrollment_photo_path=dest.as_posix(),
                    attempt_used=False,
                    max_attempts=2,
                    current_attempt_number=1,
                    failed_face_attempts=0,
                    face_locked=False,
                    created_at=now,
                )
            )
            created += 1
        else:
            existing.name = name
            existing.question_set_id = qset
            existing.enrollment_photo_path = dest.as_posix()
            updated += 1
        saved_ids.append(sid)

    db.commit()
    return {
        "batch_id": batch_id,
        "created": created,
        "updated": updated,
        "skipped": skipped,
        "locked_skipped": locked_skipped,
        "unconfirmed_skipped": unconfirmed_skipped,
        "rejected_invalid_face": rejected_invalid_face,
        "rejected_unknown_set": rejected_unknown_set,
        "saved_ids": saved_ids,
        "errors": errors,
    }


def _resolve_bulk_target_sets(
    db: OrmSession,
    mode: str,
    question_set_id: str | None,
    set_ids: list[str] | None,
) -> list[QuestionSet]:
    """Validate and order target QuestionSet rows for bulk preview/commit."""
    if mode == "single":
        qs = resolve_question_set(db, question_set_id, fallback_set_id="set-1")
        if qs is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Question set '{question_set_id or 'set-1'}' not found.",
            )
        return [qs]

    if mode != "distribute":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Bulk mode must be 'single' or 'distribute'.",
        )

    if set_ids:
        resolved: list[QuestionSet] = []
        seen: set[str] = set()
        for raw_id in set_ids:
            qs = resolve_question_set(db, raw_id)
            if qs is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Question set '{raw_id}' not found.",
                )
            if qs.id not in seen:
                seen.add(qs.id)
                resolved.append(qs)
        if not resolved:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Select at least one valid question set to distribute across.",
            )
        return resolved

    # Default Set 1..N ordered canonically; exclude built-in default when uploaded sets exist.
    all_sets = db.query(QuestionSet).order_by(QuestionSet.id.asc()).all()
    non_default = [qs for qs in all_sets if qs.id != DEFAULT_VIVA_SET_ID]
    if non_default:
        return non_default
    if not all_sets:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No question sets exist yet. Create or upload Set 1..N first.",
        )
    return all_sets


@router.post("/api/students/bulk-assign/preview")
async def preview_bulk_assign_sets(
    request: Request,
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Compute a repeatable bulk or evenly distributed set assignment preview without writing to DB."""
    payload = await request.json()
    mode = str(payload.get("mode") or "single").strip().lower()
    raw_sids = payload.get("student_ids")
    if not isinstance(raw_sids, list) or not raw_sids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="student_ids list is required.",
        )
    clean_sids = [str(s).strip() for s in raw_sids if str(s).strip()]
    target_sets = _resolve_bulk_target_sets(
        db,
        mode=mode,
        question_set_id=payload.get("question_set_id"),
        set_ids=payload.get("set_ids") if isinstance(payload.get("set_ids"), list) else None,
    )
    seed = str(payload.get("seed") or "cohort-v1").strip() or "cohort-v1"

    students = db.query(Student).filter(Student.id.in_(clean_sids)).order_by(Student.id.asc()).all()
    by_sid = {s.id: s for s in students}
    editable_ids = [s.id for s in students if not has_student_started_session(db, s.id)]

    if mode == "single":
        proposed_map = {sid: target_sets[0].id for sid in editable_ids}
    else:
        proposed_map = compute_even_set_distribution(
            editable_ids,
            [qs.id for qs in target_sets],
            seed=seed,
        )

    set_lookup = {qs.id: qs for qs in db.query(QuestionSet).all()}
    preview_rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {qs.id: 0 for qs in target_sets}

    for sid in sorted(set(clean_sids), key=str):
        stu = by_sid.get(sid)
        if stu is None:
            continue
        locked = sid not in editable_ids
        cur_id = stu.question_set_id
        if cur_id:
            cur_display = format_instructor_set_label(set_lookup.get(cur_id), cur_id, is_auto=False)
        else:
            eff_cur, eff_auto = resolve_effective_question_set(db, "")
            cur_display = format_instructor_set_label(eff_cur, eff_cur.id if eff_cur else "", is_auto=eff_auto)
        prop_id = cur_id if locked else proposed_map[sid]
        prop_display = format_instructor_set_label(set_lookup.get(prop_id), prop_id, is_auto=False) if prop_id else cur_display
        if not locked and prop_id in counts:
            counts[prop_id] += 1
        preview_rows.append(
            {
                "student_id": sid,
                "name": stu.name,
                "locked": locked,
                "current_set_id": cur_id,
                "current_set_label": cur_display,
                "proposed_set_id": prop_id,
                "proposed_set_label": prop_display,
                "will_change": (not locked) and (prop_id != cur_id),
            }
        )

    return {
        "mode": mode,
        "seed": seed,
        "target_sets": [{"id": qs.id, "label": format_set_display(qs, qs.id)[0]} for qs in target_sets],
        "distribution_counts": counts,
        "rows": preview_rows,
    }


@router.post("/api/students/bulk-assign/commit")
async def commit_bulk_assign_sets(
    request: Request,
    db: OrmSession = Depends(get_db),
) -> dict[str, Any]:
    """Apply confirmed bulk set assignments, skipping/blocking any student whose session started."""
    payload = await request.json()
    assignments = payload.get("assignments")
    if not isinstance(assignments, list) or not assignments:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="assignments list is required.",
        )

    updated = 0
    locked_skipped: list[str] = []
    missing_students: list[str] = []
    updated_map: dict[str, str] = {}

    for item in assignments:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("student_id") or "").strip()
        raw_qset = str(item.get("question_set_id") or "").strip()
        if not sid:
            continue
        stu = db.get(Student, sid)
        if stu is None:
            missing_students.append(sid)
            continue
        if has_student_started_session(db, sid):
            locked_skipped.append(sid)
            continue
        qs = resolve_question_set(db, raw_qset)
        if qs is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Question set '{raw_qset}' not found.",
            )
        stu.question_set_id = qs.id
        updated += 1
        updated_map[sid] = qs.id

    db.commit()
    return {
        "updated": updated,
        "locked_skipped": locked_skipped,
        "missing_students": missing_students,
        "assignments": updated_map,
    }
