"""Front page and login/logout endpoints for instructor and student portals."""

from __future__ import annotations

import html
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from sqlalchemy.orm import Session as OrmSession

from app.auth import (
    INSTRUCTOR_COOKIE_NAME,
    SESSION_EXPIRY_SECONDS,
    STUDENT_COOKIE_NAME,
    STUDENT_SESSION_EXPIRY_SECONDS,
    check_and_attempt_instructor_login,
    check_and_attempt_student_login,
    revoke_instructor_cookie,
    revoke_student_cookie,
    verify_instructor_cookie,
    verify_student_cookie,
)
from app.database import get_db

router = APIRouter(tags=["auth"])
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _sanitize_next_path(raw_next: str | None) -> str:
    """Ensure post-login redirect stays strictly on this local origin."""
    candidate = (raw_next or "").strip()
    if not candidate or not candidate.startswith("/") or candidate.startswith("//"):
        return "/dashboard"
    return candidate


def _render_home_html(
    request: Request,
    *,
    next_path: str = "/dashboard",
    instructor_error: str = "",
    student_error: str = "",
    instructor_username_prefill: str = "",
    student_username_prefill: str = "",
) -> str:
    """Render offline front page '/' with both login cards and active-session banner if signed in."""
    tpl = (STATIC_DIR / "home.html").read_text(encoding="utf-8")

    instr_payload = verify_instructor_cookie(request.cookies.get(INSTRUCTOR_COOKIE_NAME))
    stu_payload = verify_student_cookie(request.cookies.get(STUDENT_COOKIE_NAME))

    continue_class = ""
    continue_text = ""
    continue_url = "/"
    active_role_label = ""
    if instr_payload is not None:
        continue_class = "visible"
        continue_text = "Continue as instructor"
        continue_url = "/dashboard"
        active_role_label = f"Instructor ({instr_payload.get('username') or 'instructor'})"
    elif stu_payload is not None:
        continue_class = "visible"
        continue_text = "Continue as student"
        continue_url = "/student"
        active_role_label = f"Student ({stu_payload.get('student_id')})"

    replacements = {
        "__CONTINUE_CLASS__": continue_class,
        "__CONTINUE_TEXT__": html.escape(continue_text),
        "__CONTINUE_URL__": html.escape(continue_url),
        "__ACTIVE_ROLE_LABEL__": html.escape(active_role_label),
        "__NEXT_PATH__": html.escape(_sanitize_next_path(next_path)),
        "__INSTRUCTOR_ERROR__": html.escape(instructor_error),
        "__INSTRUCTOR_ERROR_CLASS__": "visible" if instructor_error else "",
        "__STUDENT_ERROR__": html.escape(student_error),
        "__STUDENT_ERROR_CLASS__": "visible" if student_error else "",
        "__INSTRUCTOR_USERNAME_PREFILL__": html.escape(instructor_username_prefill),
        "__STUDENT_USERNAME_PREFILL__": html.escape(student_username_prefill),
    }
    rendered = tpl
    for key, val in replacements.items():
        rendered = rendered.replace(key, val)
    return rendered


def _render_login_html(next_path: str, error_msg: str = "") -> str:
    """Render offline instructor login HTML page with optional escaped error message."""
    tpl = (STATIC_DIR / "login.html").read_text(encoding="utf-8")
    rendered = tpl.replace("__NEXT_PATH__", html.escape(_sanitize_next_path(next_path)))
    rendered = rendered.replace("__ERROR_MESSAGE__", html.escape(error_msg))
    if error_msg:
        rendered = rendered.replace('class="error-box"', 'class="error-box" style="display:block;"')
    return rendered


@router.get("/", response_class=HTMLResponse)
def home_page(request: Request, next: str = "/dashboard") -> HTMLResponse:
    """Serve the offline front page with Instructor and Student login cards."""
    return HTMLResponse(content=_render_home_html(request, next_path=next))


@router.get("/login", response_class=HTMLResponse)
def login_page(next: str = "/dashboard") -> HTMLResponse:
    """Serve the offline instructor login page."""
    return HTMLResponse(content=_render_login_html(next))


@router.post("/login")
async def login_submit(request: Request) -> Response:
    """Authenticate instructor username + password, issue HttpOnly/SameSite=Strict 8h cookie."""
    content_type = request.headers.get("content-type", "").lower()
    is_json = "application/json" in content_type

    if is_json:
        payload = await request.json()
        username = str(payload["username"]) if "username" in payload and payload["username"] is not None else None
        password = str(payload.get("password") or "")
        next_path = _sanitize_next_path(payload.get("next"))
        portal = "json"
    else:
        form = await request.form()
        username = str(form.get("username") or "")
        password = str(form.get("password") or "")
        next_path = _sanitize_next_path(str(form.get("next") or "/dashboard"))
        portal = str(form.get("portal") or "")

    try:
        cookie_val = check_and_attempt_instructor_login(
            request, password, submitted_username=username
        )
    except HTTPException as exc:
        if not is_json:
            if portal == "home":
                return HTMLResponse(
                    content=_render_home_html(
                        request,
                        next_path=next_path,
                        instructor_error=str(exc.detail),
                        instructor_username_prefill=username or "",
                    ),
                    status_code=exc.status_code,
                )
            return HTMLResponse(
                content=_render_login_html(next_path, str(exc.detail)),
                status_code=exc.status_code,
            )
        raise

    if is_json:
        response: Response = JSONResponse(
            content={"status": "ok", "role": "instructor", "next": next_path},
            status_code=status.HTTP_200_OK,
        )
    else:
        response = RedirectResponse(url=next_path, status_code=status.HTTP_303_SEE_OTHER)

    response.set_cookie(
        key=INSTRUCTOR_COOKIE_NAME,
        value=cookie_val,
        httponly=True,
        samesite="strict",
        max_age=SESSION_EXPIRY_SECONDS,
        path="/",
    )
    response.delete_cookie(key=STUDENT_COOKIE_NAME, path="/")
    return response


@router.post("/login/student")
async def student_login_submit(
    request: Request,
    db: OrmSession = Depends(get_db),
) -> Response:
    """Authenticate student ID against roster (any password accepted & discarded), issue 4h student cookie."""
    content_type = request.headers.get("content-type", "").lower()
    is_json = "application/json" in content_type

    if is_json:
        payload = await request.json()
        raw_username = str(payload.get("username") if payload.get("username") is not None else (payload.get("student_id") or ""))
        raw_password = str(payload.get("password") or "")
    else:
        form = await request.form()
        raw_username = str(form.get("username") or form.get("student_id") or "")
        raw_password = str(form.get("password") or "")

    try:
        cookie_val, student = check_and_attempt_student_login(
            request, db, raw_username, raw_password
        )
    except HTTPException as exc:
        if not is_json:
            return HTMLResponse(
                content=_render_home_html(
                    request,
                    student_error=str(exc.detail),
                    student_username_prefill=raw_username.strip(),
                ),
                status_code=exc.status_code,
            )
        raise

    if is_json:
        response: Response = JSONResponse(
            content={"status": "ok", "role": "student", "student_id": student.id, "next": "/student"},
            status_code=status.HTTP_200_OK,
        )
    else:
        response = RedirectResponse(url="/student", status_code=status.HTTP_303_SEE_OTHER)

    response.set_cookie(
        key=STUDENT_COOKIE_NAME,
        value=cookie_val,
        httponly=True,
        samesite="strict",
        max_age=STUDENT_SESSION_EXPIRY_SECONDS,
        path="/",
    )
    response.delete_cookie(key=INSTRUCTOR_COOKIE_NAME, path="/")
    return response


@router.post("/logout")
def logout_submit(request: Request) -> Response:
    """Revoke active instructor and/or student cookies and redirect to '/' (or JSON ok)."""
    revoke_instructor_cookie(request.cookies.get(INSTRUCTOR_COOKIE_NAME))
    revoke_student_cookie(request.cookies.get(STUDENT_COOKIE_NAME))
    accept = (request.headers.get("accept") or "").lower()
    if "application/json" in accept and "text/html" not in accept:
        resp: Response = JSONResponse(content={"status": "logged_out"})
    else:
        resp = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    resp.delete_cookie(key=INSTRUCTOR_COOKIE_NAME, path="/")
    resp.delete_cookie(key=STUDENT_COOKIE_NAME, path="/")
    return resp
