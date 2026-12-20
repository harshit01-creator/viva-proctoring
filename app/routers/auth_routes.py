"""Login and logout endpoints for instructor authentication."""

from __future__ import annotations

import html
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from app.auth import (
    INSTRUCTOR_COOKIE_NAME,
    SESSION_EXPIRY_SECONDS,
    check_and_attempt_instructor_login,
    revoke_instructor_cookie,
)

router = APIRouter(tags=["auth"])
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _sanitize_next_path(raw_next: str | None) -> str:
    """Ensure post-login redirect stays strictly on this local origin."""
    candidate = (raw_next or "").strip()
    if not candidate or not candidate.startswith("/") or candidate.startswith("//"):
        return "/dashboard"
    return candidate


def _render_login_html(next_path: str, error_msg: str = "") -> str:
    """Render offline login HTML page with optional escaped error message."""
    tpl = (STATIC_DIR / "login.html").read_text(encoding="utf-8")
    rendered = tpl.replace("__NEXT_PATH__", html.escape(_sanitize_next_path(next_path)))
    rendered = rendered.replace("__ERROR_MESSAGE__", html.escape(error_msg))
    if error_msg:
        rendered = rendered.replace('class="error-box"', 'class="error-box" style="display:block;"')
    return rendered


@router.get("/login", response_class=HTMLResponse)
def login_page(next: str = "/dashboard") -> HTMLResponse:
    """Serve the offline instructor login page."""
    return HTMLResponse(content=_render_login_html(next))


@router.post("/login")
async def login_submit(request: Request) -> Response:
    """Authenticate instructor password, issue signed HttpOnly/SameSite=Strict cookie (8h)."""
    content_type = request.headers.get("content-type", "").lower()
    is_json = "application/json" in content_type

    if is_json:
        payload = await request.json()
        password = str(payload.get("password") or "")
        next_path = _sanitize_next_path(payload.get("next"))
    else:
        form = await request.form()
        password = str(form.get("password") or "")
        next_path = _sanitize_next_path(str(form.get("next") or "/dashboard"))

    try:
        cookie_val = check_and_attempt_instructor_login(request, password)
    except HTTPException as exc:
        if not is_json:
            return HTMLResponse(
                content=_render_login_html(next_path, str(exc.detail)),
                status_code=exc.status_code,
            )
        raise

    if is_json:
        response: Response = JSONResponse(
            content={"status": "ok", "next": next_path},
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
    return response


@router.post("/logout")
def logout_submit(request: Request) -> Response:
    """Revoke active instructor cookie and redirect to /login (or JSON ok)."""
    revoke_instructor_cookie(request.cookies.get(INSTRUCTOR_COOKIE_NAME))
    accept = (request.headers.get("accept") or "").lower()
    if "application/json" in accept and "text/html" not in accept:
        resp: Response = JSONResponse(content={"status": "logged_out"})
    else:
        resp = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    resp.delete_cookie(key=INSTRUCTOR_COOKIE_NAME, path="/")
    return resp
