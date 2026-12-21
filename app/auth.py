"""Role-based cookie authentication (instructor & student), rate limiting, and session token guards."""

from __future__ import annotations

import base64
import hmac
import hashlib
import json
import os
import secrets
import threading
import time
from collections import deque
from typing import Any

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session as OrmSession

from app.database import get_db
from app.models import Session as SessionModel, Student

INSTRUCTOR_COOKIE_NAME = "viva_instructor_session"
STUDENT_COOKIE_NAME = "viva_student_session"
SESSION_EXPIRY_SECONDS = 8 * 3600  # 8 hours (instructor)
STUDENT_SESSION_EXPIRY_SECONDS = 4 * 3600  # 4 hours (student)
LOGIN_MAX_FAILURES = 5
LOGIN_WINDOW_SECONDS = 60.0
STUDENT_LOGIN_MAX_FAILURES = 10
STUDENT_LOGIN_WINDOW_SECONDS = 60.0

_EPHEMERAL_SECRET = secrets.token_bytes(32)
_auth_lock = threading.Lock()
_failed_login_attempts: dict[str, deque[float]] = {}
_failed_student_login_attempts: dict[str, deque[float]] = {}
_revoked_jtis: set[str] = set()


def reset_login_rate_limiter() -> None:
    """Clear login rate-limiter buckets and revoked tokens (for isolated tests)."""
    with _auth_lock:
        _failed_login_attempts.clear()
        _failed_student_login_attempts.clear()
        _revoked_jtis.clear()


def is_dev_mode() -> bool:
    """Return True when local rehearsal mode VIVA_DEV_MODE=1 is active."""
    return os.environ.get("VIVA_DEV_MODE", "").strip() == "1"


def get_configured_instructor_username() -> str:
    """Read instructor username from VIVA_INSTRUCTOR_USERNAME (default 'instructor')."""
    return os.environ.get("VIVA_INSTRUCTOR_USERNAME", "").strip() or "instructor"


def get_configured_instructor_password() -> str:
    """Read the instructor password from VIVA_INSTRUCTOR_PASSWORD."""
    return os.environ.get("VIVA_INSTRUCTOR_PASSWORD", "").strip()


def validate_startup_security_config() -> None:
    """Refuse startup unless VIVA_INSTRUCTOR_PASSWORD is set (or VIVA_DEV_MODE=1)."""
    if not get_configured_instructor_password() and not is_dev_mode():
        raise RuntimeError(
            "Startup blocked: VIVA_INSTRUCTOR_PASSWORD environment variable is required "
            "(unless VIVA_DEV_MODE=1 is set for local rehearsal)."
        )


def _get_signing_secret() -> bytes:
    """Return configured HMAC secret bytes or process-ephemeral secret."""
    configured = os.environ.get("VIVA_SESSION_SECRET", "").strip()
    return configured.encode("utf-8") if configured else _EPHEMERAL_SECRET


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(encoded: str) -> bytes:
    pad = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + pad)


def _sign_payload(payload: dict[str, Any]) -> str:
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(_get_signing_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def _verify_signed_payload(token: str | None) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    parts = token.split(".", 1)
    if len(parts) != 2:
        return None
    payload_b64, sig_b64 = parts
    expected_sig = hmac.new(
        _get_signing_secret(), payload_b64.encode("ascii"), hashlib.sha256
    ).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(actual_sig, expected_sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None

    exp = int(payload.get("exp") or 0)
    if exp <= int(time.time()):
        return None
    jti = str(payload.get("jti") or "")
    with _auth_lock:
        if jti and jti in _revoked_jtis:
            return None
    return payload


def create_instructor_session_token(
    ttl_seconds: int = SESSION_EXPIRY_SECONDS,
    username: str | None = None,
) -> str:
    """Mint a signed HMAC-SHA256 instructor cookie token with role='instructor' and 8h expiry."""
    resolved_user = (username or get_configured_instructor_username()).strip() or "instructor"
    return _sign_payload(
        {
            "role": "instructor",
            "sub": "instructor",
            "username": resolved_user,
            "exp": int(time.time()) + int(ttl_seconds),
            "jti": secrets.token_hex(12),
        }
    )


def create_student_session_token(
    student_id: str,
    ttl_seconds: int = STUDENT_SESSION_EXPIRY_SECONDS,
) -> str:
    """Mint a signed HMAC-SHA256 student cookie token with role='student' and 4h expiry."""
    clean_sid = student_id.strip()
    return _sign_payload(
        {
            "role": "student",
            "sub": clean_sid,
            "student_id": clean_sid,
            "exp": int(time.time()) + int(ttl_seconds),
            "jti": secrets.token_hex(12),
        }
    )


def verify_instructor_cookie(token: str | None) -> dict[str, Any] | None:
    """Verify signed instructor cookie and confirm role='instructor'."""
    payload = _verify_signed_payload(token)
    if payload is None:
        return None
    if payload.get("role") != "instructor" or payload.get("sub") != "instructor":
        return None
    return payload


def verify_student_cookie(token: str | None) -> dict[str, Any] | None:
    """Verify signed student cookie and confirm role='student' with non-empty student_id."""
    payload = _verify_signed_payload(token)
    if payload is None:
        return None
    if payload.get("role") != "student":
        return None
    sid = str(payload.get("student_id") or "").strip()
    if not sid:
        return None
    return payload


def revoke_instructor_cookie(token: str | None) -> None:
    """Revoke an instructor session token on logout."""
    payload = verify_instructor_cookie(token)
    if payload and payload.get("jti"):
        with _auth_lock:
            _revoked_jtis.add(str(payload["jti"]))


def revoke_student_cookie(token: str | None) -> None:
    """Revoke a student session token on logout."""
    payload = verify_student_cookie(token)
    if payload and payload.get("jti"):
        with _auth_lock:
            _revoked_jtis.add(str(payload["jti"]))


def _client_rate_key(request: Request) -> str:
    """Derive per-client key for login failure rate limiting."""
    if request.client and request.client.host:
        return str(request.client.host)
    return "unknown"


def check_and_attempt_instructor_login(
    request: Request,
    submitted_password: str,
    submitted_username: str | None = None,
) -> str:
    """Validate instructor username + password with 5/min per-(IP, username) limit."""
    configured_pw = get_configured_instructor_password()
    configured_user = get_configured_instructor_username()
    if not configured_pw:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="VIVA_INSTRUCTOR_PASSWORD is not configured on the server.",
        )

    effective_user = configured_user if submitted_username is None else submitted_username.strip()
    rate_key = f"{_client_rate_key(request)}::{effective_user.lower()}"
    now = time.monotonic()
    cutoff = now - LOGIN_WINDOW_SECONDS

    with _auth_lock:
        bucket = _failed_login_attempts.setdefault(rate_key, deque())
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= LOGIN_MAX_FAILURES:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed login attempts (limit: 5 per minute). Try again shortly.",
            )

    user_ok = hmac.compare_digest(effective_user.encode("utf-8"), configured_user.encode("utf-8"))
    pw_ok = hmac.compare_digest(submitted_password.encode("utf-8"), configured_pw.encode("utf-8"))
    matched = user_ok and pw_ok
    with _auth_lock:
        bucket = _failed_login_attempts.setdefault(rate_key, deque())
        if not matched:
            bucket.append(now)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password",
            )
        bucket.clear()

    return create_instructor_session_token(username=configured_user)


def check_and_attempt_student_login(
    request: Request,
    db: OrmSession,
    student_id: str,
    submitted_password: str = "",
) -> tuple[str, Student]:
    """Authenticate student ID only against roster (password ignored/never stored/logged), 10/min per IP."""
    _ = submitted_password  # Password field is UI-only and never stored or logged.
    ip_key = _client_rate_key(request)
    now = time.monotonic()
    cutoff = now - STUDENT_LOGIN_WINDOW_SECONDS

    with _auth_lock:
        bucket = _failed_student_login_attempts.setdefault(ip_key, deque())
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= STUDENT_LOGIN_MAX_FAILURES:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed student login attempts (limit: 10 per minute). Try again shortly.",
            )

    clean_sid = student_id.strip()
    student = db.get(Student, clean_sid) if clean_sid else None
    if student is None:
        with _auth_lock:
            bucket = _failed_student_login_attempts.setdefault(ip_key, deque())
            bucket.append(now)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Student ID not found. Ask your instructor.",
        )

    return create_student_session_token(student.id), student


def get_current_student_id(request: Request) -> str | None:
    """Return authenticated student_id strictly from the signed student cookie, or None."""
    payload = verify_student_cookie(request.cookies.get(STUDENT_COOKIE_NAME))
    if payload is None:
        return None
    return str(payload["student_id"])


def is_instructor_authenticated(request: Request) -> bool:
    """Return True strictly when a valid instructor cookie is present (or passwordless VIVA_DEV_MODE without student cookie)."""
    if verify_instructor_cookie(request.cookies.get(INSTRUCTOR_COOKIE_NAME)) is not None:
        return True
    if is_dev_mode() and not get_configured_instructor_password() and get_current_student_id(request) is None:
        return True
    return False


def require_instructor(request: Request) -> None:
    """Allow role=instructor only; redirect browser HTML GETs to '/' and reject others with 401/403."""
    if is_instructor_authenticated(request):
        return

    accept = (request.headers.get("accept") or "").lower()
    path = request.url.path
    is_html_page = (
        path.startswith("/dashboard")
        or path.endswith("/report.html")
    )
    if is_html_page and "text/html" in accept and request.method == "GET":
        raise HTTPException(
            status_code=status.HTTP_302_FOUND,
            detail="Instructor login required.",
            headers={"Location": "/"},
        )
    if get_current_student_id(request) is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Instructor role required.",
        )
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Instructor authentication required.",
    )


def require_student_portal(request: Request) -> str:
    """Allow role=student only for /student, /exam, /session/lookup, and /session/start."""
    student_id = get_current_student_id(request)
    if student_id is not None:
        return student_id

    accept = (request.headers.get("accept") or "").lower()
    path = request.url.path
    is_html_page = path in ("/student", "/exam") and "text/html" in accept and request.method == "GET"
    if is_html_page:
        raise HTTPException(
            status_code=status.HTTP_302_FOUND,
            detail="Student login required.",
            headers={"Location": "/"},
        )
    if verify_instructor_cookie(request.cookies.get(INSTRUCTOR_COOKIE_NAME)) is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Instructor credentials cannot be used on student endpoints.",
        )
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Student login required.",
    )


def _extract_student_token(request: Request) -> str:
    """Read student session token from X-Session-Token or Authorization: Bearer header."""
    direct = (request.headers.get("x-session-token") or "").strip()
    if direct:
        return direct
    auth = (request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def require_student_session(
    session_id: str,
    request: Request,
    db: OrmSession = Depends(get_db),
) -> SessionModel:
    """Authenticate student-scoped endpoints using X-Session-Token (instructor cookie rejected)."""
    token = _extract_student_token(request)
    if not token:
        if verify_instructor_cookie(request.cookies.get(INSTRUCTOR_COOKIE_NAME)) is not None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Instructor cookie cannot be used as a student session.",
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Student session token is required.",
        )

    sess = db.get(SessionModel, session_id)
    if sess is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{session_id}' not found.")

    cookie_sid = get_current_student_id(request)
    if cookie_sid is not None and cookie_sid != sess.student_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Student cookie does not match this viva session.",
        )

    stored_token = str(getattr(sess, "session_token", "") or "")
    if not stored_token or not hmac.compare_digest(token.encode("utf-8"), stored_token.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session token does not match this session.",
        )
    return sess
