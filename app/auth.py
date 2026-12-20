"""Instructor cookie authentication, login rate limiting, and student session token guards."""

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
from urllib.parse import quote

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session as OrmSession

from app.database import get_db
from app.models import Session as SessionModel

INSTRUCTOR_COOKIE_NAME = "viva_instructor_session"
SESSION_EXPIRY_SECONDS = 8 * 3600  # 8 hours
LOGIN_MAX_FAILURES = 5
LOGIN_WINDOW_SECONDS = 60.0

_EPHEMERAL_SECRET = secrets.token_bytes(32)
_auth_lock = threading.Lock()
_failed_login_attempts: dict[str, deque[float]] = {}
_revoked_jtis: set[str] = set()


def reset_login_rate_limiter() -> None:
    """Clear login rate-limiter buckets and revoked tokens (for isolated tests)."""
    with _auth_lock:
        _failed_login_attempts.clear()
        _revoked_jtis.clear()


def is_dev_mode() -> bool:
    """Return True when local rehearsal mode VIVA_DEV_MODE=1 is active."""
    return os.environ.get("VIVA_DEV_MODE", "").strip() == "1"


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


def create_instructor_session_token(ttl_seconds: int = SESSION_EXPIRY_SECONDS) -> str:
    """Mint a signed HMAC-SHA256 instructor session token with expiration and unique JTI."""
    payload = {
        "sub": "instructor",
        "exp": int(time.time()) + int(ttl_seconds),
        "jti": secrets.token_hex(12),
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(_get_signing_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def verify_instructor_cookie(token: str | None) -> dict[str, object] | None:
    """Verify signed instructor session cookie and return payload dict if valid and active."""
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

    if payload.get("sub") != "instructor":
        return None
    exp = int(payload.get("exp") or 0)
    if exp <= int(time.time()):
        return None
    jti = str(payload.get("jti") or "")
    with _auth_lock:
        if jti and jti in _revoked_jtis:
            return None
    return payload


def revoke_instructor_cookie(token: str | None) -> None:
    """Revoke an instructor session token on logout."""
    payload = verify_instructor_cookie(token)
    if payload and payload.get("jti"):
        with _auth_lock:
            _revoked_jtis.add(str(payload["jti"]))


def _client_rate_key(request: Request) -> str:
    """Derive per-client key for login failure rate limiting."""
    if request.client and request.client.host:
        return str(request.client.host)
    return "unknown"


def check_and_attempt_instructor_login(request: Request, submitted_password: str) -> str:
    """Validate login password with 5/min sliding failure rate limit; return signed cookie token."""
    configured = get_configured_instructor_password()
    if not configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="VIVA_INSTRUCTOR_PASSWORD is not configured on the server.",
        )

    key = _client_rate_key(request)
    now = time.monotonic()
    cutoff = now - LOGIN_WINDOW_SECONDS

    with _auth_lock:
        bucket = _failed_login_attempts.setdefault(key, deque())
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= LOGIN_MAX_FAILURES:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed login attempts (limit: 5 per minute). Try again shortly.",
            )

    matched = hmac.compare_digest(
        submitted_password.encode("utf-8"),
        configured.encode("utf-8"),
    )
    with _auth_lock:
        bucket = _failed_login_attempts.setdefault(key, deque())
        if not matched:
            bucket.append(now)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid instructor password.",
            )
        bucket.clear()

    return create_instructor_session_token()


def is_instructor_authenticated(request: Request) -> bool:
    """Return True if valid instructor cookie is present (or rehearsal dev mode with no password set)."""
    if verify_instructor_cookie(request.cookies.get(INSTRUCTOR_COOKIE_NAME)) is not None:
        return True
    # Only allow passwordless access in explicit VIVA_DEV_MODE=1 rehearsal when no password exists.
    if is_dev_mode() and not get_configured_instructor_password():
        return True
    return False


def require_instructor(request: Request) -> None:
    """Protect instructor HTML pages (redirect/401) and APIs (401) behind signed instructor cookie."""
    if is_instructor_authenticated(request):
        return

    accept = (request.headers.get("accept") or "").lower()
    path = request.url.path
    is_html_page = (
        path.startswith("/dashboard")
        or path.endswith("/report.html")
    )
    if is_html_page and "text/html" in accept and request.method == "GET":
        next_target = path + (f"?{request.url.query}" if request.url.query else "")
        raise HTTPException(
            status_code=status.HTTP_302_FOUND,
            detail="Instructor login required.",
            headers={"Location": f"/login?next={quote(next_target, safe='/=?&')}"},
        )
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Instructor authentication required.",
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
    """Authenticate student-scoped endpoints using session_token (or logged-in instructor)."""
    if is_instructor_authenticated(request):
        sess = db.get(SessionModel, session_id)
        if sess is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{session_id}' not found.")
        return sess

    token = _extract_student_token(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Student session token is required.",
        )

    sess = db.get(SessionModel, session_id)
    if sess is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{session_id}' not found.")

    stored_token = str(getattr(sess, "session_token", "") or "")
    if not stored_token or not hmac.compare_digest(token.encode("utf-8"), stored_token.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session token does not match this session.",
        )
    return sess
