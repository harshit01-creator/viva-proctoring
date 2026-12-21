"""Tests for Part 3: Instructor login, cookie flags, rate limits, route protection, and student token isolation."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.auth import INSTRUCTOR_COOKIE_NAME, SESSION_EXPIRY_SECONDS
from app.database import Base, get_db
from app.main import create_app
from app.monitor import MonitorConfig, reset_session_state
from tests.conftest import TEST_INSTRUCTOR_PASSWORD, login_instructor, seed_fixture_question_bank

ASSETS_DIR = Path("tests/fixtures/assets")


@pytest.fixture()
def auth_app(
    tmp_path: Path,
) -> Generator[tuple[object, MonitorConfig], None, None]:
    """Isolated FastAPI app instance with dedicated SQLite DB and incidents directory."""
    reset_session_state()
    db_file = tmp_path / "test_auth.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    with TestingSessionLocal() as db:
        seed_fixture_question_bank(db)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    mon_cfg = MonitorConfig(incidents_dir=str(tmp_path / "incidents"))
    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    yield test_app, mon_cfg
    reset_session_state()


def test_app_refuses_startup_without_password_unless_dev_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """App refuses startup when VIVA_INSTRUCTOR_PASSWORD is unset unless VIVA_DEV_MODE=1."""
    monkeypatch.delenv("VIVA_INSTRUCTOR_PASSWORD", raising=False)
    monkeypatch.delenv("VIVA_DEV_MODE", raising=False)
    app_no_pw = create_app()
    with pytest.raises(RuntimeError, match="VIVA_INSTRUCTOR_PASSWORD"):
        with TestClient(app_no_pw):
            pass

    monkeypatch.setenv("VIVA_DEV_MODE", "1")
    app_dev = create_app()
    with TestClient(app_dev) as c:
        assert c.get("/health").status_code == 200


def test_login_cookie_attributes_rate_limit_and_logout(
    auth_app: tuple[object, MonitorConfig],
) -> None:
    """Login sets HttpOnly SameSite=Strict 8h cookie, enforces 5/min failure rate limit, and revokes on logout."""
    test_app, _ = auth_app
    with TestClient(test_app) as client:
        assert client.get("/login").status_code == 200
        assert client.get("/health").status_code == 200

        # 5 failed login attempts return 401; 6th triggers 429 rate limit
        for _ in range(5):
            bad = client.post("/login", json={"password": "wrong-password"})
            assert bad.status_code == 401

        rate_limited = client.post("/login", json={"password": TEST_INSTRUCTOR_PASSWORD})
        assert rate_limited.status_code == 429

    # Fresh client (rate limiter reset on separate key or wait -> test clean valid login via reset)
    from app.auth import reset_login_rate_limiter

    reset_login_rate_limiter()
    with TestClient(test_app) as client:
        ok = client.post("/login", json={"password": TEST_INSTRUCTOR_PASSWORD})
        assert ok.status_code == 200
        set_cookie = ok.headers.get("set-cookie", "")
        assert f"{INSTRUCTOR_COOKIE_NAME}=" in set_cookie
        assert "HttpOnly" in set_cookie
        assert "SameSite=strict" in set_cookie.lower() or "samesite=strict" in set_cookie.lower()
        assert f"Max-Age={SESSION_EXPIRY_SECONDS}" in set_cookie

        assert client.get("/sessions").status_code == 200

        # Logout invalidates session cookie
        out = client.post("/logout", headers={"Accept": "application/json"})
        assert out.status_code == 200
        assert client.get("/sessions").status_code == 401


def test_all_instructor_routes_require_login_and_reject_student_tokens(
    auth_app: tuple[object, MonitorConfig],
) -> None:
    """Unauthenticated clients and student tokens are rejected across every instructor route and photo URL."""
    test_app, mon_cfg = auth_app
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with (
        patch("app.routers.session.load_monitor_config", return_value=mon_cfg),
        patch("app.routers.dashboard.load_monitor_config", return_value=mon_cfg),
    ):
        # Instructor assigns two students & logs out
        with TestClient(test_app) as instr:
            login_instructor(instr)
            s_a = instr.post(
                "/api/students",
                data={"student_id": "22AUTH-A", "name": "Student A", "question_set_id": "dbms-quick"},
                files={"enrollment_photo": ("a.jpg", face_bytes, "image/jpeg")},
            ).json()
            s_b = instr.post(
                "/api/students",
                data={"student_id": "22AUTH-B", "name": "Student B", "question_set_id": "dbms-quick"},
                files={"enrollment_photo": ("b.jpg", face_bytes, "image/jpeg")},
            ).json()

            # Check logout button is present across instructor HTML pages
            for page_path in ("/dashboard", "/dashboard/students", "/dashboard/tools", "/dashboard/student/22AUTH-A"):
                resp = instr.get(page_path)
                assert resp.status_code == 200
                assert 'action="/logout"' in resp.text

        # Student clients log in via /login/student and start Session A & Session B cleanly by ID
        with TestClient(test_app) as stu_a, TestClient(test_app) as stu_b, TestClient(test_app) as anon:
            assert stu_a.post("/login/student", json={"username": "22AUTH-A", "password": ""}).status_code == 200
            assert stu_b.post("/login/student", json={"username": "22AUTH-B", "password": ""}).status_code == 200

            start_a = stu_a.post(
                "/session/start",
                data={"student_id": "22AUTH-A"},
                files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
            ).json()
            sid_a = start_a["session_id"]
            tok_a = start_a["session_token"]
            assert tok_a

            start_b = stu_b.post(
                "/session/start",
                data={"student_id": "22AUTH-B"},
                files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
            ).json()
            sid_b = start_b["session_id"]

            # Student A sends snapshot event using own session token -> photo saved
            ev = stu_a.post(
                f"/session/{sid_a}/event",
                headers={"X-Session-Token": tok_a},
                data={"type": "tab_switch", "timestamp": "2026-12-20T12:00:00Z", "data": '{"seconds_away": 1.5}'},
                files={"snapshot": ("tab.jpg", face_bytes, "image/jpeg")},
            )
            assert ev.status_code == 200
            photo_name = Path(ev.json()["frame_path"]).name

            # Student A can poll own /status and submit own /answer /frame /end
            assert stu_a.get(f"/session/{sid_a}/status", headers={"X-Session-Token": tok_a}).status_code == 200

            # Student token cannot touch missing token or another student's session
            assert stu_a.post(f"/session/{sid_a}/end").status_code == 401
            assert stu_a.post(f"/session/{sid_b}/end", headers={"X-Session-Token": tok_a}).status_code == 403

            # Unauthenticated AND Student clients are rejected on EVERY instructor route
            instructor_get_routes = [
                "/dashboard",
                "/dashboard/students",
                "/dashboard/tools",
                "/dashboard/student/22AUTH-A",
                "/sessions",
                "/sessions/query",
                "/sessions/export.csv",
                "/students/22AUTH-A",
                "/api/students",
                "/api/question-sets",
                f"/session/{sid_a}/report",
                f"/session/{sid_a}/report.html",
                f"/incidents/{photo_name}",
                "/monitor/config",
                "/stt/config",
                "/router/status",
            ]
            for route in instructor_get_routes:
                unauth_api = anon.get(route, follow_redirects=False)
                assert unauth_api.status_code == 401, f"{route} did not return 401 unauthenticated"

                with_stu_tok = stu_a.get(
                    route,
                    headers={"X-Session-Token": tok_a},
                    follow_redirects=False,
                )
                assert with_stu_tok.status_code in (401, 403), f"{route} leaked data to student cookie/token"

            # Browser navigation (Accept: text/html) to dashboard redirects cleanly to '/'
            redir = anon.get("/dashboard", headers={"Accept": "text/html"}, follow_redirects=False)
            assert redir.status_code in (302, 307)
            assert redir.headers["location"] == "/"

            # Also verify protected POST/PUT instructor routes reject both unauth & student
            for check_c in (anon, stu_a):
                assert check_c.put("/monitor/config", json={}).status_code in (401, 403)
                assert check_c.put("/stt/config", json={}).status_code in (401, 403)
                assert check_c.post("/api/students", json={}).status_code in (401, 403)
                assert check_c.post("/dashboard/tools/session").status_code in (401, 403)

        # Logged-in instructor CAN fetch report, HTML report, and incident photo
        with TestClient(test_app) as instr:
            login_instructor(instr)
            rep = instr.get(f"/session/{sid_a}/report")
            assert rep.status_code == 200
            rep_html = instr.get(f"/session/{sid_a}/report.html")
            assert rep_html.status_code == 200
            assert 'action="/logout"' in rep_html.text
            photo_resp = instr.get(f"/incidents/{photo_name}")
            assert photo_resp.status_code == 200
            assert photo_resp.headers["content-type"].startswith("image/jpeg")
