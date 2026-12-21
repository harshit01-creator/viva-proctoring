"""Tests for front page '/', dual logins, /student portal, /exam cookie isolation, and release_results."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.auth import (
    INSTRUCTOR_COOKIE_NAME,
    SESSION_EXPIRY_SECONDS,
    STUDENT_COOKIE_NAME,
    STUDENT_SESSION_EXPIRY_SECONDS,
    reset_login_rate_limiter,
)
from app.database import Base, get_db
from app.default_questions import DEFAULT_VIVA_SET_ID, ensure_default_question_set
from app.flow import reset_flow_state
from app.identity import IdentityConfig
from app.main import create_app
from app.models import Incident
from app.monitor import MonitorConfig, reset_session_state
from tests.conftest import ASSETS_DIR, TEST_INSTRUCTOR_PASSWORD


@pytest.fixture()
def portal_app(
    tmp_path: Path,
) -> Generator[tuple[object, sessionmaker, IdentityConfig, MonitorConfig], None, None]:
    """Isolated FastAPI app backed by temporary SQLite DB with default question set."""
    reset_session_state()
    reset_flow_state()
    reset_login_rate_limiter()
    db_file = tmp_path / "portal.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    with TestingSessionLocal() as db:
        ensure_default_question_set(db)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    id_cfg = IdentityConfig(uploads_dir=str(tmp_path / "uploads"))
    mon_cfg = MonitorConfig(incidents_dir=str(tmp_path / "incidents"))
    app_inst = create_app()
    app_inst.dependency_overrides[get_db] = override_get_db
    yield app_inst, TestingSessionLocal, id_cfg, mon_cfg
    reset_session_state()
    reset_flow_state()
    reset_login_rate_limiter()


def test_front_page_offline_both_forms_and_continue_banner(
    portal_app: tuple[object, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """GET / returns 200 with both login cards, footer, zero external URLs, and Continue banner after login."""
    app_inst, _, id_cfg, _ = portal_app
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with TestClient(app_inst) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        html = r_home.text
        for expected in (
            "Offline Viva Proctoring System",
            "Instructor login",
            "Student login",
            "Offline viva proctoring. Nothing leaves this computer.",
            'action="/login"',
            'action="/login/student"',
        ):
            assert expected in html
        assert "http://" not in html.lower()
        assert "https://" not in html.lower()
        assert "cdn" not in html.lower()
        assert "fonts.googleapis" not in html.lower()
        assert "Continue as instructor" not in html

        # Sign in as instructor -> form POST redirects to /dashboard; front page shows Continue as instructor + Logout
        r_form_login = client.post(
            "/login",
            data={"portal": "home", "username": "instructor", "password": TEST_INSTRUCTOR_PASSWORD},
            follow_redirects=False,
        )
        assert r_form_login.status_code in (302, 303)
        assert r_form_login.headers["location"] == "/dashboard"

        r_home_instr = client.get("/")
        assert "Continue as instructor" in r_home_instr.text
        assert 'action="/logout"' in r_home_instr.text

        with patch("app.routers.students.load_identity_config", return_value=id_cfg):
            assert client.post(
                "/api/students",
                data={"student_id": "FP-01", "name": "Front Student", "question_set_id": ""},
                files={"enrollment_photo": ("f.jpg", face_bytes, "image/jpeg")},
            ).status_code == 201

        assert client.post("/logout", follow_redirects=False).headers["location"] == "/"

        # Sign in as student -> redirects to /student; front page shows Continue as student
        r_stu_login = client.post(
            "/login/student",
            data={"username": "FP-01", "password": "made-up-password"},
            follow_redirects=False,
        )
        assert r_stu_login.status_code in (302, 303)
        assert r_stu_login.headers["location"] == "/student"
        r_home_stu = client.get("/")
        assert "Continue as student" in r_home_stu.text


def test_instructor_username_password_rate_limit_and_cookie(
    portal_app: tuple[object, sessionmaker, IdentityConfig, MonitorConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VIVA_INSTRUCTOR_USERNAME works with constant-time check, generic error, 5/min per-(IP, user) limit."""
    app_inst, _, _, _ = portal_app
    monkeypatch.setenv("VIVA_INSTRUCTOR_USERNAME", "prof_mercu")

    with TestClient(app_inst) as client:
        # Wrong username or password both yield generic message
        r_bad_user = client.post("/login", json={"username": "wrong", "password": TEST_INSTRUCTOR_PASSWORD})
        assert r_bad_user.status_code == 401
        assert r_bad_user.json()["detail"] == "Invalid username or password"

        # 5 wrong passwords for prof_mercu trigger 429 on 6th try for prof_mercu
        for _ in range(5):
            r_bad_pw = client.post("/login", json={"username": "prof_mercu", "password": "wrong"})
            assert r_bad_pw.status_code == 401
            assert r_bad_pw.json()["detail"] == "Invalid username or password"

        assert client.post(
            "/login",
            json={"username": "prof_mercu", "password": TEST_INSTRUCTOR_PASSWORD},
        ).status_code == 429

    reset_login_rate_limiter()
    with TestClient(app_inst) as client:
        ok = client.post("/login", json={"username": "prof_mercu", "password": TEST_INSTRUCTOR_PASSWORD})
        assert ok.status_code == 200
        sc = ok.headers.get("set-cookie", "")
        assert f"{INSTRUCTOR_COOKIE_NAME}=" in sc
        assert "HttpOnly" in sc
        assert "samesite=strict" in sc.lower()
        assert f"Max-Age={SESSION_EXPIRY_SECONDS}" in sc


def test_student_login_passwords_unknown_id_rate_limit_and_logout(
    portal_app: tuple[object, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Student login accepts any or empty password without storing, rejects unknown IDs (10/min), clears cookie on logout."""
    app_inst, _, id_cfg, _ = portal_app
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with TestClient(app_inst) as instr:
        assert instr.post("/login", json={"username": "instructor", "password": TEST_INSTRUCTOR_PASSWORD}).status_code == 200
        with patch("app.routers.students.load_identity_config", return_value=id_cfg):
            assert instr.post(
                "/api/students",
                data={"student_id": "STU-PW-1", "name": "Test Pw", "question_set_id": ""},
                files={"enrollment_photo": ("p.jpg", face_bytes, "image/jpeg")},
            ).status_code == 201

    with TestClient(app_inst) as stu:
        # Unknown ID -> 404 message, 10/min per IP limit -> 11th returns 429
        for _ in range(10):
            bad = stu.post("/login/student", json={"username": "NO-SUCH-ID", "password": ""})
            assert bad.status_code == 404
            assert bad.json()["detail"] == "Student ID not found. Ask your instructor."
        assert stu.post("/login/student", json={"username": "NO-SUCH-ID", "password": ""}).status_code == 429

    reset_login_rate_limiter()
    with TestClient(app_inst) as stu:
        secret_stu_pw = "StudentSecretShouldNeverBeStored987"
        ok_madeup = stu.post("/login/student", json={"username": "STU-PW-1", "password": secret_stu_pw})
        assert ok_madeup.status_code == 200
        sc = ok_madeup.headers.get("set-cookie", "")
        assert f"{STUDENT_COOKIE_NAME}=" in sc
        assert "HttpOnly" in sc
        assert "samesite=strict" in sc.lower()
        assert f"Max-Age={STUDENT_SESSION_EXPIRY_SECONDS}" in sc
        assert secret_stu_pw not in sc

        # Empty password also succeeds
        ok_empty = stu.post("/login/student", json={"username": "STU-PW-1", "password": ""})
        assert ok_empty.status_code == 200
        assert stu.get("/student").status_code == 200

        # Logout clears student cookie cleanly
        out = stu.post("/logout", follow_redirects=False)
        assert out.status_code in (302, 303)
        assert out.headers["location"] == "/"
        assert stu.get("/api/student/me").status_code == 401


def test_student_portal_exam_tamper_role_isolation_and_release_results(
    portal_app: tuple[object, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Covers /student portal rules/status/media UI, /exam cookie & tamper logging, role isolation, and Release results."""
    app_inst, SessionMaker, id_cfg, mon_cfg = portal_app
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    with TestClient(app_inst) as instr:
        assert instr.post("/login", json={"username": "instructor", "password": TEST_INSTRUCTOR_PASSWORD}).status_code == 200
        with patch("app.routers.students.load_identity_config", return_value=id_cfg):
            for sid, name in (("PORTAL-1", "Alice Portal"), ("PORTAL-2", "Bob Portal")):
                r_c = instr.post(
                    "/api/students",
                    data={"student_id": sid, "name": name, "question_set_id": ""},
                    files={"enrollment_photo": (f"{sid}.jpg", face_bytes, "image/jpeg")},
                )
                assert r_c.status_code == 201
                assert r_c.json()["results_released"] is False  # off by default

        # Instructor cookie cannot be used on student endpoints (/student, /exam, /api/student/me, /session/start)
        assert instr.get("/student", headers={"Accept": "text/html"}, follow_redirects=False).status_code in (302, 307)
        assert instr.get("/exam", headers={"Accept": "text/html"}, follow_redirects=False).status_code in (302, 307)
        assert instr.get("/api/student/me").status_code == 403

    # Unauthenticated access to /exam and /student redirects to "/"
    with TestClient(app_inst) as anon:
        for protected_stu_page in ("/student", "/exam"):
            r_anon = anon.get(protected_stu_page, headers={"Accept": "text/html"}, follow_redirects=False)
            assert r_anon.status_code in (302, 307)
            assert r_anon.headers["location"] == "/"
        assert anon.get("/api/student/me").status_code == 401
        assert anon.post("/session/start").status_code == 401
        assert anon.get("/health").status_code == 200
        assert anon.get("/api/v1/health").status_code == 200

    with TestClient(app_inst) as stu1, TestClient(app_inst) as stu2:
        assert stu1.post("/login/student", json={"username": "PORTAL-1", "password": ""}).status_code == 200
        assert stu2.post("/login/student", json={"username": "PORTAL-2", "password": "abc"}).status_code == 200

        # Portal HTML & JSON check
        portal_html = stu1.get("/student").text
        for hook in ("Test camera and microphone", "Start exam", "Logout", "/exam"):
            assert hook in portal_html

        me_before = stu1.get("/api/student/me").json()
        assert me_before["student_id"] == "PORTAL-1"
        assert me_before["name"] == "Alice Portal"
        assert me_before["question_paper_display"] == "General viva (default) (auto)"
        assert me_before["attempt_number"] == 1
        assert me_before["status_label"] == "Not started"
        assert me_before["can_start_exam"] is True
        assert me_before["results_released"] is False
        assert me_before["released_results"] is None
        assert me_before["rules"]["max_violations"] >= 1

        # /dashboard/session-demo redirects to /exam
        r_legacy = stu1.get("/dashboard/session-demo", follow_redirects=False)
        assert r_legacy.status_code in (302, 307)
        assert r_legacy.headers["location"] == "/exam"
        assert stu1.get("/exam").status_code == 200

        # Student submits spoofed student_id ("PORTAL-2") and spoofed set -> server uses cookie PORTAL-1 and logs tamper_attempt
        with (
            patch("app.routers.session.load_identity_config", return_value=id_cfg),
            patch("app.routers.session.load_monitor_config", return_value=mon_cfg),
        ):
            r_start = stu1.post(
                "/session/start",
                data={"student_id": "PORTAL-2", "question_set_id": "set-99"},
                files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
            )
        assert r_start.status_code == 200
        s_body = r_start.json()
        assert s_body["student_id"] == "PORTAL-1"
        assert s_body["question_set_id"] == DEFAULT_VIVA_SET_ID
        sid_1 = s_body["session_id"]
        tok_1 = s_body["session_token"]

        with SessionMaker() as db:
            tampers = db.query(Incident).filter(Incident.session_id == sid_1, Incident.type == "tamper_attempt").all()
            assert len(tampers) == 1

        # While active -> status is "In progress"
        assert stu1.get("/api/student/me").json()["status_label"] == "In progress"

        # Log an event with photo to test incident photo access rejection for student
        with patch("app.routers.session.load_monitor_config", return_value=mon_cfg):
            r_ev = stu1.post(
                f"/session/{sid_1}/event",
                headers={"X-Session-Token": tok_1},
                data={"type": "tab_switch", "timestamp": "2026-12-21T04:00:00Z", "data": "{}"},
                files={"snapshot": ("snap.jpg", face_bytes, "image/jpeg")},
            )
        assert r_ev.status_code == 200
        photo_name = Path(r_ev.json()["frame_path"]).name

        # Submit one answer & end exam
        assert stu1.post(
            f"/session/{sid_1}/answer",
            headers={"X-Session-Token": tok_1},
            json={
                "question_id": "GV-01",
                "transcript": "Our project solves an important problem for students and users with a clean system workflow.",
                "duration_seconds": 10.0,
            },
        ).status_code == 200
        assert stu1.post(f"/session/{sid_1}/end", headers={"X-Session-Token": tok_1}).status_code == 200

        # After completion, Release results is still OFF -> "Completed", submitted=True, released_results=None
        me_done = stu1.get("/api/student/me").json()
        assert me_done["status_label"] == "Completed"
        assert me_done["exam_submitted"] is True
        assert me_done["can_start_exam"] is False
        assert me_done["released_results"] is None

        # Student cookie gets 403/401 or redirect to '/' on instructor routes and cannot use student 2 session
        for route in (
            "/dashboard",
            "/dashboard/students",
            "/dashboard/questions",
            "/dashboard/tools",
            "/sessions",
            "/sessions/export.csv",
            f"/session/{sid_1}/report",
            f"/session/{sid_1}/report.html",
            f"/incidents/{photo_name}",
            "/api/students",
            "/api/questions/sets",
            "/monitor/config",
            "/stt/config",
            "/router/status",
            "/api/audit/deletions",
        ):
            assert stu1.get(route, follow_redirects=False).status_code in (401, 403)
        assert stu1.get("/dashboard", headers={"Accept": "text/html"}, follow_redirects=False).headers["location"] == "/"
        assert stu2.post(f"/session/{sid_1}/end", headers={"X-Session-Token": tok_1}).status_code == 403

    # Instructor turns ON "Release results" -> /student portal now receives scores
    with TestClient(app_inst) as instr:
        assert instr.post("/login", json={"username": "instructor", "password": TEST_INSTRUCTOR_PASSWORD}).status_code == 200
        r_rel = instr.post("/api/students/PORTAL-1/release-results", json={"released": True})
        assert r_rel.status_code == 200
        assert r_rel.json()["results_released"] is True

    with TestClient(app_inst) as stu1:
        assert stu1.post("/login/student", json={"username": "PORTAL-1", "password": ""}).status_code == 200
        me_rel = stu1.get("/api/student/me").json()
        assert me_rel["results_released"] is True
        assert me_rel["released_results"] is not None
        assert len(me_rel["released_results"]["per_question"]) == 1
