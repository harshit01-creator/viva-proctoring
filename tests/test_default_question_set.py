"""Tests for built-in General viva (default) set and automatic fallback selection order."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.default_questions import DEFAULT_VIVA_QUESTIONS, DEFAULT_VIVA_SET_ID, ensure_default_question_set
from app.flow import reset_flow_state
from app.identity import IdentityConfig
from app.main import create_app
from app.models import Question, QuestionSet, Session as VivaSession, Student
from app.monitor import MonitorConfig, reset_session_state
from scripts.reset_data import reset_all_data
from tests.conftest import ASSETS_DIR, login_instructor, student_get, student_post_start


def _make_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    reset_session_state()
    reset_flow_state()
    db_file = tmp_path / "default_qset.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestingSessionLocal() as db:
        ensure_default_question_set(db)

    id_cfg = IdentityConfig(uploads_dir=str(tmp_path / "uploads"))
    mon_cfg = MonitorConfig(incidents_dir=str(tmp_path / "incidents"))
    monkeypatch.setattr("app.routers.students.load_identity_config", lambda: id_cfg)
    monkeypatch.setattr("app.routers.questions.load_identity_config", lambda: id_cfg)
    monkeypatch.setattr("app.routers.session.load_identity_config", lambda: id_cfg)
    monkeypatch.setattr("app.routers.session.load_monitor_config", lambda: mon_cfg)
    monkeypatch.setattr("app.routers.v1.load_identity_config", lambda: id_cfg)
    monkeypatch.setattr("app.routers.v1.load_monitor_config", lambda: mon_cfg)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    return test_app, TestingSessionLocal


def _make_sample_question_payload(set_id: str, label: str, q_prefix: str) -> dict:
    return {
        "question_set_id": set_id,
        "label": label,
        "shuffle": False,
        "questions": [
            {
                "q_id": f"{q_prefix}-01",
                "question": f"Explain core idea of {label}.",
                "max_marks": 5.0,
                "model_answer": f"{label} model answer.",
                "concepts": [
                    {
                        "id": "c1",
                        "text": "core concept",
                        "keywords": ["core", "concept"],
                        "alt_phrases": ["main idea", "primary goal", "basic concept"],
                        "followup": "Elaborate on the core concept.",
                        "marks": 5.0,
                    }
                ],
            }
        ],
    }


def test_default_question_set_structure_and_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Built-in General viva (default) has 8 complete questions, is editable/duplicable, and cannot be deleted."""
    assert len(DEFAULT_VIVA_QUESTIONS) == 8
    for q in DEFAULT_VIVA_QUESTIONS:
        assert len(q["concepts"]) >= 3
        assert abs(sum(c["marks"] for c in q["concepts"]) - q["max_marks"]) <= 0.01
        for c in q["concepts"]:
            assert len(c["keywords"]) >= 2
            assert len(c["alt_phrases"]) >= 3
            assert c["followup"].strip()

    test_app, TestingSessionLocal = _make_client(tmp_path, monkeypatch)
    with TestClient(test_app) as client:
        login_instructor(client)
        r_list = client.get("/api/questions/sets")
        assert r_list.status_code == 200
        rows = r_list.json()
        assert len(rows) == 1
        assert rows[0]["id"] == DEFAULT_VIVA_SET_ID
        assert rows[0]["label"] == "General viva (default)"
        assert rows[0]["question_count"] == 8
        assert rows[0]["is_default"] is True

        # Deletion must fail with 409.
        r_del = client.delete(f"/api/questions/sets/{DEFAULT_VIVA_SET_ID}")
        assert r_del.status_code == 409
        assert r_del.json()["detail"]["code"] == "default_set_protected"

        # Duplication works.
        r_dup = client.post(
            f"/api/questions/sets/{DEFAULT_VIVA_SET_ID}/duplicate",
            json={"target_id": "general-copy", "target_label": "General Copy"},
        )
        assert r_dup.status_code == 201
        assert r_dup.json()["question_count"] == 8

        # Editing unlocked default set works.
        detail = client.get(f"/api/questions/sets/{DEFAULT_VIVA_SET_ID}").json()
        detail["questions"][0]["question"] = "Walk me through your project and what problem it solves."
        r_put = client.put(
            f"/api/questions/sets/{DEFAULT_VIVA_SET_ID}",
            json={
                "question_set_id": DEFAULT_VIVA_SET_ID,
                "label": detail["label"],
                "shuffle": False,
                "questions": detail["questions"],
            },
        )
        assert r_put.status_code == 200
        assert r_put.json()["question_count"] == 8

    # reset_all_data preserves default set with 8 questions and removes general-copy.
    with TestingSessionLocal() as db:
        reset_all_data(db)
        set_ids = [s.id for s in db.query(QuestionSet).all()]
        assert set_ids == [DEFAULT_VIVA_SET_ID]
        assert db.query(Question).count() == 8


def test_selection_order_default_set1_assigned_and_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Order is (a) student's assigned set -> (b) Set 1 -> (c) General viva (default)."""
    monkeypatch.setattr(
        "app.assignments.validate_reference_face",
        lambda *_a, **_kw: {"valid": True, "face_count": 1, "reason": "ok"},
    )
    monkeypatch.setattr(
        "app.routers.students.validate_reference_face",
        lambda *_a, **_kw: {"valid": True, "face_count": 1, "reason": "ok"},
    )
    monkeypatch.setattr(
        "app.routers.session.verify_identity",
        lambda *_a, **_kw: {"verified": True, "distance": 0.15, "threshold": 0.60, "reason": "match"},
    )

    sample_jpg = (ASSETS_DIR / "normal_face.jpg").read_bytes()
    test_app, _ = _make_client(tmp_path, monkeypatch)

    with TestClient(test_app) as client:
        login_instructor(client)

        # (c) Neither student set nor Set 1 exists -> falls back to General viva (default).
        r_create_auto = client.post(
            "/api/students",
            data={"student_id": "AUTO-1", "name": "Auto One", "question_set_id": ""},
            files={"enrollment_photo": ("face.jpg", sample_jpg, "image/jpeg")},
        )
        assert r_create_auto.status_code == 201
        created_auto = r_create_auto.json()
        assert created_auto["assigned_question_set_id"] == ""
        assert created_auto["question_set_id"] == DEFAULT_VIVA_SET_ID
        assert created_auto["question_set_is_auto"] is True
        assert created_auto["question_set_display"] == "General viva (default, auto)"

        # Authenticate as AUTO-1 to check /session/lookup, /exam, and /session/start.
        from tests.conftest import get_student_cookies
        saved_c = dict(client.cookies)
        client.cookies.clear()
        client.cookies.update(get_student_cookies(client, "AUTO-1"))
        try:
            r_lookup_c = client.post("/session/lookup", json={"student_id": "AUTO-1"})
            assert r_lookup_c.status_code == 200
            lk_c = r_lookup_c.json()
            assert lk_c["question_set_id"] == DEFAULT_VIVA_SET_ID
            assert lk_c["question_set_label"] == "General viva (default)"
            assert lk_c["question_count"] == 8

            # Student exam page renders read-only Question paper text with no editable selector.
            demo_html = client.get("/exam")
            assert demo_html.status_code == 200
            assert "Question paper:" in demo_html.text

            r_start_c = client.post(
                "/session/start",
                data={"student_id": "AUTO-1", "question_set_id": "set-2"},
                files={"frame": ("cam.jpg", sample_jpg, "image/jpeg")},
            )
            assert r_start_c.status_code == 200
            st_c = r_start_c.json()
        finally:
            client.cookies.clear()
            client.cookies.update(saved_c)
        assert st_c["question_set_id"] == DEFAULT_VIVA_SET_ID
        assert st_c["question_set_is_auto"] is True
        assert st_c["question_set_display"] == "General viva (default, auto)"
        assert st_c["first_question_id"] == "GV-01"

        rep_c = client.get(f"/session/{st_c['session_id']}/report").json()
        assert rep_c["question_set_id"] == DEFAULT_VIVA_SET_ID
        assert rep_c["question_set_is_auto"] is True
        assert rep_c["question_set_display"] == "General viva (default, auto)"
        assert any(inc["type"] == "tamper_attempt" for inc in rep_c["security_events"])

        # Now add Set 1 and Set 2.
        assert client.post("/api/questions/pdf-commit", json=_make_sample_question_payload("set-1", "Set 1", "S1")).status_code == 201
        assert client.post("/api/questions/pdf-commit", json=_make_sample_question_payload("set-2", "Set 2", "S2")).status_code == 201

        # (b) Unassigned student now resolves automatically to Set 1.
        r_create_b = client.post(
            "/api/students",
            data={"student_id": "AUTO-2", "name": "Auto Two", "question_set_id": ""},
            files={"enrollment_photo": ("face.jpg", sample_jpg, "image/jpeg")},
        )
        assert r_create_b.status_code == 201
        assert r_create_b.json()["question_set_id"] == "set-1"
        assert r_create_b.json()["question_set_is_auto"] is True
        assert r_create_b.json()["question_set_display"] == "Set 1 (auto)"

        r_start_b = student_post_start(
            client,
            "AUTO-2",
            data={"student_id": "AUTO-2"},
            files={"frame": ("cam.jpg", sample_jpg, "image/jpeg")},
        )
        assert r_start_b.status_code == 200
        st_b = r_start_b.json()
        assert st_b["question_set_id"] == "set-1"
        assert st_b["first_question_id"] == "S1-01"
        assert st_b["question_set_display"] == "Set 1 (auto)"

        # (a) Assigned Set 2 wins over Set 1 and default.
        r_create_a = client.post(
            "/api/students",
            data={"student_id": "ASSN-2", "name": "Assigned Two", "question_set_id": "set-2"},
            files={"enrollment_photo": ("face.jpg", sample_jpg, "image/jpeg")},
        )
        assert r_create_a.status_code == 201
        assert r_create_a.json()["question_set_id"] == "set-2"
        assert r_create_a.json()["question_set_is_auto"] is False
        assert r_create_a.json()["question_set_display"] == "Set 2 (v1)"

        r_start_a = student_post_start(
            client,
            "ASSN-2",
            data={"student_id": "ASSN-2"},
            files={"frame": ("cam.jpg", sample_jpg, "image/jpeg")},
        )
        assert r_start_a.status_code == 200
        st_a = r_start_a.json()
        assert st_a["question_set_id"] == "set-2"
        assert st_a["first_question_id"] == "S2-01"
        assert st_a["question_set_is_auto"] is False

        # Bulk distribute ignores built-in default when uploaded Set 1..N exist.
        assert client.post(
            "/api/students",
            data={"student_id": "DIST-1", "name": "Dist One", "question_set_id": ""},
            files={"enrollment_photo": ("face.jpg", sample_jpg, "image/jpeg")},
        ).status_code == 201
        assert client.post(
            "/api/students",
            data={"student_id": "DIST-2", "name": "Dist Two", "question_set_id": ""},
            files={"enrollment_photo": ("face.jpg", sample_jpg, "image/jpeg")},
        ).status_code == 201
        prev = client.post(
            "/api/students/bulk-assign/preview",
            json={"mode": "distribute", "student_ids": ["DIST-1", "DIST-2"], "seed": "s"},
        )
        assert prev.status_code == 200
        target_ids = {s["id"] for s in prev.json()["target_sets"]}
        assert target_ids == {"set-1", "set-2"}


def test_v1_session_start_fallback_order_and_404_for_explicit_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/v1/session/start uses (a)->(b)->(c) when question_set_id is empty, and 404 for unknown named set."""
    monkeypatch.setattr(
        "app.routers.v1.load_report_config",
        lambda: type("Cfg", (), {"contract_mode": True})(),
    )
    monkeypatch.setattr(
        "app.assignments.validate_reference_face",
        lambda *_a, **_kw: {"valid": True, "face_count": 1, "reason": "ok"},
    )
    monkeypatch.setattr(
        "app.routers.students.validate_reference_face",
        lambda *_a, **_kw: {"valid": True, "face_count": 1, "reason": "ok"},
    )
    sample_jpg = (ASSETS_DIR / "normal_face.jpg").read_bytes()
    test_app, TestingSessionLocal = _make_client(tmp_path, monkeypatch)

    with TestClient(test_app) as client:
        login_instructor(client)

        # Explicit nonexistent set must still 404.
        r_missing = client.post(
            "/api/v1/session/start",
            json={"student_id": "V1-MISS", "question_set_id": "nonexistent-paper"},
        )
        assert r_missing.status_code == 404

        # Empty question_set_id without Set 1 falls back to General viva (default).
        r_def = client.post(
            "/api/v1/session/start",
            json={"student_id": "V1-DEF", "question_set_id": "   "},
        )
        assert r_def.status_code == 200
        sid_def = r_def.json()["session_id"]
        with TestingSessionLocal() as db:
            sess_def = db.get(VivaSession, sid_def)
            assert sess_def is not None
            assert sess_def.question_set_id == DEFAULT_VIVA_SET_ID
            assert sess_def.question_set_auto is True

        # Add Set 1 and Set 2.
        assert client.post("/api/questions/pdf-commit", json=_make_sample_question_payload("set-1", "Set 1", "S1")).status_code == 201
        assert client.post("/api/questions/pdf-commit", json=_make_sample_question_payload("set-2", "Set 2", "S2")).status_code == 201

        # Empty question_set_id now falls back to Set 1.
        r_s1 = client.post(
            "/api/v1/session/start",
            json={"student_id": "V1-S1", "question_set_id": ""},
        )
        assert r_s1.status_code == 200
        with TestingSessionLocal() as db:
            sess_s1 = db.get(VivaSession, r_s1.json()["session_id"])
            assert sess_s1 is not None
            assert sess_s1.question_set_id == "set-1"
            assert sess_s1.question_set_auto is True

        # Student with assigned Set 2 gets Set 2 when question_set_id is empty.
        assert client.post(
            "/api/students",
            data={"student_id": "V1-STU2", "name": "Stu Two", "question_set_id": "set-2"},
            files={"enrollment_photo": ("face.jpg", sample_jpg, "image/jpeg")},
        ).status_code == 201
        r_s2 = client.post(
            "/api/v1/session/start",
            json={"student_id": "V1-STU2", "question_set_id": ""},
        )
        assert r_s2.status_code == 200
        with TestingSessionLocal() as db:
            sess_s2 = db.get(VivaSession, r_s2.json()["session_id"])
            assert sess_s2 is not None
            assert sess_s2.question_set_id == "set-2"
            assert sess_s2.question_set_auto is False
