"""Tests for question-paper sets: presets, versioning, PDF/CSV aliases, bulk distribution, v1 aliases, & reports."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

from fpdf import FPDF
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.flow import reset_flow_state
from app.identity import IdentityConfig
from app.main import create_app
from app.models import Incident, Session as VivaSession, Student
from app.monitor import MonitorConfig, reset_session_state
from app.report import ReportConfig
from tests.conftest import ASSETS_DIR, login_instructor, student_get, student_post_start


def _make_sample_question(q_id: str, prompt: str, marks: float = 5.0) -> dict[str, object]:
    return {
        "q_id": q_id,
        "question": prompt,
        "max_marks": marks,
        "model_answer": prompt,
        "concepts": [
            {
                "id": "c1",
                "text": prompt,
                "keywords": [w.lower() for w in prompt.split()[:3] if len(w) > 2] or ["concept"],
                "alt_phrases": [prompt],
                "followup": "Elaborate briefly.",
                "marks": marks,
                "llm_suggested": False,
                "needs_manual_entry": False,
            }
        ],
    }


def _build_student_pdf_with_sets(rows: list[tuple[str, str, str, Path]]) -> bytes:
    """Create a text-based PDF roster with arbitrary Set labels and face images."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(32, 10, "ID", border=1)
    pdf.cell(52, 10, "Name", border=1)
    pdf.cell(42, 10, "Set", border=1)
    pdf.cell(34, 10, "Photo", border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", size=10)
    for sid, name, qset, img_path in rows:
        if pdf.get_y() > 250:
            pdf.add_page()
        y0 = pdf.get_y()
        pdf.cell(32, 26, sid, border=1)
        pdf.cell(52, 26, name, border=1)
        pdf.cell(42, 26, qset, border=1)
        x_img = pdf.get_x()
        pdf.cell(34, 26, "", border=1, new_x="LMARGIN", new_y="NEXT")
        pdf.image(str(img_path), x=x_img + 5, y=y0 + 2, w=22, h=22)
    return bytes(pdf.output())


@pytest.fixture()
def sets_client(
    tmp_path: Path,
) -> Generator[tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig], None, None]:
    """Isolated unseeded TestClient with instructor cookie authenticated."""
    reset_session_state()
    reset_flow_state()
    db_file = tmp_path / "test_qsets.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    id_cfg = IdentityConfig(uploads_dir=str(tmp_path / "uploads"))
    mon_cfg = MonitorConfig(incidents_dir=str(tmp_path / "incidents"))
    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    with patch("app.routers.students.load_identity_config", return_value=id_cfg), patch(
        "app.routers.questions.load_identity_config", return_value=id_cfg
    ), patch("app.routers.session.load_identity_config", return_value=id_cfg), patch(
        "app.routers.session.load_monitor_config", return_value=mon_cfg
    ), patch("app.routers.v1.load_identity_config", return_value=id_cfg), patch(
        "app.routers.v1.load_monitor_config", return_value=mon_cfg
    ), TestClient(test_app) as client:
        login_instructor(client)
        yield client, TestingSessionLocal, id_cfg, mon_cfg
    reset_session_state()
    reset_flow_state()


def test_question_set_presets_duplicate_lock_and_versioning(
    sets_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """Presets Set 1..4 + Custom save properly; started set becomes read-only and forks 'Set 1 v2'."""
    client, _, _, _ = sets_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    # Check UI presets and default Set 1 hooks.
    presets = client.get("/api/questions/presets").json()
    assert presets["default_set_id"] == "set-1"
    assert [p["id"] for p in presets["presets"]] == ["set-1", "set-2", "set-3", "set-4"]

    q_html = client.get("/dashboard/questions").text
    for expected in ('value="set-1" selected', "Set 1", "Set 2", "Set 3", "Set 4", "Custom name", "Total Marks", "Students Assigned"):
        assert expected in q_html

    # Save Set 1, Set 2, and a custom set.
    r1 = client.post(
        "/api/questions/pdf-commit",
        json={
            "question_set_id": "Set 1",
            "label": "Set 1",
            "questions": [
                _make_sample_question("S1-01", "Explain database normalization and normal forms", 5.0),
                _make_sample_question("S1-02", "Define ACID transactions cleanly", 3.0),
            ],
        },
    )
    assert r1.status_code == 201, r1.text
    assert r1.json()["question_set_id"] == "set-1"
    assert r1.json()["total_marks"] == 8.0

    r_custom = client.post(
        "/api/questions/pdf-commit",
        json={
            "question_set_id": "OS Honors",
            "label": "OS Honors",
            "questions": [_make_sample_question("OSH-01", "Explain virtual memory paging", 5.0)],
        },
    )
    assert r_custom.status_code == 201
    assert r_custom.json()["question_set_id"] == "os-honors"

    # Duplicate Set 1 as Set 2 cleanly.
    r_dup = client.post(
        "/api/questions/sets/set-1/duplicate",
        json={"target_label": "Set 2"},
    )
    assert r_dup.status_code == 201, r_dup.text
    assert r_dup.json()["question_set_id"] == "set-2"
    assert r_dup.json()["label"] == "Set 2"
    assert r_dup.json()["question_count"] == 2

    # Assign student with empty question_set_id -> defaults to Set 1 ("set-1").
    r_stu1 = client.post(
        "/api/students",
        data={"student_id": "SET-STU-1", "name": "Alice One"},
        files={"enrollment_photo": ("f.jpg", face_bytes, "image/jpeg")},
    )
    assert r_stu1.status_code == 201, r_stu1.text
    assert r_stu1.json()["question_set_id"] == "set-1"
    assert r_stu1.json()["question_set_label"] == "Set 1"

    # Verify /api/questions/sets reports counts, total marks, and students_assigned.
    listed = {item["id"]: item for item in client.get("/api/questions/sets").json()}
    assert listed["set-1"]["question_count"] == 2
    assert listed["set-1"]["total_marks"] == 8.0
    assert listed["set-1"]["students_assigned"] == 1
    assert listed["set-1"]["locked"] is False

    # Start session with SET-STU-1 on set-1 -> set-1 becomes read-only.
    s1_start = student_post_start(
        client,
        "SET-STU-1",
        data={"student_id": "SET-STU-1"},
        files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
    )
    assert s1_start.status_code == 200
    assert "normalization" in s1_start.json()["first_question"].lower()
    sid1 = s1_start.json()["session_id"]
    hdr1 = {"X-Session-Token": s1_start.json()["session_token"]}

    assert client.put(
        "/api/questions/sets/set-1",
        json={"question_set_id": "set-1", "label": "Set 1", "questions": [_make_sample_question("S1-01", "Changed", 5.0)]},
    ).status_code == 409
    assert client.delete("/api/questions/sets/set-1").status_code == 409
    assert client.delete("/api/questions/sets/os-honors").status_code == 200  # unused set can be deleted

    # Modifying locked set via new-version creates "Set 1 v2" ("set-1-v2") while old session keeps v1.
    r_v2 = client.post(
        "/api/questions/sets/set-1/new-version",
        json={"questions": [_make_sample_question("S1V2-01", "Explain B+ tree index splitting", 5.0)]},
    )
    assert r_v2.status_code == 201, r_v2.text
    v2 = r_v2.json()
    assert v2["question_set_id"] == "set-1-v2"
    assert v2["label"] == "Set 1 v2"
    assert v2["version"] == 2

    # Assign second student to Set 1 v2; old session 1 keeps Set 1 (v1).
    client.post(
        "/api/students",
        data={"student_id": "SET-STU-2", "name": "Bob Two", "question_set_id": "Set 1 v2"},
        files={"enrollment_photo": ("f.jpg", face_bytes, "image/jpeg")},
    )
    s2_start = student_post_start(
        client,
        "SET-STU-2",
        data={"student_id": "SET-STU-2"},
        files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
    )
    assert s2_start.status_code == 200
    assert "b+ tree" in s2_start.json()["first_question"].lower()
    sid2 = s2_start.json()["session_id"]

    # End session 1 and verify old session report keeps Set 1 (v1), while session 2 keeps Set 1 v2 (v2).
    client.post(f"/session/{sid1}/end", headers=hdr1)
    rep1 = client.get(f"/session/{sid1}/report").json()
    rep2 = client.get(f"/session/{sid2}/report").json()
    assert rep1["question_set_label"] == "Set 1" and rep1["question_set_version"] == 1
    assert rep2["question_set_label"] == "Set 1 v2" and rep2["question_set_version"] == 2


def test_student_pdf_csv_aliases_unknown_set_blocking_and_bulk_distribution(
    sets_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """PDF/CSV maps 'Set 1'/'1'/'set-1' aliases, flags unknown sets, and bulk-assign/even-distributes repeatably."""
    client, SessionLocalTest, _, _ = sets_client
    face_path = ASSETS_DIR / "normal_face.jpg"
    face_bytes = face_path.read_bytes()

    # Create Set 1 and Set 2 first.
    for sid, lbl, q_prompt in (
        ("set-1", "Set 1", "Set 1 Question One"),
        ("set-2", "Set 2", "Set 2 Question One"),
    ):
        assert client.post(
            "/api/questions/pdf-commit",
            json={"question_set_id": sid, "label": lbl, "questions": [_make_sample_question(f"{sid}-q1", q_prompt, 5.0)]},
        ).status_code == 201

    # PDF with aliases ("Set 1", "1", "set-1", "Set 2") plus an unknown set ("UnknownPaper").
    pdf_bytes = _build_student_pdf_with_sets(
        [
            ("A-01", "Alice Alias1", "Set 1", face_path),
            ("A-02", "Bob Alias2", "1", face_path),
            ("A-03", "Cara Alias3", "set-1", face_path),
            ("A-04", "Dev Set2", "Set 2", face_path),
            ("A-05", "Eva BadSet", "UnknownPaper", face_path),
        ]
    )
    prev = client.post(
        "/api/students/pdf-preview",
        files={"file": ("aliases.pdf", pdf_bytes, "application/pdf")},
    ).json()
    assert prev["unknown_set_count"] == 1
    rows = prev["rows"]
    assert rows[0]["question_set_id"] == "set-1" and rows[0]["unknown_set"] is False
    assert rows[1]["question_set_id"] == "set-1" and rows[1]["unknown_set"] is False
    assert rows[2]["question_set_id"] == "set-1" and rows[2]["unknown_set"] is False
    assert rows[3]["question_set_id"] == "set-2" and rows[3]["unknown_set"] is False
    assert rows[4]["unknown_set"] is True and rows[4]["set_valid"] is False

    # Committing while Eva still has UnknownPaper rejects Eva cleanly without saving her.
    c1 = client.post("/api/students/pdf-commit", json={"batch_id": prev["batch_id"], "rows": rows}).json()
    assert c1["created"] == 4
    assert c1["rejected_unknown_set"] == 1

    # Fix Eva's set to "2" (alias for set-2) and commit Eva cleanly.
    rows[4]["question_set_id"] = "2"
    c2 = client.post("/api/students/pdf-commit", json={"batch_id": prev["batch_id"], "rows": [rows[4]]}).json()
    assert c2["created"] == 1

    # CSV import supports aliases and skips unknown sets cleanly.
    csv_payload = "student_id,name,question_set\nC-01,Csv One,Set 1\nC-02,Csv Bad,MissingSet\n"
    csv_res = client.post(
        "/api/students/import",
        files={"file": ("roster.csv", csv_payload.encode("utf-8"), "text/csv")},
    ).json()
    assert csv_res["created"] == 1
    assert csv_res["unknown_set_skipped"] == 1
    assert csv_res["unknown_sets"] == [{"student_id": "C-02", "question_set": "MissingSet"}]

    # Lock A-01 by starting a session; confirm student cannot tamper/change set.
    s_a1 = student_post_start(
        client,
        "A-01",
        data={"student_id": "A-01", "question_set_id": "set-2"},
        files={"frame": ("cam.jpg", face_bytes, "image/jpeg")},
    )
    assert s_a1.status_code == 200
    assert s_a1.json()["question_set_id"] == "set-1"
    with SessionLocalTest() as db:
        tampers = db.query(Incident).filter(Incident.session_id == s_a1.json()["session_id"], Incident.type == "tamper_attempt").all()
        assert len(tampers) == 1

    # Verify PUT /api/students/{id} blocks changing started student's set.
    assert client.put("/api/students/A-01", json={"question_set_id": "set-2"}).status_code == 409

    # Verify student exam page has no <select> and shows Question paper read-only text.
    demo_html = student_get(client, "A-02", "/exam").text
    assert "Question paper:" in demo_html
    assert '<select id="question-set"' not in demo_html

    # Bulk distribution preview (seeded, repeatable) across Set 1..2 for A-01..C-01 (6 students, A-01 locked).
    all_ids = ["A-01", "A-02", "A-03", "A-04", "A-05", "C-01"]
    b_prev_1 = client.post(
        "/api/students/bulk-assign/preview",
        json={"mode": "distribute", "student_ids": all_ids, "seed": "demo-seed-42"},
    ).json()
    b_prev_2 = client.post(
        "/api/students/bulk-assign/preview",
        json={"mode": "distribute", "student_ids": list(reversed(all_ids)), "seed": "demo-seed-42"},
    ).json()
    # Repeatable regardless of selection order; no DB changes during preview.
    assert [(r["student_id"], r["proposed_set_id"]) for r in b_prev_1["rows"]] == [
        (r["student_id"], r["proposed_set_id"]) for r in b_prev_2["rows"]
    ]
    # 5 unlocked students -> counts split 3 / 2 (difference <= 1).
    counts = b_prev_1["distribution_counts"]
    assert sum(counts.values()) == 5
    assert abs(counts["set-1"] - counts["set-2"]) <= 1
    assert next(r for r in b_prev_1["rows"] if r["student_id"] == "A-01")["locked"] is True

    # Commit bulk even distribution and confirm A-01 stayed set-1 while unlocked students updated.
    commit_payload = {
        "assignments": [
            {"student_id": r["student_id"], "question_set_id": r["proposed_set_id"]}
            for r in b_prev_1["rows"]
        ]
    }
    b_commit = client.post("/api/students/bulk-assign/commit", json=commit_payload).json()
    assert b_commit["updated"] == 5
    assert b_commit["locked_skipped"] == ["A-01"]

    # Also test "Assign Set 1 to all selected".
    single_prev = client.post(
        "/api/students/bulk-assign/preview",
        json={"mode": "single", "student_ids": ["A-02", "A-04"], "question_set_id": "Set 1"},
    ).json()
    assert all(r["proposed_set_id"] == "set-1" for r in single_prev["rows"])


def test_v1_set_aliases_fallback_404_and_dashboard_csv_report_filtering(
    sets_client: tuple[TestClient, sessionmaker, IdentityConfig, MonitorConfig],
) -> None:
    """/api/v1/session/start accepts set aliases/empty fallback/404; dashboard, report & CSV show/filter set+version."""
    client, SessionLocalTest, _, _ = sets_client
    face_bytes = (ASSETS_DIR / "normal_face.jpg").read_bytes()

    for sid, lbl, q_prompt in (
        ("set-1", "Set 1", "Explain process isolation"),
        ("set-2", "Set 2", "Explain virtual memory paging"),
    ):
        client.post(
            "/api/questions/pdf-commit",
            json={"question_set_id": sid, "label": lbl, "questions": [_make_sample_question(f"{sid}-q1", q_prompt, 5.0)]},
        )
    client.post(
        "/api/students",
        data={"student_id": "V1-STU-2", "name": "V1 Student Two", "question_set_id": "set-2"},
        files={"enrollment_photo": ("f.jpg", face_bytes, "image/jpeg")},
    )

    with patch("app.routers.v1.load_report_config", return_value=ReportConfig(contract_mode=True)):
        # "Set 1" alias
        r_alias1 = client.post("/api/v1/session/start", json={"student_id": "V1-A", "question_set_id": "Set 1"})
        assert r_alias1.status_code == 200
        # "1" alias
        r_alias2 = client.post("/api/v1/session/start", json={"student_id": "V1-B", "question_set_id": "1"})
        assert r_alias2.status_code == 200
        # Empty falls back to student's assigned set (V1-STU-2 -> set-2) or Set 1 (V1-C -> set-1)
        r_fb_stu = client.post("/api/v1/session/start", json={"student_id": "V1-STU-2", "question_set_id": ""})
        assert r_fb_stu.status_code == 200
        r_fb_def = client.post("/api/v1/session/start", json={"student_id": "V1-C", "question_set_id": ""})
        assert r_fb_def.status_code == 200
        # Unknown set returns clear 404
        r_unk = client.post("/api/v1/session/start", json={"student_id": "V1-D", "question_set_id": "nonexistent-set"})
        assert r_unk.status_code == 404
        assert "not found" in str(r_unk.json()["detail"]).lower()

    with SessionLocalTest() as db:
        assert db.get(VivaSession, r_alias1.json()["session_id"]).question_set_id == "set-1"
        assert db.get(VivaSession, r_alias2.json()["session_id"]).question_set_id == "set-1"
        assert db.get(VivaSession, r_fb_stu.json()["session_id"]).question_set_id == "set-2"
        assert db.get(VivaSession, r_fb_def.json()["session_id"]).question_set_id == "set-1"

    # Dashboard filter by set ("Set 2" alias or "set-2") and CSV export with set label + version.
    q_s2 = client.get("/sessions/query?question_set=Set%202").json()
    assert q_s2["total"] == 1
    assert q_s2["items"][0]["student_id"] == "V1-STU-2"
    assert q_s2["items"][0]["question_set_label"] == "Set 2"
    assert q_s2["items"][0]["question_set_version"] == 1

    csv_resp = client.get("/sessions/export.csv?question_set=set-2")
    assert csv_resp.status_code == 200
    assert "question_set_label,question_set_version" in csv_resp.text.splitlines()[0]
    assert "Set 2,1" in csv_resp.text
    assert "V1-STU-2" in csv_resp.text
    assert "V1-A" not in csv_resp.text

    # Per-student report JSON & HTML and /students/{id} show set name & version.
    sid_stu2 = r_fb_stu.json()["session_id"]
    rep_html = client.get(f"/session/{sid_stu2}/report.html").text
    assert "Set 2 (v1)" in rep_html
    stu_detail = client.get("/students/V1-STU-2").json()
    assert stu_detail["question_set_label"] == "Set 2"
    assert stu_detail["question_set_version"] == 1
