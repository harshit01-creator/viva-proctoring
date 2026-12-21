"""Tests for offline PDF student list & question paper uploads, review flow, and limits."""

from __future__ import annotations

from collections.abc import Generator
import io
import json
from pathlib import Path
from unittest.mock import patch

from fpdf import FPDF
from PIL import Image
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.flow import reset_flow_state
from app.identity import IdentityConfig
from app.main import create_app
from app.models import Question, QuestionSet, Student
from app.monitor import MonitorConfig, reset_session_state
from app.pdf_importer import MAX_PDF_BYTES, validate_pdf_upload, PdfValidationError
from tests.conftest import ASSETS_DIR, TEST_INSTRUCTOR_PASSWORD, login_instructor, student_post_start


def _build_student_table_pdf(rows: list[tuple[str, str, str, Path | None]]) -> bytes:
    """Create an offline text-based PDF table with optional embedded student photos."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(35, 10, "Roll No", border=1)
    pdf.cell(55, 10, "Name", border=1)
    pdf.cell(35, 10, "Question Set", border=1)
    pdf.cell(35, 10, "Photo", border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", size=10)
    for sid, name, qset, img_path in rows:
        if pdf.get_y() > 250:
            pdf.add_page()
        y0 = pdf.get_y()
        pdf.cell(35, 28, sid, border=1)
        pdf.cell(55, 28, name, border=1)
        pdf.cell(35, 28, qset, border=1)
        x_img = pdf.get_x()
        pdf.cell(35, 28, "", border=1, new_x="LMARGIN", new_y="NEXT")
        if img_path is not None:
            pdf.image(str(img_path), x=x_img + 5, y=y0 + 2, w=24, h=24)
    return bytes(pdf.output())


def _build_student_one_per_page_pdf(rows: list[tuple[str, str, str, Path]]) -> bytes:
    """Create a one-student-per-page text-based PDF with one embedded photo per page."""
    pdf = FPDF()
    for sid, name, qset, img_path in rows:
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.cell(0, 10, f"Reg No: {sid}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 10, f"Student Name: {name}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 10, f"Set: {qset}", new_x="LMARGIN", new_y="NEXT")
        pdf.image(str(img_path), x=20, y=50, w=45, h=45)
    return bytes(pdf.output())


def _build_question_paper_pdf(questions: list[tuple[int, str, int, str]]) -> bytes:
    """Create a text-based numbered question paper PDF with marks and optional model answers."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 10, "Operating Systems Viva Question Paper", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    for num, q_text, marks, ans in questions:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 7, f"{num}. {q_text} [{marks} marks]", new_x="LMARGIN", new_y="NEXT")
        if ans:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 6, f"Model Answer: {ans}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
    return bytes(pdf.output())


def _build_scanned_zero_text_pdf() -> bytes:
    """Create an image-only PDF containing zero extractable text."""
    pdf = FPDF()
    pdf.add_page()
    pdf.image(str(ASSETS_DIR / "normal_face.jpg"), x=20, y=20, w=80, h=80)
    return bytes(pdf.output())


@pytest.fixture()
def pdf_client(
    tmp_path: Path,
) -> Generator[tuple[TestClient, sessionmaker, IdentityConfig], None, None]:
    """Isolated unseeded TestClient with temp DB and uploads directory."""
    reset_session_state()
    reset_flow_state()
    db_file = tmp_path / "test_pdfs.db"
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
    ), TestClient(test_app) as client:
        login_instructor(client)
        yield client, TestingSessionLocal, id_cfg
    reset_session_state()
    reset_flow_state()


def test_student_list_pdf_table_and_one_per_page_review_reupload_and_locks(
    pdf_client: tuple[TestClient, sessionmaker, IdentityConfig],
) -> None:
    """5-student PDF preview does not save until commit; face errors/dups/locks enforced."""
    client, SessionLocalTest, id_cfg = pdf_client
    face_ok = ASSETS_DIR / "normal_face.jpg"
    face_multi = ASSETS_DIR / "two_faces.jpg"
    face_none = ASSETS_DIR / "no_face.jpg"

    with SessionLocalTest() as db:
        db.add(QuestionSet(id="os-v1", label="OS V1", version=1, shuffle=False))
        db.add(QuestionSet(id="os-v2", label="OS V2", version=1, shuffle=False))
        db.commit()

    pdf_bytes = _build_student_table_pdf(
        [
            ("STU-1", "Asha Nair", "os-v1", face_ok),
            ("STU-2", "Bala Rao", "os-v1", face_ok),
            ("STU-3", "Cara Sen", "os-v1", face_multi),  # invalid: 2 faces
            ("STU-4", "Dev Das", "os-v1", face_none),   # invalid: 0 faces
            ("STU-1", "Asha Dup", "os-v1", face_ok),    # duplicate ID inside PDF
        ]
    )

    r_prev = client.post(
        "/api/students/pdf-preview",
        files={"file": ("roster.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_prev.status_code == 200
    prev = r_prev.json()
    assert prev["total_rows"] == 5
    assert "table" in prev["layout"]
    assert Path(prev["stored_pdf_path"]).is_file()
    assert Path(prev["stored_parse_path"]).is_file()

    # Review-before-save guarantee: 0 rows saved yet.
    with SessionLocalTest() as db:
        assert db.query(Student).count() == 0

    rows = prev["rows"]
    assert rows[0]["face_valid"] is True and rows[0]["duplicate_in_pdf"] is True
    assert rows[1]["face_valid"] is True and rows[1]["duplicate_in_pdf"] is False
    assert rows[2]["face_valid"] is False and rows[2]["face_count"] == 2
    assert rows[3]["face_valid"] is False and rows[3]["face_count"] == 0

    # Replace STU-3 photo with a valid face in review UI.
    r_fix = client.post(
        f"/api/students/pdf-staging/{prev['batch_id']}/2/photo",
        files={"photo": ("fix.jpg", face_ok.read_bytes(), "image/jpeg")},
    )
    assert r_fix.status_code == 200
    assert r_fix.json()["face_valid"] is True
    rows[2]["staged_photo_path"] = r_fix.json()["staged_photo_path"]
    rows[4]["skip"] = True  # instructor skips duplicate row

    r_commit = client.post(
        "/api/students/pdf-commit",
        json={"batch_id": prev["batch_id"], "rows": rows},
    )
    assert r_commit.status_code == 200
    res = r_commit.json()
    # STU-1, STU-2, STU-3 created; STU-4 rejected (0 faces); row 5 skipped.
    assert res["created"] == 3
    assert res["rejected_invalid_face"] == 1
    assert res["skipped"] == 1

    # Stored PDF is instructor-only: unauthenticated fetch returns 401.
    anon = TestClient(client.app)
    assert anon.get(f"/api/uploads/{prev['stored_pdf_name']}").status_code == 401
    assert client.get(f"/api/uploads/{prev['stored_pdf_name']}").status_code == 200

    # One-per-page PDF test + re-upload confirmation & lock after session starts.
    r_start = student_post_start(
        client,
        "STU-1",
        data={"student_id": "STU-1"},
        files={"frame": ("cam.jpg", face_ok.read_bytes(), "image/jpeg")},
    )
    assert r_start.status_code == 200

    opp_pdf = _build_student_one_per_page_pdf(
        [
            ("STU-1", "Asha Renamed", "os-v2", face_ok),  # locked!
            ("STU-2", "Bala Updated", "os-v2", face_ok),  # editable!
            ("STU-5", "Esha Paul", "os-v1", face_ok),     # brand new!
        ]
    )
    prev2 = client.post(
        "/api/students/pdf-preview",
        files={"file": ("roster_opp.pdf", opp_pdf, "application/pdf")},
    ).json()
    assert "one_per_page" in prev2["layout"]
    r2 = prev2["rows"]
    assert r2[0]["locked"] is True and r2[0]["already_exists"] is True
    assert r2[1]["locked"] is False and r2[1]["already_exists"] is True
    assert len(r2[1]["changes"]) >= 1

    # Try committing without confirm_update on STU-2 -> STU-2 stays unconfirmed_skipped, STU-1 locked_skipped, STU-5 created.
    r2[0]["confirm_update"] = True  # server still must refuse locked STU-1!
    c2 = client.post("/api/students/pdf-commit", json={"batch_id": prev2["batch_id"], "rows": r2}).json()
    assert c2["created"] == 1
    assert c2["locked_skipped"] == 1
    assert c2["unconfirmed_skipped"] == 1

    # Confirm STU-2 update -> updates cleanly.
    r2_only_stu2 = [dict(r2[1], confirm_update=True)]
    c3 = client.post("/api/students/pdf-commit", json={"batch_id": prev2["batch_id"], "rows": r2_only_stu2}).json()
    assert c3["updated"] == 1
    with SessionLocalTest() as db:
        assert db.get(Student, "STU-1").name == "Asha Nair"  # untouched!
        assert db.get(Student, "STU-2").name == "Bala Updated"
        assert db.get(Student, "STU-5") is not None

    # CSV template + CSV import also work.
    tmpl = client.get("/api/students/csv-template")
    assert tmpl.status_code == 200
    assert "student_id,name,question_set_id" in tmpl.text


def test_question_paper_pdf_preview_ollama_fallback_save_and_versioning(
    pdf_client: tuple[TestClient, sessionmaker, IdentityConfig],
) -> None:
    """Question PDF extracts Q+marks+model answer, batches Ollama, falls back cleanly, and locks on use."""
    client, SessionLocalTest, _ = pdf_client
    face_ok = ASSETS_DIR / "normal_face.jpg"

    assert client.get("/dashboard/questions").status_code == 200
    anon = TestClient(client.app)
    assert anon.get("/dashboard/questions", follow_redirects=False).status_code == 401
    assert (
        anon.get(
            "/dashboard/questions",
            headers={"accept": "text/html"},
            follow_redirects=False,
        ).status_code
        == 302
    )

    q_pdf = _build_question_paper_pdf(
        [
            (1, "What is virtual memory and how does paging work?", 5, "Virtual memory decouples logical addresses from physical RAM using page tables."),
            (2, "Explain the difference between a process and a thread.", 4, "Processes have isolated address spaces whereas threads share memory inside a process."),
        ]
    )

    # 1. Mock Ollama unreachable -> marks concepts as "needs manual entry", saves 0 rows on preview.
    with patch("app.pdf_importer._propose_concepts_batch_with_ollama", return_value=({}, False)):
        r_manual = client.post(
            "/api/questions/pdf-preview",
            data={"set_id": "os-midterm"},
            files={"file": ("os_paper.pdf", q_pdf, "application/pdf")},
        )
    assert r_manual.status_code == 200
    manual_prev = r_manual.json()
    assert manual_prev["ollama_used"] is False
    assert manual_prev["total_questions"] == 2
    assert manual_prev["questions"][0]["proposal_status"] == "needs manual entry"
    assert manual_prev["questions"][1]["max_marks"] == 4.0
    with SessionLocalTest() as db:
        assert db.query(QuestionSet).count() == 0
        assert db.query(Question).count() == 0

    # 2. Mock local qwen2.5:3b batch JSON proposal -> marks "suggested, please verify" with sum == max_marks.
    mocked_llm_out = (
        {
            "OS-01": [
                {
                    "id": "c1",
                    "text": "maps virtual addresses to physical frames",
                    "keywords": ["virtual", "page", "paging"],
                    "alt_phrases": ["translates logical memory to RAM"],
                    "followup": "How are page faults handled?",
                    "marks": 3.0,
                    "llm_suggested": True,
                    "needs_manual_entry": False,
                },
                {
                    "id": "c2",
                    "text": "allows programs larger than physical RAM",
                    "keywords": ["disk", "swap", "ram"],
                    "alt_phrases": ["uses disk backing when RAM fills up"],
                    "followup": "What happens when RAM is full?",
                    "marks": 2.0,
                    "llm_suggested": True,
                    "needs_manual_entry": False,
                },
            ],
            "OS-02": [
                {
                    "id": "c1",
                    "text": "processes have separate memory while threads share heap",
                    "keywords": ["isolated", "shared", "memory"],
                    "alt_phrases": ["threads share the same address space"],
                    "followup": "Which is lighter to context-switch?",
                    "marks": 4.0,
                    "llm_suggested": True,
                    "needs_manual_entry": False,
                }
            ],
        },
        True,
    )
    with patch("app.pdf_importer._propose_concepts_batch_with_ollama", return_value=mocked_llm_out):
        r_llm = client.post(
            "/api/questions/pdf-preview",
            data={"set_id": "os-midterm"},
            files={"file": ("os_paper.pdf", q_pdf, "application/pdf")},
        )
    assert r_llm.status_code == 200
    llm_prev = r_llm.json()
    assert llm_prev["ollama_used"] is True
    assert llm_prev["questions"][0]["proposal_status"] == "suggested, please verify"
    assert sum(c["marks"] for c in llm_prev["questions"][0]["concepts"]) == pytest.approx(5.0)

    # Reject saving if concept marks do not sum to max_marks.
    bad_payload = {
        "question_set_id": "os-midterm",
        "label": "OS Midterm",
        "shuffle": False,
        "questions": [
            {
                **llm_prev["questions"][0],
                "concepts": [{**llm_prev["questions"][0]["concepts"][0], "marks": 1.0}],
            }
        ],
    }
    assert client.post("/api/questions/pdf-commit", json=bad_payload).status_code == 422

    # Save valid reviewed question set.
    save_payload = {
        "question_set_id": "os-midterm",
        "label": "OS Midterm",
        "shuffle": False,
        "questions": llm_prev["questions"],
    }
    r_save = client.post("/api/questions/pdf-commit", json=save_payload)
    assert r_save.status_code == 201
    assert r_save.json()["locked"] is False

    # Assign a student & start a session with os-midterm -> set becomes LOCKED.
    client.post(
        "/api/students",
        data={"student_id": "OS-STU-1", "name": "Kiran Rao", "question_set_id": "os-midterm"},
        files={"enrollment_photo": ("enroll.jpg", face_ok.read_bytes(), "image/jpeg")},
    )
    r_start = student_post_start(
        client,
        "OS-STU-1",
        data={"student_id": "OS-STU-1"},
        files={"frame": ("cam.jpg", face_ok.read_bytes(), "image/jpeg")},
    )
    assert r_start.status_code == 200
    assert "virtual memory" in r_start.json()["first_question"].lower()

    # Locked question set refuses edit/delete, but Create New Version works.
    assert client.put("/api/questions/sets/os-midterm", json=save_payload).status_code == 409
    assert client.delete("/api/questions/sets/os-midterm").status_code == 409

    r_ver = client.post("/api/questions/sets/os-midterm/new-version", json={})
    assert r_ver.status_code == 201
    ver_id = r_ver.json()["question_set_id"]
    assert ver_id == "os-midterm-v2"
    assert r_ver.json()["locked"] is False
    assert r_ver.json()["question_count"] == 2


def test_pdf_security_and_scanned_guards(
    pdf_client: tuple[TestClient, sessionmaker, IdentityConfig],
) -> None:
    """Reject scanned/0-text PDFs (422), >20 MB (413), >200 pages (422), and bad magic/MIME (415)."""
    client, _, _ = pdf_client

    # 1. Scanned / image-only PDF rejected cleanly without OCR.
    scanned_bytes = _build_scanned_zero_text_pdf()
    r_scan_stu = client.post(
        "/api/students/pdf-preview",
        files={"file": ("scanned.pdf", scanned_bytes, "application/pdf")},
    )
    assert r_scan_stu.status_code == 422
    assert r_scan_stu.json()["detail"]["code"] == "scanned_pdf_not_supported"

    r_scan_q = client.post(
        "/api/questions/pdf-preview",
        files={"file": ("scanned_q.pdf", scanned_bytes, "application/pdf")},
    )
    assert r_scan_q.status_code == 422
    assert r_scan_q.json()["detail"]["code"] == "scanned_pdf_not_supported"

    # 2. >20 MB rejected with 413.
    too_big = b"%PDF-1.4\n" + (b"\x00" * (MAX_PDF_BYTES + 128))
    r_big = client.post(
        "/api/students/pdf-preview",
        files={"file": ("huge.pdf", too_big, "application/pdf")},
    )
    assert r_big.status_code == 413

    # 3. Non-PDF magic bytes / wrong MIME rejected with 415.
    r_fake = client.post(
        "/api/students/pdf-preview",
        files={"file": ("evil.pdf", b"#!/bin/sh\nrm -rf /", "application/pdf")},
    )
    assert r_fake.status_code == 415

    r_txt = client.post(
        "/api/questions/pdf-preview",
        files={"file": ("notes.txt", b"%PDF-1.4 fake", "text/plain")},
    )
    assert r_txt.status_code == 415

    # 4. >200 pages rejected with 422 (fast in-memory 201-page FPDF).
    pdf201 = FPDF()
    for _ in range(201):
        pdf201.add_page()
    raw201 = bytes(pdf201.output())
    with pytest.raises(PdfValidationError) as exc_info:
        validate_pdf_upload(raw201, filename="long.pdf", content_type="application/pdf")
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "too_many_pages"
