"""Generate clearly marked SAMPLE PDFs in docs/samples/ for manual demo & layout reference (never auto-loaded)."""

from __future__ import annotations

from pathlib import Path
import sys

from fpdf import FPDF

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "docs" / "samples"
FIXTURES_ASSETS = REPO_ROOT / "tests" / "fixtures" / "assets"


def _draw_sample_watermark(pdf: FPDF) -> None:
    """Draw a subtle diagonal-style SAMPLE header/watermark banner on the current page."""
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(200, 50, 50)
    pdf.cell(0, 8, "SAMPLE - FOR DEMO REHEARSAL ONLY (NOT PRELOADED BY APP)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(15, 23, 42)
    pdf.ln(2)


def build_sample_students_table_pdf(out_path: Path, photo_path: Path) -> Path:
    """Create a 5-row SAMPLE student list PDF in table layout with embedded face photos."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    _draw_sample_watermark(pdf)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(35, 10, "Roll No", border=1)
    pdf.cell(60, 10, "Name", border=1)
    pdf.cell(40, 10, "Question Set", border=1)
    pdf.cell(35, 10, "Photo", border=1, new_x="LMARGIN", new_y="NEXT")

    sample_rows = [
        ("SAMPLE-101", "Asha Nair", "sample-os-v1"),
        ("SAMPLE-102", "Bala Rao", "sample-os-v1"),
        ("SAMPLE-103", "Cara Sen", "sample-os-v1"),
        ("SAMPLE-104", "Dev Das", "sample-os-v1"),
        ("SAMPLE-105", "Esha Paul", "sample-os-v1"),
    ]
    pdf.set_font("Helvetica", size=10)
    for sid, name, qset in sample_rows:
        y0 = pdf.get_y()
        pdf.cell(35, 28, sid, border=1)
        pdf.cell(60, 28, name, border=1)
        pdf.cell(40, 28, qset, border=1)
        x_img = pdf.get_x()
        pdf.cell(35, 28, "", border=1, new_x="LMARGIN", new_y="NEXT")
        pdf.image(str(photo_path), x=x_img + 5, y=y0 + 2, w=24, h=24)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
    return out_path


def build_sample_students_one_per_page_pdf(out_path: Path, photo_path: Path) -> Path:
    """Create a 2-page SAMPLE student list PDF in one-student-per-page layout."""
    pdf = FPDF()
    for sid, name, qset in (
        ("SAMPLE-201", "Farah Ali", "sample-os-v1"),
        ("SAMPLE-202", "Gopal Iyer", "sample-os-v1"),
    ):
        pdf.add_page()
        _draw_sample_watermark(pdf)
        pdf.set_font("Helvetica", size=12)
        pdf.cell(0, 10, f"Student ID: {sid}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 10, f"Full Name: {name}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 10, f"Question Set: {qset}", new_x="LMARGIN", new_y="NEXT")
        pdf.image(str(photo_path), x=20, y=60, w=45, h=45)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
    return out_path


def build_sample_questions_pdf(out_path: Path) -> Path:
    """Create a 5-question SAMPLE question paper PDF with marks and model answers."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    _draw_sample_watermark(pdf)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 10, "SAMPLE Operating Systems Viva Question Paper", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    items = [
        (
            1,
            "What is a process and how does it differ from a thread?",
            5,
            "A process has an isolated virtual address space and OS resources, while threads within a process share memory and open files.",
        ),
        (
            2,
            "Explain paging in virtual memory management.",
            5,
            "Paging divides logical memory into fixed-size pages and physical RAM into frames using a page table to avoid external fragmentation.",
        ),
        (
            3,
            "What are the four Coffman conditions required for deadlock?",
            4,
            "Mutual exclusion, hold and wait, no preemption, and circular wait must all hold simultaneously for deadlock.",
        ),
        (
            4,
            "How does a mutex differ from a counting semaphore?",
            4,
            "A mutex provides exclusive binary ownership locking with the same thread releasing it, while a semaphore maintains an integer signal count.",
        ),
        (
            5,
            "What is thrashing and how can the working-set model prevent it?",
            5,
            "Thrashing occurs when excessive page faults keep the CPU busy swapping; allocating frames matching each process working set stabilizes fault rates.",
        ),
    ]
    for num, q_text, marks, ans in items:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(pdf.epw, 7, f"{num}. {q_text} [{marks} marks]", new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", size=10)
        pdf.multi_cell(pdf.epw, 6, f"Model Answer: {ans}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
    return out_path


def main() -> int:
    """Generate all SAMPLE PDFs into docs/samples/."""
    photo = FIXTURES_ASSETS / "normal_face.jpg"
    if not photo.is_file():
        print(f"Missing sample face asset: {photo}", file=sys.stderr)
        return 1
    p1 = build_sample_students_table_pdf(SAMPLES_DIR / "SAMPLE_students.pdf", photo)
    p2 = build_sample_students_one_per_page_pdf(SAMPLES_DIR / "SAMPLE_students_one_per_page.pdf", photo)
    p3 = build_sample_questions_pdf(SAMPLES_DIR / "SAMPLE_questions.pdf")
    print(f"Generated sample PDFs:\n - {p1}\n - {p2}\n - {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
