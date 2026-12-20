"""Offline sandboxed PDF parsers for instructor student rosters and question papers."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import io
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, TypeVar
from uuid import uuid4

import ollama
import pdfplumber
from PIL import Image
from pypdf import PdfReader

logger = logging.getLogger(__name__)

MAX_PDF_BYTES = 20 * 1024 * 1024  # 20 MB hard cap
MAX_PDF_PAGES = 200
PDF_PARSE_TIMEOUT_SECONDS = 30.0
DEFAULT_UPLOADS_DIR = Path("data/uploads")
ALLOWED_PDF_MIME = frozenset({"application/pdf", "application/x-pdf", "application/octet-stream", ""})

T = TypeVar("T")

_ID_HEADERS = frozenset(
    {
        "id",
        "student id",
        "student_id",
        "roll no",
        "roll number",
        "roll_no",
        "reg no",
        "reg number",
        "reg_no",
        "registration no",
        "enrollment no",
    }
)
_NAME_HEADERS = frozenset({"name", "student name", "full name", "fullname", "candidate name"})
_SET_HEADERS = frozenset({"set", "question set", "question_set_id", "question set id", "paper", "set id"})

_Q_HEADER_RE = re.compile(
    r"^\s*(?:(?:Question|Ques\.?)\s+|Q\s*\.?\s*)?(\d{1,3})\s*[\.\)\:\-]\s*(.+?)\s*$",
    re.IGNORECASE,
)
_MARKS_INLINE_RE = re.compile(
    r"(?:\(|\[)\s*(\d+(?:\.\d+)?)\s*(?:marks?|pts?|points?)\s*(?:\)|\])"
    r"|(?:Max\s*Marks?|Marks?)\s*[:=]\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_ANSWER_PREFIX_RE = re.compile(
    r"^\s*(?:Model\s+Answer|Expected\s+Answer|Answer|Solution|Key)\s*[:\-]\s*(.*)$",
    re.IGNORECASE,
)


class PdfValidationError(Exception):
    """Structured HTTP-mappable PDF upload or parse failure."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _run_with_timeout(fn: Callable[..., T], *args: Any, timeout_seconds: float, **kwargs: Any) -> T:
    """Execute a blocking PDF parser call in a worker thread with a strict timeout."""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf_parse")
    future = pool.submit(fn, *args, **kwargs)
    try:
        return future.result(timeout=max(0.05, float(timeout_seconds)))
    except FuturesTimeoutError as exc:
        future.cancel()
        raise PdfValidationError(
            status_code=504,
            code="pdf_parse_timeout",
            message=f"PDF parsing exceeded the {timeout_seconds:.1f}s timeout limit.",
        ) from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def validate_pdf_upload(
    raw: bytes,
    filename: str | None = None,
    content_type: str | None = None,
    *,
    max_bytes: int = MAX_PDF_BYTES,
    max_pages: int = MAX_PDF_PAGES,
) -> int:
    """Verify PDF byte size, magic header, MIME type, non-encryption, and page cap."""
    if len(raw) > max_bytes:
        raise PdfValidationError(
            status_code=413,
            code="pdf_too_large",
            message=f"PDF exceeds the {max_bytes // (1024 * 1024)} MB maximum upload limit.",
        )

    suffix = Path(filename or "").suffix.lower()
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    if suffix and suffix != ".pdf":
        raise PdfValidationError(
            status_code=415,
            code="invalid_pdf_extension",
            message="Unsupported file extension. Only .pdf files are accepted.",
        )
    if mime and mime not in ALLOWED_PDF_MIME:
        raise PdfValidationError(
            status_code=415,
            code="invalid_pdf_mime",
            message=f"Unsupported content type '{mime}'. Upload an application/pdf file.",
        )
    if not raw.lstrip()[:1024].startswith(b"%PDF-"):
        raise PdfValidationError(
            status_code=415,
            code="invalid_pdf_magic",
            message="Uploaded file does not have a valid %PDF- file header.",
        )

    try:
        reader = PdfReader(io.BytesIO(raw), strict=False)
        if reader.is_encrypted:
            raise PdfValidationError(
                status_code=422,
                code="encrypted_pdf",
                message="Password-protected/encrypted PDFs are not supported.",
            )
        page_count = len(reader.pages)
    except PdfValidationError:
        raise
    except Exception as exc:
        raise PdfValidationError(
            status_code=422,
            code="corrupt_pdf",
            message=f"Could not read PDF structure: {exc}",
        ) from exc

    if page_count <= 0:
        raise PdfValidationError(status_code=422, code="empty_pdf", message="PDF contains zero pages.")
    if page_count > max_pages:
        raise PdfValidationError(
            status_code=422,
            code="too_many_pages",
            message=f"PDF has {page_count} pages, exceeding the {max_pages}-page limit.",
        )
    return page_count


def save_uploaded_pdf_and_result(
    raw: bytes,
    parse_result: dict[str, Any],
    *,
    batch_id: str,
    kind: str,
    uploads_dir: Path = DEFAULT_UPLOADS_DIR,
) -> tuple[Path, Path]:
    """Store original PDF and JSON parse result under gitignored data/uploads/."""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_kind = re.sub(r"[^a-z0-9_-]+", "_", kind.lower()).strip("_") or "upload"
    pdf_path = uploads_dir / f"{safe_kind}_{batch_id}.pdf"
    json_path = uploads_dir / f"{safe_kind}_{batch_id}.parse.json"
    pdf_path.write_bytes(raw)
    json_path.write_text(json.dumps(parse_result, indent=2), encoding="utf-8")
    return pdf_path, json_path


def _normalize_header(cell: str | None) -> str:
    cleaned = re.sub(r"[\s_\-]+", " ", (cell or "").strip().lower())
    return cleaned


def _detect_column_map(row_cells: list[str | None]) -> dict[str, int] | None:
    """Identify column indices for ID, Name, and Question Set headers if present."""
    col_map: dict[str, int] = {}
    for idx, cell in enumerate(row_cells):
        norm = _normalize_header(cell)
        if not norm:
            continue
        if "student_id" not in col_map and (norm in _ID_HEADERS or "roll" in norm or "reg no" in norm):
            col_map["student_id"] = idx
        elif "name" not in col_map and (norm in _NAME_HEADERS or norm == "student"):
            col_map["name"] = idx
        elif "question_set_id" not in col_map and (norm in _SET_HEADERS or "question set" in norm):
            col_map["question_set_id"] = idx
    if "student_id" in col_map and "name" in col_map:
        return col_map
    return None


def _render_image_crop_jpeg(page: Any, img_meta: dict[str, Any], resolution: int = 220) -> bytes | None:
    """Render an embedded PDF image bounding box cleanly as RGB JPEG bytes."""
    px0, ptop, px1, pbot = page.bbox
    x0 = max(float(px0), float(img_meta.get("x0", 0.0)) + 0.5)
    top = max(float(ptop), float(img_meta.get("top", 0.0)) + 0.5)
    x1 = min(float(px1), float(img_meta.get("x1", 0.0)) - 0.5)
    bottom = min(float(pbot), float(img_meta.get("bottom", 0.0)) - 0.5)
    if x1 - x0 < 6 or bottom - top < 6:
        return None
    pil_img = page.crop((x0, top, x1, bottom)).to_image(resolution=resolution).original
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_preview_data_url(jpeg_bytes: bytes) -> str:
    """Build a compact inline base64 JPEG preview thumbnail for the review UI."""
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            img = img.convert("RGB")
            img.thumbnail((140, 140))
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=80)
            b64 = base64.b64encode(out.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return ""


def _parse_single_student_page(page: Any, page_num: int) -> dict[str, Any] | None:
    """Extract ID, Name, Set, and optional single photo from a one-student-per-page PDF page."""
    text = page.extract_text() or ""
    if not text.strip():
        return None

    sid = ""
    name = ""
    qset = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_id = re.match(
            r"^(?:Student\s*ID|Roll\s*(?:No\.?|Number)|Reg\.?\s*(?:No\.?|Number)|ID)\s*[:\-]\s*(.+)$",
            line,
            re.IGNORECASE,
        )
        if m_id and not sid:
            sid = m_id.group(1).strip()
            continue
        m_name = re.match(r"^(?:Full\s*Name|Student\s*Name|Name)\s*[:\-]\s*(.+)$", line, re.IGNORECASE)
        if m_name and not name:
            name = m_name.group(1).strip()
            continue
        m_set = re.match(
            r"^(?:Question\s*Set(?:\s*ID)?|Set\s*(?:ID)?|Paper)\s*[:\-]\s*(.+)$",
            line,
            re.IGNORECASE,
        )
        if m_set and not qset:
            qset = m_set.group(1).strip()
            continue

    if not sid and not name:
        return None

    imgs = list(page.images or [])
    chosen_img: bytes | None = None
    if imgs:
        # Pick largest image by area on the single-student page.
        largest = max(
            imgs,
            key=lambda im: max(0.0, float(im.get("x1", 0)) - float(im.get("x0", 0)))
            * max(0.0, float(im.get("bottom", 0)) - float(im.get("top", 0))),
        )
        chosen_img = _render_image_crop_jpeg(page, largest)

    return {
        "page": page_num,
        "student_id": sid,
        "name": name,
        "question_set_id": qset,
        "photo_bytes": chosen_img,
    }


def _extract_students_sync(raw: bytes) -> dict[str, Any]:
    """Synchronously parse table-based or 1-per-page student PDF into raw row dicts."""
    rows_out: list[dict[str, Any]] = []
    layout_modes: set[str] = set()
    total_text_chars = 0
    active_col_map: dict[str, int] | None = None
    page_count = 0

    with pdfplumber.open(io.BytesIO(raw)) as doc:
        page_count = len(doc.pages)
        for p_idx, page in enumerate(doc.pages, start=1):
            text = page.extract_text() or ""
            total_text_chars += len(text.strip())

            tables = page.find_tables() or []
            page_images = list(page.images or [])
            used_image_indices: set[int] = set()
            found_table_rows = False

            for tbl in tables:
                extracted_rows = tbl.extract() or []
                row_objs = getattr(tbl, "rows", []) or []
                if not extracted_rows:
                    continue

                start_row_idx = 0
                header_map = _detect_column_map(extracted_rows[0])
                if header_map is not None:
                    active_col_map = header_map
                    start_row_idx = 1

                if active_col_map is None:
                    # Try unheadered 3+ column table as [ID, Name, Set] if ID looks alphanumeric.
                    first_cells = [str(c or "").strip() for c in extracted_rows[0]]
                    if len(first_cells) >= 2 and any(first_cells):
                        inferred: dict[str, int] = {"student_id": 0, "name": 1}
                        if len(first_cells) >= 3:
                            inferred["question_set_id"] = 2
                        active_col_map = inferred
                        start_row_idx = 0
                    else:
                        continue

                for r_i in range(start_row_idx, len(extracted_rows)):
                    cells = [str(c or "").replace("\n", " ").strip() for c in extracted_rows[r_i]]
                    # Skip repeated headers on continuation pages.
                    if _detect_column_map(cells) is not None:
                        continue
                    sid = cells[active_col_map["student_id"]] if active_col_map["student_id"] < len(cells) else ""
                    name = cells[active_col_map["name"]] if active_col_map["name"] < len(cells) else ""
                    set_idx = active_col_map.get("question_set_id")
                    qset = cells[set_idx] if (set_idx is not None and set_idx < len(cells)) else ""
                    if not sid and not name:
                        continue

                    photo_bytes: bytes | None = None
                    if r_i < len(row_objs) and page_images:
                        r_x0, r_top, r_x1, r_bot = row_objs[r_i].bbox
                        best_img_i: int | None = None
                        best_dist = float("inf")
                        for img_i, im in enumerate(page_images):
                            if img_i in used_image_indices:
                                continue
                            iy = (float(im.get("top", 0.0)) + float(im.get("bottom", 0.0))) / 2.0
                            ix = (float(im.get("x0", 0.0)) + float(im.get("x1", 0.0))) / 2.0
                            if (r_top - 6.0) <= iy <= (r_bot + 6.0) and (r_x0 - 12.0) <= ix <= (r_x1 + 12.0):
                                dist = abs(iy - ((r_top + r_bot) / 2.0))
                                if dist < best_dist:
                                    best_dist = dist
                                    best_img_i = img_i
                        if best_img_i is not None:
                            used_image_indices.add(best_img_i)
                            photo_bytes = _render_image_crop_jpeg(page, page_images[best_img_i])

                    found_table_rows = True
                    layout_modes.add("table")
                    rows_out.append(
                        {
                            "page": p_idx,
                            "student_id": sid,
                            "name": name,
                            "question_set_id": qset,
                            "photo_bytes": photo_bytes,
                        }
                    )

            if not found_table_rows:
                per_page = _parse_single_student_page(page, p_idx)
                if per_page is not None:
                    layout_modes.add("one_per_page")
                    rows_out.append(per_page)

    if total_text_chars < 8:
        raise PdfValidationError(
            status_code=422,
            code="scanned_pdf_not_supported",
            message=(
                "Scanned or image-only PDFs with no extractable text are rejected. "
                "Please upload a text-based PDF (offline parsing does not use OCR)."
            ),
        )

    if not rows_out:
        raise PdfValidationError(
            status_code=422,
            code="no_students_found",
            message=(
                "Could not locate any student rows in the PDF. Expected a table with columns "
                "(ID / Roll No / Reg No, Name, Question Set) or one student per page with labeled lines."
            ),
        )

    layout = "+".join(sorted(layout_modes)) if layout_modes else "unknown"
    return {"page_count": page_count, "layout": layout, "rows": rows_out}


def parse_student_list_pdf(
    raw: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
    uploads_dir: Path = DEFAULT_UPLOADS_DIR,
    batch_id: str | None = None,
    timeout_seconds: float = PDF_PARSE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Validate, sandbox-parse, face-check (read-only), and stage a student list PDF."""
    validate_pdf_upload(raw, filename=filename, content_type=content_type)
    parsed = _run_with_timeout(_extract_students_sync, raw, timeout_seconds=timeout_seconds)

    bid = batch_id or uuid4().hex[:12]
    staging_dir = uploads_dir / "pdf_staging" / bid
    staging_dir.mkdir(parents=True, exist_ok=True)

    seen_counts: dict[str, int] = {}
    for row in parsed["rows"]:
        sid_key = str(row.get("student_id") or "").strip().lower()
        if sid_key:
            seen_counts[sid_key] = seen_counts.get(sid_key, 0) + 1

    from app.identity import load_identity_config, validate_reference_face

    id_cfg = load_identity_config()
    preview_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(parsed["rows"]):
        photo_bytes: bytes | None = row.get("photo_bytes")
        staged_rel: str | None = None
        preview_url = ""
        if photo_bytes:
            staged_path = staging_dir / f"row_{idx:03d}.jpg"
            staged_path.write_bytes(photo_bytes)
            staged_rel = staged_path.as_posix()
            preview_url = _make_preview_data_url(photo_bytes)
            face_res = validate_reference_face(photo_bytes, config=id_cfg)
        else:
            face_res = {"valid": False, "face_count": 0, "reason": "missing_photo"}

        sid = str(row.get("student_id") or "").strip()
        dup_in_pdf = bool(sid) and seen_counts.get(sid.lower(), 0) > 1
        preview_rows.append(
            {
                "row_index": idx,
                "page": int(row.get("page") or 1),
                "student_id": sid,
                "name": str(row.get("name") or "").strip(),
                "question_set_id": str(row.get("question_set_id") or "").strip(),
                "staged_photo_path": staged_rel,
                "photo_preview": preview_url,
                "face_valid": bool(face_res.get("valid", False)),
                "face_count": int(face_res.get("face_count", 0)),
                "face_reason": str(face_res.get("reason", "unknown")),
                "duplicate_in_pdf": dup_in_pdf,
            }
        )

    result_payload = {
        "batch_id": bid,
        "page_count": parsed["page_count"],
        "layout": parsed["layout"],
        "total_rows": len(preview_rows),
        "rows": preview_rows,
    }
    pdf_path, parse_json_path = save_uploaded_pdf_and_result(
        raw,
        result_payload,
        batch_id=bid,
        kind="students",
        uploads_dir=uploads_dir,
    )
    result_payload["stored_pdf_path"] = pdf_path.as_posix()
    result_payload["stored_parse_path"] = parse_json_path.as_posix()
    return result_payload


def _extract_questions_sync(raw: bytes) -> dict[str, Any]:
    """Synchronously extract numbered questions, marks, and optional model answers from PDF text."""
    page_texts: list[str] = []
    with pdfplumber.open(io.BytesIO(raw)) as doc:
        page_count = len(doc.pages)
        for page in doc.pages:
            page_texts.append(page.extract_text() or "")

    full_text = "\n".join(page_texts)
    if len(full_text.strip()) < 10:
        raise PdfValidationError(
            status_code=422,
            code="scanned_pdf_not_supported",
            message=(
                "Scanned or image-only PDFs with no extractable text are rejected. "
                "Please upload a text-based PDF (offline parsing does not use OCR)."
            ),
        )

    questions: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    in_answer = False

    def _finalize_current() -> None:
        nonlocal current
        if current is None:
            return
        q_text = " ".join(current["q_lines"]).strip()
        ans_text = " ".join(current["ans_lines"]).strip()
        marks = current["marks"]
        # Scan both question lines and standalone marks lines if not already extracted.
        m_marks = _MARKS_INLINE_RE.search(q_text)
        if m_marks:
            val_str = m_marks.group(1) or m_marks.group(2)
            if val_str:
                marks = float(val_str)
            q_text = _MARKS_INLINE_RE.sub("", q_text).strip(" -:[]()")
        if marks is None or marks <= 0:
            marks = 5.0
        if q_text:
            questions.append(
                {
                    "q_number": current["q_number"],
                    "question": q_text,
                    "max_marks": round(float(marks), 2),
                    "model_answer": ans_text or None,
                }
            )
        current = None

    for raw_line in full_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_q = _Q_HEADER_RE.match(line)
        if m_q and not _ANSWER_PREFIX_RE.match(line):
            _finalize_current()
            current = {
                "q_number": int(m_q.group(1)),
                "q_lines": [m_q.group(2).strip()],
                "ans_lines": [],
                "marks": None,
            }
            in_answer = False
            continue

        if current is None:
            continue

        m_ans = _ANSWER_PREFIX_RE.match(line)
        if m_ans:
            in_answer = True
            first_ans = m_ans.group(1).strip()
            if first_ans:
                current["ans_lines"].append(first_ans)
            continue

        if not in_answer:
            # Check standalone marks line right beneath the question prompt.
            m_standalone = re.fullmatch(
                r"(?:\(|\[)?\s*(?:Max\s*)?Marks?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:marks?|pts?)?\s*(?:\)|\])?",
                line,
                re.IGNORECASE,
            )
            if m_standalone:
                current["marks"] = float(m_standalone.group(1))
                continue
            current["q_lines"].append(line)
        else:
            current["ans_lines"].append(line)

    _finalize_current()

    if not questions:
        raise PdfValidationError(
            status_code=422,
            code="no_questions_found",
            message=(
                "Could not locate numbered questions in the PDF. Expected lines like "
                "'1. What is ... [5 marks]' or 'Q1. ... (5 marks)'."
            ),
        )

    return {"page_count": page_count, "questions": questions}


def _rebalance_concept_marks(concepts: list[dict[str, Any]], max_marks: float) -> list[dict[str, Any]]:
    """Ensure proposed concept marks are positive numbers that sum strictly to max_marks."""
    if not concepts:
        return []
    target = round(float(max_marks), 2)
    cleaned: list[dict[str, Any]] = []
    for idx, c in enumerate(concepts, start=1):
        try:
            m_val = max(0.5, round(float(c.get("marks", 1.0)), 2))
        except (TypeError, ValueError):
            m_val = 1.0
        text = str(c.get("text") or "").strip()
        if not text:
            continue
        keywords = [str(k).strip().lower() for k in (c.get("keywords") or []) if str(k).strip()]
        alts = [str(a).strip() for a in (c.get("alt_phrases") or []) if str(a).strip()][:3]
        followup = str(c.get("followup") or f"Could you explain more about {text}?").strip()
        cleaned.append(
            {
                "id": str(c.get("id") or f"c{idx}"),
                "text": text,
                "keywords": keywords[:6],
                "alt_phrases": alts,
                "followup": followup,
                "marks": m_val,
                "llm_suggested": True,
                "needs_manual_entry": False,
            }
        )
    if not cleaned:
        return []

    total = round(sum(c["marks"] for c in cleaned), 2)
    if abs(total - target) > 1e-6 and total > 0:
        scale = target / total
        running = 0.0
        for item in cleaned[:-1]:
            scaled = max(0.5, round(item["marks"] * scale * 2.0) / 2.0)
            item["marks"] = scaled
            running = round(running + scaled, 2)
        remainder = round(target - running, 2)
        if remainder > 0:
            cleaned[-1]["marks"] = remainder
        else:
            # Fallback to uniform equal split when many concepts vs tiny max_marks.
            per = round(target / len(cleaned), 2)
            for item in cleaned[:-1]:
                item["marks"] = per
            cleaned[-1]["marks"] = round(target - per * (len(cleaned) - 1), 2)
    return cleaned


def _propose_concepts_batch_with_ollama(
    batch: list[dict[str, Any]],
    *,
    model: str = "qwen2.5:3b",
    timeout_seconds: float = 30.0,
) -> tuple[dict[str, list[dict[str, Any]]], bool]:
    """Call local qwen2.5:3b (temp=0, JSON) for up to 4 questions at once."""
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip() or "http://127.0.0.1:11434"
    payload_qs = [
        {
            "q_id": item["q_id"],
            "question": item["question"],
            "max_marks": item["max_marks"],
            "model_answer": item.get("model_answer") or "",
        }
        for item in batch
    ]
    prompt = (
        "Break each viva question into 2 to 4 testable key concepts whose marks sum EXACTLY to max_marks.\n"
        "Return strict JSON ONLY matching:\n"
        '{"items":[{"q_id":"...","concepts":[{"id":"c1","text":"short concept statement",'
        '"keywords":["kw1","kw2"],"alt_phrases":["spoken phrasing 1","spoken phrasing 2"],'
        '"followup":"one short follow-up question","marks":2}]}]}\n\n'
        f"Questions:\n{json.dumps(payload_qs, ensure_ascii=True)}"
    )
    try:
        client = ollama.Client(host=host, timeout=timeout_seconds)
        resp = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": "Output valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            format="json",
            options={"temperature": 0.0},
        )
        content = ""
        if isinstance(resp, dict):
            content = str((resp.get("message") or {}).get("content") or "")
        else:
            msg = getattr(resp, "message", None)
            content = str(getattr(msg, "content", "") or "")
        data = json.loads(content)
        raw_items = data.get("items") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        out: dict[str, list[dict[str, Any]]] = {}
        expected_by_qid = {q["q_id"]: float(q["max_marks"]) for q in batch}
        if isinstance(raw_items, list):
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                qid = str(entry.get("q_id") or "").strip()
                if qid not in expected_by_qid:
                    continue
                concepts = _rebalance_concept_marks(entry.get("concepts") or [], expected_by_qid[qid])
                if concepts:
                    out[qid] = concepts
        return out, bool(out)
    except Exception as exc:
        logger.warning("Offline question-paper LLM concept proposal fell back to manual entry: %s", exc)
        return {}, False


def parse_question_paper_pdf(
    raw: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
    set_id_hint: str | None = None,
    uploads_dir: Path = DEFAULT_UPLOADS_DIR,
    batch_id: str | None = None,
    ollama_model: str = "qwen2.5:3b",
    batch_size: int = 4,
    timeout_seconds: float = PDF_PARSE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Validate, parse, and optionally LLM-propose concepts for a question paper PDF without saving to DB."""
    validate_pdf_upload(raw, filename=filename, content_type=content_type)
    parsed = _run_with_timeout(_extract_questions_sync, raw, timeout_seconds=timeout_seconds)

    from app.question_sets import PRESET_SET_LABELS, normalize_set_alias_token

    bid = batch_id or uuid4().hex[:12]
    stem = Path(filename or f"set_{bid}").stem
    if set_id_hint and set_id_hint.strip():
        slug = normalize_set_alias_token(set_id_hint) or f"set-{bid}"
        suggested_label = PRESET_SET_LABELS.get(slug) or set_id_hint.strip()
    else:
        slug = "set-1"
        suggested_label = PRESET_SET_LABELS["set-1"]

    q_prefix = (
        re.sub(r"[^A-Za-z0-9]+", "", slug).upper()[:6]
        if slug.startswith("set-")
        else (re.sub(r"[^A-Za-z0-9]+", "", slug.split("-")[0]).upper()[:6] or "Q")
    )

    draft_questions: list[dict[str, Any]] = []
    for idx, q in enumerate(parsed["questions"], start=1):
        draft_questions.append(
            {
                "q_id": f"{q_prefix}-{int(q.get('q_number') or idx):02d}",
                "question": q["question"],
                "max_marks": float(q["max_marks"]),
                "model_answer": q.get("model_answer"),
            }
        )

    # Query local qwen2.5:3b in small batches of <= 4 questions.
    step = max(1, min(4, int(batch_size)))
    ollama_used = False
    proposed_map: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(draft_questions), step):
        batch = draft_questions[start : start + step]
        batch_map, ok = _propose_concepts_batch_with_ollama(batch, model=ollama_model)
        if ok:
            ollama_used = True
        proposed_map.update(batch_map)

    preview_questions: list[dict[str, Any]] = []
    for q in draft_questions:
        qid = q["q_id"]
        concepts = proposed_map.get(qid)
        if concepts:
            needs_manual = False
            status_label = "suggested, please verify"
        else:
            needs_manual = True
            status_label = "needs manual entry"
            concepts = [
                {
                    "id": "c1",
                    "text": "",
                    "keywords": [],
                    "alt_phrases": [],
                    "followup": "",
                    "marks": float(q["max_marks"]),
                    "llm_suggested": False,
                    "needs_manual_entry": True,
                }
            ]
        preview_questions.append(
            {
                "q_id": qid,
                "question": q["question"],
                "max_marks": float(q["max_marks"]),
                "model_answer": q["model_answer"],
                "needs_manual_entry": needs_manual,
                "proposal_status": status_label,
                "concepts": concepts,
            }
        )

    result_payload = {
        "batch_id": bid,
        "suggested_set_id": slug,
        "suggested_label": suggested_label,
        "page_count": parsed["page_count"],
        "ollama_used": ollama_used,
        "total_questions": len(preview_questions),
        "questions": preview_questions,
    }
    pdf_path, parse_json_path = save_uploaded_pdf_and_result(
        raw,
        result_payload,
        batch_id=bid,
        kind="questions",
        uploads_dir=uploads_dir,
    )
    result_payload["stored_pdf_path"] = pdf_path.as_posix()
    result_payload["stored_parse_path"] = parse_json_path.as_posix()
    return result_payload
