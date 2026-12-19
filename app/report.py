"""Consolidated session report builder and HTML formatter."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session as OrmSession

from app.models import Answer, Incident, Session, Student
from app.scorer import get_question_by_id, score_answer

DEFAULT_REPORT_CONFIG_PATH = Path("data/report_config.json")
UNAUTHORIZED_OBJECT_TYPES = frozenset({"cell_phone", "laptop", "book"})


def get_incident_category(incident_type: str) -> str:
    """Group specific object detections (phone/laptop/book) under 'unauthorized_object'."""
    if incident_type.lower() in UNAUTHORIZED_OBJECT_TYPES:
        return "unauthorized_object"
    return incident_type


class ReportConfig(BaseModel):
    """Configurable incident count thresholds for session risk classification."""

    medium_risk_min_incidents: int = Field(default=1, ge=1)
    high_risk_min_incidents: int = Field(default=3, ge=1)


def load_report_config(config_path: Path = DEFAULT_REPORT_CONFIG_PATH) -> ReportConfig:
    """Load report risk thresholds from JSON or fall back to defaults."""
    if not config_path.exists():
        return ReportConfig()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return ReportConfig.model_validate(raw)


def compute_overall_risk(incident_count: int, config: ReportConfig) -> str:
    """Classify overall session malpractice risk as low, medium, or high."""
    if incident_count >= config.high_risk_min_incidents:
        return "high"
    if incident_count >= config.medium_risk_min_incidents:
        return "medium"
    return "low"


def _compute_duration_seconds(session: Session) -> float:
    """Compute session duration in seconds, handling naive SQLite timestamps safely."""
    start = session.started_at
    end = session.ended_at or datetime.now(timezone.utc)
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return round(max(0.0, (end - start).total_seconds()), 2)


def _extract_concept_lists(answer: Answer, question: dict[str, Any] | None) -> tuple[list[str], list[str]]:
    """Return (concepts_covered, concepts_missed) from stored JSON or scorer fallback."""
    concepts_payload: list[dict[str, Any]] = []
    if answer.concepts_json:
        try:
            concepts_payload = json.loads(answer.concepts_json)
        except json.JSONDecodeError:
            concepts_payload = []
    elif question is not None and answer.transcript:
        concepts_payload = score_answer(answer.transcript, question)["concepts"]

    covered = [str(c["id"]) for c in concepts_payload if c.get("covered")]
    missed = [str(c["id"]) for c in concepts_payload if not c.get("covered")]
    return covered, missed


def build_session_report(
    db: OrmSession,
    session_id: str,
    config: ReportConfig | None = None,
) -> dict[str, Any]:
    """Assemble consolidated JSON report dictionary for a viva session."""
    cfg = config or load_report_config()
    session = db.get(Session, session_id)
    if session is None:
        raise ValueError(f"Session '{session_id}' not found.")

    student = db.get(Student, session.student_id)
    incidents = (
        db.query(Incident)
        .filter(Incident.session_id == session_id)
        .order_by(Incident.id.asc())
        .all()
    )
    answers = (
        db.query(Answer)
        .filter(Answer.session_id == session_id)
        .order_by(Answer.id.asc())
        .all()
    )

    per_question: list[dict[str, Any]] = []
    for ans in answers:
        question = get_question_by_id(ans.question_id)
        q_text = question["question"] if question is not None else ans.question_id
        covered, missed = _extract_concept_lists(ans, question)
        ans_ref_status = getattr(ans, "refinement_status", "finalized") or "finalized"
        ans_llm_refined = bool(getattr(ans, "llm_refined", False))
        per_question.append(
            {
                "question_id": ans.question_id,
                "question": q_text,
                "transcript": ans.transcript or "",
                "marks": float(ans.subject_score or 0.0),
                "concepts_covered": covered,
                "concepts_missed": missed,
                "comm_score": float(ans.comm_score or 0.0),
                "refinement_status": ans_ref_status,
                "llm_refined": ans_llm_refined,
            }
        )

    subject_total = round(
        sum(float(a.subject_score) for a in answers if a.subject_score is not None),
        2,
    )
    comm_scores = [float(a.comm_score) for a in answers if a.comm_score is not None]
    comm_avg = round(sum(comm_scores) / len(comm_scores), 2) if comm_scores else 0.0
    any_pending = any(item["refinement_status"] == "pending" for item in per_question)
    llm_refined_answers = [item["question_id"] for item in per_question if item["llm_refined"]]

    incident_list = [
        {
            "type": inc.type,
            "category": get_incident_category(inc.type),
            "timestamp": inc.timestamp,
            "confidence": inc.confidence,
            "frame_path": inc.frame_path,
            "latency_ms": inc.latency_ms,
        }
        for inc in incidents
    ]
    grouped_flags = list(dict.fromkeys(item["category"] for item in incident_list))

    return {
        "student": {
            "id": student.id if student else session.student_id,
            "name": student.name if student else f"Student {session.student_id}",
            "enrollment_photo_path": student.enrollment_photo_path if student else None,
        },
        "identity_verified": bool(session.identity_verified),
        "subject_score_total": subject_total,
        "communication_score_avg": comm_avg,
        "per_question": per_question,
        "incidents": incident_list,
        "grouped_flags": grouped_flags,
        "overall_risk": compute_overall_risk(len(incident_list), cfg),
        "duration": _compute_duration_seconds(session),
        "status": session.status,
        "refinement_status": "pending" if any_pending else "finalized",
        "llm_refined": len(llm_refined_answers) > 0,
        "llm_refined_answers": llm_refined_answers,
    }


def render_report_html(report: dict[str, Any]) -> str:
    """Render a clean, self-contained HTML summary of the consolidated viva report."""
    student = report["student"]
    risk = str(report["overall_risk"]).upper()
    risk_color = {"LOW": "#1b7f3b", "MEDIUM": "#b45309", "HIGH": "#b91c1c"}.get(risk, "#374151")
    ref_status = str(report.get("refinement_status", "finalized"))
    llm_refined_answers = [str(qid) for qid in (report.get("llm_refined_answers") or [])]

    question_rows = []
    for item in report["per_question"]:
        item_status = str(item.get("refinement_status", "finalized"))
        if item_status == "pending":
            scoring_label = "refining..."
        elif item.get("llm_refined"):
            scoring_label = "LLM-refined"
        else:
            scoring_label = "similarity"
        question_rows.append(
            "<tr>"
            f"<td>{html.escape(str(item['question']))}</td>"
            f"<td>{html.escape(str(item['transcript']))}</td>"
            f"<td>{item['marks']:.2f}</td>"
            f"<td>{html.escape(', '.join(item['concepts_covered']) or '-')}</td>"
            f"<td>{html.escape(', '.join(item['concepts_missed']) or '-')}</td>"
            f"<td>{item['comm_score']:.2f}</td>"
            f"<td>{html.escape(scoring_label)}</td>"
            "</tr>"
        )
    q_table_body = "".join(question_rows) or "<tr><td colspan='7'>No answers recorded.</td></tr>"

    incident_rows = []
    for inc in report["incidents"]:
        conf = f"{inc['confidence']:.2f}" if inc["confidence"] is not None else "-"
        cat = str(inc.get("category") or get_incident_category(str(inc["type"])))
        label = f"{cat} ({inc['type']})" if cat != inc["type"] else str(inc["type"])
        incident_rows.append(
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{html.escape(str(inc['timestamp']))}</td>"
            f"<td>{conf}</td>"
            f"<td>{html.escape(str(inc.get('frame_path') or '-'))}</td>"
            "</tr>"
        )
    inc_table_body = "".join(incident_rows) or "<tr><td colspan='4'>No malpractice incidents logged.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Viva Proctoring Report - {html.escape(str(student['id']))}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #111827; }}
    h1, h2 {{ margin-bottom: 0.5rem; }}
    .meta {{ display: flex; gap: 1.5rem; flex-wrap: wrap; margin: 1rem 0 1.5rem; padding: 1rem; background: #f3f4f6; border-radius: 8px; }}
    .badge {{ display: inline-block; padding: 0.2rem 0.6rem; border-radius: 4px; color: #fff; font-weight: 600; background: {risk_color}; }}
    table {{ width: 100%; border-collapse: collapse; margin-bottom: 2rem; }}
    th, td {{ border: 1px solid #d1d5db; padding: 0.55rem 0.75rem; text-align: left; vertical-align: top; }}
    th {{ background: #f9fafb; }}
  </style>
</head>
<body>
  <h1>Offline Viva Proctoring Report</h1>
  <div class="meta">
    <div><strong>Student:</strong> {html.escape(str(student['name']))} ({html.escape(str(student['id']))})</div>
    <div><strong>Identity Verified:</strong> {html.escape(str(report['identity_verified']))}</div>
    <div><strong>Status:</strong> {html.escape(str(report['status']))}</div>
    <div><strong>Refinement:</strong> {html.escape(ref_status)}</div>
    <div><strong>LLM-Refined Answers:</strong> {html.escape(', '.join(llm_refined_answers) or 'None')}</div>
    <div><strong>Duration:</strong> {report['duration']:.2f}s</div>
    <div><strong>Subject Score Total:</strong> {report['subject_score_total']:.2f}</div>
    <div><strong>Communication Avg:</strong> {report['communication_score_avg']:.2f}/10</div>
    <div><strong>Overall Risk:</strong> <span class="badge">{risk}</span></div>
  </div>
  <h2>Per-Question Evaluation</h2>
  <table>
    <thead>
      <tr><th>Question</th><th>Transcript</th><th>Marks</th><th>Covered Concepts</th><th>Missed Concepts</th><th>Comm Score</th><th>Scoring</th></tr>
    </thead>
    <tbody>{q_table_body}</tbody>
  </table>
  <h2>Malpractice Incidents ({len(report['incidents'])})</h2>
  <table>
    <thead>
      <tr><th>Type</th><th>Timestamp</th><th>Confidence</th><th>Frame Path</th></tr>
    </thead>
    <tbody>{inc_table_body}</tbody>
  </table>
</body>
</html>
"""
