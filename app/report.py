"""Consolidated session report builder and HTML formatter."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session as OrmSession

from app.models import Answer, AttemptGrant, Incident, QuestionSet, Session, Student
from app.question_sets import format_instructor_set_label, format_set_display
from app.scorer import communication_score, get_question_by_id, score_answer

DEFAULT_RISK_CONFIG_PATH = Path("data/risk_config.json")
DEFAULT_REPORT_CONFIG_PATH = Path("data/report_config.json")
UNAUTHORIZED_OBJECT_TYPES = frozenset({"cell_phone", "laptop", "book"})
BROWSER_INTEGRITY_TYPES = frozenset(
    {"tab_switch", "window_blur", "fullscreen_exit", "copy_paste_attempt", "devtools_shortcut"}
)
SECURITY_EVENT_TYPES = frozenset(
    {"tamper_attempt", "reuse_attempt", "identity_mismatch", "different_person"}
)
ALLOWED_EVENT_TYPES = (
    frozenset({"phone_detected", "gaze_away", "no_face", "multiple_faces", "unauthorized_object"})
    | UNAUTHORIZED_OBJECT_TYPES
    | BROWSER_INTEGRITY_TYPES
    | SECURITY_EVENT_TYPES
)


def get_incident_category(incident_type: str) -> str:
    """Group object detections under 'unauthorized_object' and browser events under 'browser_integrity'."""
    normalized = incident_type.lower()
    if normalized in UNAUTHORIZED_OBJECT_TYPES:
        return "unauthorized_object"
    if normalized in BROWSER_INTEGRITY_TYPES:
        return "browser_integrity"
    return incident_type


class ReportConfig(BaseModel):
    """Configurable incident count and browser-integrity thresholds for session risk classification."""

    medium_risk_min_incidents: int = Field(default=1, ge=1)
    high_risk_min_incidents: int = Field(default=3, ge=1)
    browser_medium_min_violations: int = Field(default=1, ge=1)
    browser_high_min_violations: int = Field(default=3, ge=1)
    browser_high_seconds_away: float = Field(default=30.0, gt=0.0)
    max_violations: int = Field(default=5, ge=1)
    warn_at: int | None = Field(default=None, ge=0)
    incident_retention_days: int = Field(default=30, ge=1)
    face_recheck_interval_minutes: float = Field(default=5.0, ge=0.0)
    face_recheck_consecutive_failures: int = Field(default=3, ge=1, le=10)
    contract_mode: bool = Field(default=True)


def effective_warn_at(config: ReportConfig) -> int:
    """Return configured warn_at threshold or default max_violations - 2."""
    if config.warn_at is not None:
        return int(config.warn_at)
    return max(1, int(config.max_violations) - 2)


def compute_warning_level(violation_count: int, warn_at: int, max_violations: int) -> str:
    """Classify current violation severity for student warnings and auto-termination."""
    if violation_count >= max_violations:
        return "terminated"
    if max_violations >= 2 and violation_count == max_violations - 1:
        return "final"
    if violation_count >= warn_at:
        return "warn"
    return "none"


def load_report_config(config_path: Path | None = None) -> ReportConfig:
    """Load risk thresholds from data/risk_config.json (or report_config.json fallback)."""
    target = config_path
    if target is None:
        target = DEFAULT_RISK_CONFIG_PATH if DEFAULT_RISK_CONFIG_PATH.exists() else DEFAULT_REPORT_CONFIG_PATH
    if not target.exists():
        return ReportConfig()
    raw = json.loads(target.read_text(encoding="utf-8"))
    return ReportConfig.model_validate(raw)


def _extract_seconds_away(incident: Any) -> float | None:
    """Extract optional seconds_away metric from an Incident ORM row or dict."""
    raw_val = incident.get("seconds_away") if isinstance(incident, dict) else getattr(incident, "seconds_away", None)
    if raw_val is None and isinstance(incident, dict) and isinstance(incident.get("data"), dict):
        raw_val = incident["data"].get("seconds_away")
    if raw_val is None:
        return None
    return round(float(raw_val), 2)


def summarize_browser_integrity(incidents: list[Any]) -> dict[str, Any]:
    """Summarize browser-integrity incident counts per type and total seconds away."""
    counts_by_type: dict[str, int] = {}
    total_count = 0
    total_seconds = 0.0
    for inc in incidents:
        inc_type = str(inc["type"] if isinstance(inc, dict) else inc.type).lower()
        if inc_type not in BROWSER_INTEGRITY_TYPES:
            continue
        total_count += 1
        counts_by_type[inc_type] = counts_by_type.get(inc_type, 0) + 1
        sec = _extract_seconds_away(inc)
        if sec is not None:
            total_seconds += sec
    return {
        "total_count": total_count,
        "total_seconds_away": round(total_seconds, 2),
        "counts_by_type": counts_by_type,
    }


def compute_overall_risk(
    incident_count: int,
    config: ReportConfig,
    browser_violation_count: int = 0,
    browser_seconds_away: float = 0.0,
) -> str:
    """Classify overall session malpractice risk as low, medium, or high."""
    if (
        incident_count >= config.high_risk_min_incidents
        or browser_violation_count >= config.browser_high_min_violations
        or browser_seconds_away > config.browser_high_seconds_away
    ):
        return "high"
    if (
        incident_count >= config.medium_risk_min_incidents
        or browser_violation_count >= config.browser_medium_min_violations
    ):
        return "medium"
    return "low"


def _compute_duration_seconds(session: Session) -> float:
    """Compute session duration in seconds, preferring stored finalized duration_seconds."""
    stored_dur = getattr(session, "duration_seconds", None)
    if stored_dur is not None and session.status in ("completed", "terminated_violations", "blocked"):
        return round(max(0.0, float(stored_dur)), 2)
    start = session.started_at
    end = session.ended_at or datetime.now(timezone.utc)
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return round(max(0.0, (end - start).total_seconds()), 2)


def _serialize_incident(inc: Incident) -> dict[str, Any]:
    """Convert an Incident ORM row into a unified report/timeline dictionary."""
    raw_data_json = getattr(inc, "data_json", None)
    parsed_data: dict[str, Any] | None = None
    if raw_data_json:
        try:
            loaded = json.loads(raw_data_json)
            if isinstance(loaded, dict):
                parsed_data = loaded
        except json.JSONDecodeError:
            parsed_data = None
    return {
        "type": inc.type,
        "category": get_incident_category(inc.type),
        "timestamp": inc.timestamp,
        "confidence": inc.confidence,
        "frame_path": inc.frame_path,
        "clip_path": getattr(inc, "clip_path", None),
        "latency_ms": inc.latency_ms,
        "seconds_away": _extract_seconds_away(inc),
        "data": parsed_data,
    }


def finalize_session_record(
    db: OrmSession,
    session: Session,
    config: ReportConfig | None = None,
) -> dict[str, Any]:
    """Finalize ended_at, duration_seconds, and consolidated report_json immediately."""
    cfg = config or load_report_config()
    if session.ended_at is None:
        session.ended_at = datetime.now(timezone.utc)
    start = session.started_at
    end = session.ended_at
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    session.duration_seconds = round(max(0.0, (end - start).total_seconds()), 2)
    db.flush()
    report_data = build_session_report(db, session.id, config=cfg)
    session.report_json = json.dumps(report_data)
    return report_data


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
    transcript_notes: list[dict[str, Any]] = []
    for ans in answers:
        ans_ref_status = getattr(ans, "refinement_status", "finalized") or "finalized"
        if ans_ref_status == "transcript_only":
            transcript_notes.append(
                {
                    "question_id": ans.question_id,
                    "transcript": ans.transcript or "",
                }
            )
            continue
        question = get_question_by_id(ans.question_id, db=db, question_set_id=session.question_set_id)
        q_text = question["question"] if question is not None else ans.question_id
        covered, missed = _extract_concept_lists(ans, question)
        ans_llm_refined = bool(getattr(ans, "llm_refined", False))
        copied_ind = None
        raw_copied_json = getattr(ans, "copied_indicator_json", None)
        if raw_copied_json:
            try:
                loaded_ind = json.loads(raw_copied_json)
                if isinstance(loaded_ind, dict):
                    copied_ind = loaded_ind
            except json.JSONDecodeError:
                copied_ind = None
        comm_conf: float | None = None
        comm_note: str | None = None
        raw_comm_json = getattr(ans, "comm_details_json", None)
        if raw_comm_json:
            try:
                loaded_comm = json.loads(raw_comm_json)
                if isinstance(loaded_comm, dict) and loaded_comm.get("confidence") is not None:
                    comm_conf = float(loaded_comm["confidence"])
                    comm_note = str(loaded_comm.get("confidence_note") or "Heuristic sub-score only; not validated.")
            except json.JSONDecodeError:
                pass
        if comm_conf is None and ans.comm_score is not None:
            est_dur = max(1.0, len((ans.transcript or "").split()) / 2.2) if (ans.transcript or "").strip() else 1.0
            fb_comm = communication_score(ans.transcript or "", est_dur)
            comm_conf = float(fb_comm["confidence"])
            comm_note = str(fb_comm.get("confidence_note") or "Heuristic sub-score only; not validated.")
        per_question.append(
            {
                "question_id": ans.question_id,
                "question": q_text,
                "transcript": ans.transcript or "",
                "marks": float(ans.subject_score or 0.0),
                "concepts_covered": covered,
                "concepts_missed": missed,
                "comm_score": float(ans.comm_score or 0.0),
                "comm_confidence_heuristic": comm_conf,
                "comm_confidence_note": comm_note,
                "refinement_status": ans_ref_status,
                "llm_refined": ans_llm_refined,
                "audio_path": getattr(ans, "audio_path", None),
                "copied_indicator": copied_ind,
            }
        )

    subject_total = round(
        sum(float(a.subject_score) for a in answers if a.subject_score is not None),
        2,
    )
    comm_scores = [float(a.comm_score) for a in answers if a.comm_score is not None]
    comm_avg = round(sum(comm_scores) / len(comm_scores), 2) if comm_scores else 0.0
    conf_scores = [float(item["comm_confidence_heuristic"]) for item in per_question if item.get("comm_confidence_heuristic") is not None]
    conf_avg = round(sum(conf_scores) / len(conf_scores), 2) if conf_scores else 0.0
    any_pending = any(item["refinement_status"] == "pending" for item in per_question)
    llm_refined_answers = [item["question_id"] for item in per_question if item["llm_refined"]]

    incident_list = [_serialize_incident(inc) for inc in incidents]
    prestart_security = (
        db.query(Incident)
        .filter(
            Incident.session_id.is_(None),
            Incident.student_id == session.student_id,
        )
        .order_by(Incident.id.asc())
        .all()
    )
    attempt_num = int(getattr(session, "attempt_number", 1) or 1)
    security_events = [
        _serialize_incident(inc)
        for inc in prestart_security
        if inc.attempt_number is None or int(inc.attempt_number) == attempt_num
    ] + [
        item for item in incident_list if str(item["type"]) in SECURITY_EVENT_TYPES
    ]
    grants = (
        db.query(AttemptGrant)
        .filter(AttemptGrant.student_id == session.student_id)
        .order_by(AttemptGrant.attempt_number.asc())
        .all()
    )
    grants_list = [
        {
            "attempt_number": g.attempt_number,
            "reason": g.reason,
            "granted_at": g.granted_at.isoformat() if g.granted_at else "",
        }
        for g in grants
    ]

    grouped_flags = list(dict.fromkeys(item["category"] for item in incident_list))
    browser_summary = summarize_browser_integrity(incident_list)
    max_violations = int(cfg.max_violations)
    warn_at = effective_warn_at(cfg)
    raw_vcount = getattr(session, "violation_count", None)
    violation_count = int(raw_vcount) if raw_vcount is not None and raw_vcount > 0 else len(incident_list)
    termination_reason = getattr(session, "termination_reason", None)
    is_auto_set = bool(getattr(session, "question_set_auto", False))
    qset_obj = db.get(QuestionSet, session.question_set_id) if session.question_set_id else None
    qset_label, qset_version = format_set_display(qset_obj, session.question_set_id or "")
    qset_display = format_instructor_set_label(qset_obj, session.question_set_id or "", is_auto=is_auto_set)

    return {
        "student": {
            "id": student.id if student else session.student_id,
            "name": student.name if student else f"Student {session.student_id}",
            "enrollment_photo_path": student.enrollment_photo_path if student else None,
        },
        "attempt_number": attempt_num,
        "question_set_id": session.question_set_id,
        "question_set_label": qset_label,
        "question_set_version": qset_version,
        "question_set_is_auto": is_auto_set,
        "question_set_display": qset_display,
        "identity_verified": bool(session.identity_verified),
        "subject_score_total": subject_total,
        "communication_score_avg": comm_avg,
        "confidence_heuristic_avg": conf_avg,
        "confidence_heuristic_note": "Heuristic sub-score only; not validated.",
        "per_question": per_question,
        "transcripts": transcript_notes,
        "incidents": incident_list,
        "violations": incident_list,
        "security_events": security_events,
        "reaccess_grants": grants_list,
        "violation_count": violation_count,
        "max_violations": max_violations,
        "warn_at": warn_at,
        "termination_reason": termination_reason,
        "grouped_flags": grouped_flags,
        "browser_integrity": browser_summary,
        "overall_risk": compute_overall_risk(
            max(len(incident_list), violation_count),
            cfg,
            browser_violation_count=browser_summary["total_count"],
            browser_seconds_away=browser_summary["total_seconds_away"],
        ),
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
        ci = item.get("copied_indicator")
        if isinstance(ci, dict):
            ev_txt = "; ".join(str(e) for e in (ci.get("evidence") or [])) or "No strong signals"
            ci_cell = (
                f"<strong>{html.escape(str(ci.get('level', 'low')).upper())}</strong>"
                f"<div style='font-size:0.78rem;color:#4b5563;'>{html.escape(ev_txt)}</div>"
                f"<div style='font-size:0.72rem;color:#6b7280;'>{html.escape(str(ci.get('disclaimer', '')))}</div>"
            )
        else:
            ci_cell = "-"
        audio_path = item.get("audio_path")
        audio_cell = ""
        if audio_path:
            afname = Path(str(audio_path).replace("\\", "/")).name
            aurl = f"/incidents/{html.escape(afname)}"
            audio_cell = f"<div style='margin-top:0.35rem;'><audio controls preload='none' src='{aurl}' style='height:28px;max-width:210px;'></audio></div>"
        question_rows.append(
            "<tr>"
            f"<td>{html.escape(str(item['question']))}</td>"
            f"<td>{html.escape(str(item['transcript']))}{audio_cell}</td>"
            f"<td>{item['marks']:.2f}</td>"
            f"<td>{html.escape(', '.join(item['concepts_covered']) or '-')}</td>"
            f"<td>{html.escape(', '.join(item['concepts_missed']) or '-')}</td>"
            f"<td>{item['comm_score']:.2f}<div style='font-size:0.75rem;color:#4b5563;'>Confidence (Heuristic, not validated): {float(item.get('comm_confidence_heuristic') or 0.0):.2f}/10</div></td>"
            f"<td>{html.escape(scoring_label)}</td>"
            f"<td>{ci_cell}</td>"
            "</tr>"
        )
    q_table_body = "".join(question_rows) or "<tr><td colspan='8'>No answers recorded.</td></tr>"

    incident_rows = []
    incident_types_seen: list[str] = []
    for inc in report["incidents"]:
        conf = f"{inc['confidence']:.2f}" if inc["confidence"] is not None else "-"
        sec_away = f"{inc['seconds_away']:.2f}s" if inc.get("seconds_away") is not None else "-"
        raw_type = str(inc["type"])
        if raw_type not in incident_types_seen:
            incident_types_seen.append(raw_type)
        cat = str(inc.get("category") or get_incident_category(raw_type))
        label = f"{cat} ({raw_type})" if cat != raw_type else raw_type
        frame_path = inc.get("frame_path")
        if frame_path:
            fname = Path(str(frame_path).replace("\\", "/")).name
            img_url = f"/incidents/{html.escape(fname)}"
            photo_cell = (
                f"<a href='{img_url}' target='_blank' title='Open full incident photo'>"
                f"<img src='{img_url}' alt='{html.escape(raw_type)}' "
                f"style='width:110px;height:75px;object-fit:cover;border-radius:4px;border:1px solid #d1d5db;display:block;' />"
                f"</a>"
            )
        else:
            photo_cell = "<span style='color:#6b7280;'>no photo available</span>"
        clip_path = inc.get("clip_path")
        if clip_path:
            cname = Path(str(clip_path).replace("\\", "/")).name
            curl = f"/incidents/{html.escape(cname)}"
            photo_cell += (
                f"<div style='margin-top:0.35rem;'>"
                f"<a href='{curl}' target='_blank' style='font-size:0.8rem;font-weight:600;color:#1d4ed8;'>Play 5s Clip</a>"
                f"</div>"
            )
        incident_rows.append(
            f"<tr data-inc-type='{html.escape(raw_type)}'>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{html.escape(str(inc['timestamp']))}</td>"
            f"<td>{conf}</td>"
            f"<td>{sec_away}</td>"
            f"<td>{photo_cell}</td>"
            "</tr>"
        )
    inc_table_body = "".join(incident_rows) or "<tr><td colspan='5'>No malpractice incidents logged.</td></tr>"
    type_options = "".join(
        f"<option value='{html.escape(t)}'>{html.escape(t)}</option>" for t in incident_types_seen
    )
    sec_rows = []
    for sec in (report.get("security_events") or []):
        s_path = sec.get("frame_path")
        if s_path:
            sfname = Path(str(s_path).replace("\\", "/")).name
            surl = f"/incidents/{html.escape(sfname)}"
            sphoto = (
                f"<a href='{surl}' target='_blank'>"
                f"<img src='{surl}' alt='{html.escape(str(sec['type']))}' "
                f"style='width:95px;height:65px;object-fit:cover;border-radius:4px;border:1px solid #d1d5db;' /></a>"
            )
        else:
            sphoto = "<span style='color:#6b7280;'>no photo available</span>"
        sconf = f"{sec['confidence']:.2f}" if sec.get("confidence") is not None else "-"
        sec_rows.append(
            f"<tr><td>{html.escape(str(sec['type']))}</td>"
            f"<td>{html.escape(str(sec['timestamp']))}</td>"
            f"<td>{sconf}</td>"
            f"<td>{html.escape(str(sec.get('data') or '-'))}</td>"
            f"<td>{sphoto}</td></tr>"
        )
    sec_table_body = "".join(sec_rows) or "<tr><td colspan='5'>No identity mismatch, tamper, or reuse events.</td></tr>"
    bi = report.get("browser_integrity") or {}
    bi_counts = ", ".join(f"{k}: {v}" for k, v in (bi.get("counts_by_type") or {}).items()) or "None"
    bi_summary_text = f"{bi.get('total_count', 0)} ({bi_counts}; {float(bi.get('total_seconds_away', 0.0)):.2f}s away)"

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
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <h1 style="margin:0;">Offline Viva Proctoring Report</h1>
    <form method="post" action="/logout" style="margin:0;">
      <button type="submit" style="padding:0.4rem 0.8rem;border:none;border-radius:6px;background:#334155;color:#fff;cursor:pointer;">Logout</button>
    </form>
  </div>
  <div class="meta">
    <div><strong>Student:</strong> {html.escape(str(student['name']))} ({html.escape(str(student['id']))})</div>
    <div><strong>Attempt:</strong> #{int(report.get('attempt_number', 1))}</div>
    <div><strong>Question Set:</strong> {html.escape(str(report.get('question_set_display') or f"{report.get('question_set_label') or report.get('question_set_id') or '-'} (v{int(report.get('question_set_version', 1))})"))} &middot; <code>{html.escape(str(report.get('question_set_id') or '-'))}</code></div>
    <div><strong>Identity Verified:</strong> {html.escape(str(report['identity_verified']))}</div>
    <div><strong>Status:</strong> {html.escape(str(report['status']))}</div>
    <div><strong>Violations:</strong> {int(report.get('violation_count', len(report['incidents'])))} / {int(report.get('max_violations', 5))}</div>
    {f"<div><strong>Termination Reason:</strong> {html.escape(str(report['termination_reason']))}</div>" if report.get('termination_reason') else ""}
    <div><strong>Refinement:</strong> {html.escape(ref_status)}</div>
    <div><strong>LLM-Refined Answers:</strong> {html.escape(', '.join(llm_refined_answers) or 'None')}</div>
    <div><strong>Duration:</strong> {report['duration']:.2f}s</div>
    <div><strong>Subject Score Total:</strong> {report['subject_score_total']:.2f}</div>
    <div><strong>Communication Avg:</strong> {report['communication_score_avg']:.2f}/10</div>
    <div><strong>Confidence (Heuristic, not validated):</strong> {float(report.get('confidence_heuristic_avg', 0.0)):.2f}/10</div>
    <div><strong>Overall Risk:</strong> <span class="badge">{risk}</span></div>
    <div><strong>Browser Integrity:</strong> {html.escape(bi_summary_text)}</div>
  </div>
  <h2>Per-Question Evaluation</h2>
  <table>
    <thead>
      <tr><th>Question</th><th>Transcript</th><th>Marks</th><th>Covered Concepts</th><th>Missed Concepts</th><th>Comm Score</th><th>Scoring</th><th>Possible Copied / AI-Read (Experimental, not validated)</th></tr>
    </thead>
    <tbody>{q_table_body}</tbody>
  </table>
  <h2>Malpractice Incidents ({len(report['incidents'])})</h2>
  <div style="margin-bottom:0.6rem;">
    <label for="report-type-filter"><strong>Filter by type:</strong></label>
    <select id="report-type-filter" onchange="var v=this.value,rows=document.querySelectorAll('#incident-tbody tr[data-inc-type]');for(var i=0;i<rows.length;i++){{rows[i].style.display=(v==='all'||rows[i].getAttribute('data-inc-type')===v)?'':'none';}}" style="margin-left:0.4rem;padding:0.25rem 0.5rem;">
      <option value="all">All types</option>
      {type_options}
    </select>
  </div>
  <table>
    <thead>
      <tr><th>Type</th><th>Timestamp</th><th>Confidence</th><th>Time Away</th><th>Photo</th></tr>
    </thead>
    <tbody id="incident-tbody">{inc_table_body}</tbody>
  </table>
  <h2>Identity Checks &amp; Security Events ({len(report.get('security_events') or [])})</h2>
  <table>
    <thead>
      <tr><th>Event</th><th>Timestamp</th><th>Distance</th><th>Details</th><th>Photo</th></tr>
    </thead>
    <tbody>{sec_table_body}</tbody>
  </table>
</body>
</html>
"""
