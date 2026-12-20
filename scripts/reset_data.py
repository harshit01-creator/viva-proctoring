"""Wipe all students, sessions, answers, incidents, question sets, and stored media."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sqlalchemy.orm import Session

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.database import SessionLocal, init_db
from app.default_questions import DEFAULT_VIVA_SET_ID, ensure_default_question_set
from app.models import (
    Answer,
    AttemptGrant,
    DeletionAuditLog,
    Incident,
    Question,
    QuestionSet,
    Session as VivaSession,
    Student,
)

DEFAULT_CLEAN_DIRS = (
    REPO_ROOT / "data" / "incidents",
    REPO_ROOT / "data" / "uploads",
    REPO_ROOT / "data" / "enrollments",
)


def _clear_directory_contents(folder: Path) -> int:
    """Remove generated files inside folder while preserving folder/.gitkeep."""
    if not folder.exists():
        return 0
    removed = 0
    for item in list(folder.iterdir()):
        if item.name == ".gitkeep":
            continue
        if item.is_file():
            item.unlink(missing_ok=True)
            removed += 1
        elif item.is_dir():
            for nested in sorted(item.rglob("*"), reverse=True):
                if nested.is_file():
                    nested.unlink(missing_ok=True)
                    removed += 1
                elif nested.is_dir():
                    nested.rmdir()
            item.rmdir()
    return removed


def reset_all_data(
    db: Session,
    *,
    media_dirs: tuple[Path, ...] = DEFAULT_CLEAN_DIRS,
) -> dict[str, int]:
    """Delete all students/sessions/incidents/uploaded sets and media while keeping the default question set."""
    deleted = {
        "incidents": db.query(Incident).delete(synchronize_session=False),
        "answers": db.query(Answer).delete(synchronize_session=False),
        "sessions": db.query(VivaSession).delete(synchronize_session=False),
        "attempt_grants": db.query(AttemptGrant).delete(synchronize_session=False),
        "students": db.query(Student).delete(synchronize_session=False),
        "deletion_audit_logs": db.query(DeletionAuditLog).delete(synchronize_session=False),
        "questions": db.query(Question).filter(Question.question_set_id != DEFAULT_VIVA_SET_ID).delete(synchronize_session=False),
        "question_sets": db.query(QuestionSet).filter(QuestionSet.id != DEFAULT_VIVA_SET_ID).delete(synchronize_session=False),
    }
    db.commit()
    ensure_default_question_set(db)
    files_removed = sum(_clear_directory_contents(d) for d in media_dirs)
    model_cache = REPO_ROOT / "data" / "model_answers_cache.json"
    if model_cache.is_file():
        model_cache.unlink(missing_ok=True)
        files_removed += 1
    deleted["files_removed"] = files_removed
    return deleted


def main(argv: list[str] | None = None) -> int:
    """Prompt for confirmation (unless --yes) and wipe all runtime data."""
    parser = argparse.ArgumentParser(description="Reset all Viva Proctoring DB rows and media.")
    parser.add_argument("--yes", "-y", action="store_true", help="Skip interactive confirmation.")
    args = parser.parse_args(argv)

    if not args.yes:
        reply = input(
            "This will permanently delete ALL students, sessions, answers, incidents, "
            "question sets, and uploaded/incident photos. Type 'yes' to continue: "
        ).strip()
        if reply.lower() != "yes":
            print("Aborted. No data deleted.")
            return 1

    init_db()
    with SessionLocal() as db:
        summary = reset_all_data(db)
    print(f"Reset complete: {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
