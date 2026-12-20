"""Dev-only script to load sample questions and demo students when VIVA_DEV_MODE=1."""

from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session

# Ensure repository root is importable when invoked as `python scripts/load_demo_data.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.database import SessionLocal, init_db
from app.models import Question, QuestionSet, Student

FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
ENROLLMENTS_DIR = REPO_ROOT / "data" / "enrollments"


def seed_fixture_questions(
    db: Session,
    *,
    bank_path: Path = FIXTURES_DIR / "question_bank.json",
    sets_path: Path = FIXTURES_DIR / "question_sets.json",
) -> dict[str, int]:
    """Load test fixture question sets and questions into the given SQLAlchemy Session."""
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    sets_cfg = json.loads(sets_path.read_text(encoding="utf-8"))
    by_qid = {str(item["q_id"]): item for item in bank}
    now = datetime.now(timezone.utc)

    sets_added = 0
    questions_added = 0
    for set_id, meta in sets_cfg.items():
        qset = db.get(QuestionSet, set_id)
        if qset is None:
            qset = QuestionSet(
                id=set_id,
                label=str(meta.get("label") or set_id),
                shuffle=bool(meta.get("shuffle", False)),
                created_at=now,
            )
            db.add(qset)
            db.flush()
            sets_added += 1

        existing_qids = {
            row.q_id
            for row in db.query(Question).filter(Question.question_set_id == set_id).all()
        }
        qids = meta.get("questions") or [str(item["q_id"]) for item in bank]
        for idx, qid in enumerate(qids):
            if qid in existing_qids or qid not in by_qid:
                continue
            item = by_qid[qid]
            db.add(
                Question(
                    q_id=qid,
                    question_set_id=set_id,
                    order_index=idx,
                    question=str(item["question"]),
                    max_marks=float(item.get("max_marks", 5.0)),
                    model_answer=item.get("model_answer"),
                    concepts_json=json.dumps(item.get("concepts") or []),
                )
            )
            questions_added += 1
    db.commit()
    return {"sets_added": sets_added, "questions_added": questions_added}


def load_demo_data_into_db(
    db: Session,
    *,
    fixtures_dir: Path = FIXTURES_DIR,
    enrollments_dir: Path = ENROLLMENTS_DIR,
) -> dict[str, int]:
    """Seed fixture question sets and 2 rehearsal demo students into db (VIVA_DEV_MODE=1 only)."""
    if os.environ.get("VIVA_DEV_MODE", "").strip() != "1":
        raise PermissionError("Refusing to load demo data: VIVA_DEV_MODE=1 is required.")

    counts = seed_fixture_questions(
        db,
        bank_path=fixtures_dir / "question_bank.json",
        sets_path=fixtures_dir / "question_sets.json",
    )

    enrollments_dir.mkdir(parents=True, exist_ok=True)
    sample_face = fixtures_dir / "assets" / "normal_face.jpg"
    now = datetime.now(timezone.utc)
    students_added = 0
    for sid, name, qset_id in (
        ("DEMO-001", "Demo Student One", "dbms-quick"),
        ("DEMO-002", "Demo Student Two", "dbms-set-1"),
    ):
        if db.get(Student, sid) is not None:
            continue
        photo_path: str | None = None
        if sample_face.exists():
            dest = enrollments_dir / f"{sid}_demo.jpg"
            shutil.copy2(sample_face, dest)
            photo_path = dest.as_posix()
        db.add(
            Student(
                id=sid,
                name=name,
                enrollment_photo_path=photo_path,
                question_set_id=qset_id,
                created_at=now,
            )
        )
        students_added += 1
    db.commit()
    counts["students_added"] = students_added
    return counts


def main() -> int:
    """CLI entry point gated strictly on VIVA_DEV_MODE=1."""
    if os.environ.get("VIVA_DEV_MODE", "").strip() != "1":
        print(
            "ERROR: VIVA_DEV_MODE=1 must be set to load demo data. "
            "Demo data is disabled in normal/production mode.",
            file=sys.stderr,
        )
        return 1

    init_db()
    with SessionLocal() as db:
        result = load_demo_data_into_db(db)
    print(f"Demo data loaded: {json.dumps(result)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
