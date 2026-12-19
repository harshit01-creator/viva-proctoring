"""Optional CSV roster importer mapping student_id, name, and enrollment_photo_path."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session as OrmSession

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import SessionLocal, init_db  # noqa: E402
from app.models import Student  # noqa: E402


def import_roster_csv(csv_path: Path, db: OrmSession) -> dict[str, Any]:
    """Upsert Student records from a CSV file (columns: student_id, name, enrollment_photo_path)."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Roster CSV not found: {csv_path}")

    created = 0
    updated = 0
    skipped = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            sid = str(row.get("student_id") or "").strip()
            if not sid:
                skipped += 1
                continue
            name = str(row.get("name") or f"Student {sid}").strip() or f"Student {sid}"
            raw_photo = str(row.get("enrollment_photo_path") or "").strip()
            photo_path = raw_photo or None

            existing = db.get(Student, sid)
            if existing is None:
                db.add(Student(id=sid, name=name, enrollment_photo_path=photo_path))
                created += 1
            else:
                existing.name = name
                if photo_path is not None:
                    existing.enrollment_photo_path = photo_path
                updated += 1

    db.commit()
    return {"created": created, "updated": updated, "skipped": skipped}


def main() -> None:
    """CLI entrypoint to import a student roster CSV into the SQLite database."""
    parser = argparse.ArgumentParser(description="Import student roster CSV into SQLite.")
    parser.add_argument("--csv", required=True, help="Path to CSV with student_id,name,enrollment_photo_path")
    args = parser.parse_args()

    init_db()
    db = SessionLocal()
    try:
        stats = import_roster_csv(Path(args.csv), db)
        print(f"Roster import complete: created={stats['created']} updated={stats['updated']} skipped={stats['skipped']}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
