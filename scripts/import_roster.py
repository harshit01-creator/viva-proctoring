"""CSV roster importer mapping student_id, name, question_set_id, and optional enrollment_photo_path."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.assignments import import_roster_csv, import_roster_csv_stream, import_roster_csv_text  # noqa: E402
from app.database import SessionLocal, init_db  # noqa: E402

__all__ = ["import_roster_csv", "import_roster_csv_stream", "import_roster_csv_text", "main"]


def main() -> None:
    """CLI entrypoint to import a student roster CSV into the SQLite database."""
    parser = argparse.ArgumentParser(description="Import student roster CSV into SQLite.")
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to CSV with student_id,name,question_set_id,enrollment_photo_path",
    )
    args = parser.parse_args()

    init_db()
    db = SessionLocal()
    try:
        stats = import_roster_csv(Path(args.csv), db)
        print(
            f"Roster import complete: created={stats['created']} updated={stats['updated']} "
            f"skipped={stats['skipped']}"
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
