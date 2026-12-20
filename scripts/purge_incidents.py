"""Purge expired incident face photos older than data/risk_config.json retention days."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session as OrmSession

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import SessionLocal, init_db  # noqa: E402
from app.models import Answer, Incident  # noqa: E402
from app.monitor import load_monitor_config  # noqa: E402
from app.report import load_report_config  # noqa: E402

INCIDENT_MEDIA_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".mp4", ".wav"})
IMAGE_EXTENSIONS = INCIDENT_MEDIA_EXTENSIONS


def purge_old_incident_photos(
    incidents_dir: Path | None = None,
    retention_days: int | None = None,
    db: OrmSession | None = None,
    dry_run: bool = False,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Delete incident photo files older than retention_days and clear matching DB frame_path."""
    cfg = load_report_config()
    days = int(retention_days if retention_days is not None else cfg.incident_retention_days)
    target_dir = incidents_dir or Path(load_monitor_config().incidents_dir)
    if not target_dir.exists():
        return {"deleted": [], "kept": 0, "retention_days": days}

    cutoff = (now_ts if now_ts is not None else time.time()) - (days * 86400.0)
    deleted_names: list[str] = []
    kept = 0

    for entry in sorted(target_dir.iterdir()):
        if not entry.is_file() or entry.suffix.lower() not in INCIDENT_MEDIA_EXTENSIONS:
            continue
        if entry.stat().st_mtime < cutoff:
            deleted_names.append(entry.name)
            if not dry_run:
                entry.unlink(missing_ok=True)
        else:
            kept += 1

    if db is not None and deleted_names and not dry_run:
        deleted_set = set(deleted_names)
        for inc in db.query(Incident).filter(Incident.frame_path.isnot(None)).all():
            if Path(str(inc.frame_path).replace("\\", "/")).name in deleted_set:
                inc.frame_path = None
        for inc in db.query(Incident).filter(Incident.clip_path.isnot(None)).all():
            if Path(str(inc.clip_path).replace("\\", "/")).name in deleted_set:
                inc.clip_path = None
        for ans in db.query(Answer).filter(Answer.audio_path.isnot(None)).all():
            if Path(str(ans.audio_path).replace("\\", "/")).name in deleted_set:
                ans.audio_path = None
        db.commit()

    return {"deleted": deleted_names, "kept": kept, "retention_days": days}


def main() -> None:
    """CLI entrypoint to delete aged incident photos per retention policy."""
    parser = argparse.ArgumentParser(description="Purge incident photos older than retention_days.")
    parser.add_argument("--days", type=int, default=None, help="Override incident_retention_days from data/risk_config.json.")
    parser.add_argument("--dir", type=Path, default=None, help="Override incidents directory path.")
    parser.add_argument("--dry-run", action="store_true", help="List files that would be deleted without removing them.")
    parser.add_argument("--skip-db", action="store_true", help="Do not clear frame_path references in SQLite.")
    args = parser.parse_args()

    db: OrmSession | None = None
    if not args.skip_db and not args.dry_run:
        init_db()
        db = SessionLocal()
    try:
        res = purge_old_incident_photos(
            incidents_dir=args.dir,
            retention_days=args.days,
            db=db,
            dry_run=args.dry_run,
        )
        print(
            f"Purge ({'dry-run' if args.dry_run else 'applied'}, retention={res['retention_days']}d): "
            f"deleted={len(res['deleted'])}, kept={res['kept']}"
        )
    finally:
        if db is not None:
            db.close()


if __name__ == "__main__":
    main()
