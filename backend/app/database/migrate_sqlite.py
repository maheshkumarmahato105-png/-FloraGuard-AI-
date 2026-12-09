"""Explicit, non-destructive, idempotent SQLite -> target database migration utility.

Preserves all request IDs, prediction fields, top-3 JSON payloads, uncertainty metrics,
and timestamps without modifying or deleting the source SQLite database.

Usage:
    python -m backend.app.database.migrate_sqlite --target postgresql+psycopg://...
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict

from sqlalchemy import select

from ..core.config import PROJECT_ROOT
from .database import DatabaseManager
from .models import PredictionHistory


def _parse_dt(val: Any) -> datetime:
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
    if isinstance(val, str) and val.strip():
        s = val.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def migrate_sqlite_records(
    source_sqlite_path: Path,
    target_database_url: str,
) -> Dict[str, Any]:
    """Copy all `prediction_history` records from SQLite into `target_database_url` idempotently."""
    src = Path(source_sqlite_path)
    if not src.exists():
        raise FileNotFoundError(f"Source SQLite database does not exist: {src}")

    # Open source read-only via SQLite URI so source file cannot be mutated
    src_uri = f"file:{src.resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(src_uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute("SELECT * FROM prediction_history ORDER BY id ASC").fetchall()
    finally:
        con.close()

    target_db = DatabaseManager(target_database_url)
    target_db.init_db()

    inserted = 0
    skipped = 0
    sample_verified: list[str] = []

    try:
        with target_db.SessionLocal() as session:
            with session.begin():
                existing_ids = set(
                    session.execute(select(PredictionHistory.request_id)).scalars().all()
                )
                for row in rows:
                    row_dict = dict(row)
                    req_id = str(row_dict["request_id"])
                    if req_id in existing_ids:
                        skipped += 1
                        continue

                    record = PredictionHistory(
                        request_id=req_id,
                        created_at=_parse_dt(row_dict.get("created_at")),
                        status=str(row_dict["status"]),
                        predicted_class=row_dict.get("predicted_class"),
                        is_healthy=(
                            bool(row_dict["is_healthy"])
                            if row_dict.get("is_healthy") is not None
                            else None
                        ),
                        confidence=(
                            float(row_dict["confidence"])
                            if row_dict.get("confidence") is not None
                            else None
                        ),
                        top_predictions_json=row_dict.get("top_predictions_json"),
                        entropy=float(row_dict.get("entropy") or 0.0),
                        margin=float(row_dict.get("margin") or 0.0),
                        is_uncertain=bool(row_dict.get("is_uncertain")),
                        rejection_reason=row_dict.get("rejection_reason"),
                        model_name=str(row_dict["model_name"]),
                        checkpoint_id=str(row_dict["checkpoint_id"]),
                        image_id=str(row_dict["image_id"]),
                        image_retained=bool(row_dict.get("image_retained")),
                        explanation_available=bool(row_dict.get("explanation_available")),
                        explanation_method=row_dict.get("explanation_method"),
                        heatmap_filename=row_dict.get("heatmap_filename"),
                        overlay_filename=row_dict.get("overlay_filename"),
                        storage_backend=row_dict.get("storage_backend") or "local",
                        heatmap_object_key=row_dict.get("heatmap_object_key"),
                        overlay_object_key=row_dict.get("overlay_object_key"),
                    )
                    session.add(record)
                    existing_ids.add(req_id)
                    inserted += 1

            # Post-migration count & JSON integrity check
            with session.begin():
                total_target = len(
                    session.execute(select(PredictionHistory.request_id)).scalars().all()
                )
                samples = (
                    session.execute(
                        select(PredictionHistory)
                        .where(PredictionHistory.top_predictions_json.is_not(None))
                        .limit(3)
                    )
                    .scalars()
                    .all()
                )
                for s in samples:
                    parsed = json.loads(s.top_predictions_json)
                    assert isinstance(parsed, list)
                    sample_verified.append(s.request_id)

        return {
            "source_count": len(rows),
            "inserted": inserted,
            "skipped_existing": skipped,
            "target_total_count": total_target,
            "verified_json_request_ids": sample_verified,
        }
    finally:
        target_db.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate SQLite prediction history to target database safely.")
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "backend" / "runtime" / "plantdiseaseai.db",
        help="Path to source SQLite file.",
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Target SQLAlchemy database URL (e.g. postgresql+psycopg://...).",
    )
    args = parser.parse_args()
    summary = migrate_sqlite_records(args.source, args.target)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
