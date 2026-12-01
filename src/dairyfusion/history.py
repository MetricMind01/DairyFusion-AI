from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .config import ARTIFACTS_DIR


DEFAULT_HISTORY_DB = ARTIFACTS_DIR / "inspection_history.sqlite3"


def _open_database(db_path: str | Path = DEFAULT_HISTORY_DB) -> sqlite3.Connection:
    """Open the local history database and create its table when needed."""
    database_path = Path(db_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(str(database_path))
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_key TEXT UNIQUE,
            inspection_timestamp_utc TEXT NOT NULL,
            image_filename TEXT NOT NULL,
            confidence_threshold REAL NOT NULL,
            prediction_count INTEGER NOT NULL,
            target_detection_count INTEGER NOT NULL,
            decision_status TEXT NOT NULL,
            decision_label TEXT NOT NULL,
            summary TEXT NOT NULL,
            summary_source TEXT NOT NULL,
            report_json TEXT NOT NULL
        )
        """
    )
    connection.commit()
    return connection


def save_inspection(
    report: dict[str, Any],
    inspection_key: str | None = None,
    db_path: str | Path = DEFAULT_HISTORY_DB,
) -> int:
    """Save an inspection report and return its database ID.

    When an inspection key is supplied, repeated Streamlit reruns do not
    create duplicate rows for the same image, model and settings.
    """
    quality_control = report.get("quality_control", {})
    if not isinstance(quality_control, dict):
        quality_control = {}

    values = (
        inspection_key,
        str(report.get("inspection_timestamp_utc", "")),
        str(report.get("image_filename", "unknown")),
        float(report.get("confidence_threshold", 0.25)),
        int(report.get("prediction_count", 0)),
        int(quality_control.get("target_detection_count", 0)),
        str(quality_control.get("status", "NOT_ASSESSED")),
        str(quality_control.get("label", "Not assessed")),
        str(report.get("summary", "")),
        str(report.get("summary_source", "")),
        json.dumps(report, ensure_ascii=False),
    )

    connection = _open_database(db_path)
    try:
        if inspection_key:
            connection.execute(
                """
                INSERT OR IGNORE INTO inspections (
                    inspection_key, inspection_timestamp_utc, image_filename,
                    confidence_threshold, prediction_count, target_detection_count,
                    decision_status, decision_label, summary, summary_source, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )
            row = connection.execute(
                "SELECT id FROM inspections WHERE inspection_key = ?",
                (inspection_key,),
            ).fetchone()
            connection.commit()
            if row is None:
                raise RuntimeError("The inspection could not be saved to history.")
            return int(row["id"])

        cursor = connection.execute(
            """
            INSERT INTO inspections (
                inspection_key, inspection_timestamp_utc, image_filename,
                confidence_threshold, prediction_count, target_detection_count,
                decision_status, decision_label, summary, summary_source, report_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )
        connection.commit()
        return int(cursor.lastrowid)
    finally:
        connection.close()


def get_recent_inspections(
    limit: int = 50,
    db_path: str | Path = DEFAULT_HISTORY_DB,
) -> list[dict[str, Any]]:
    """Return recent inspection records, newest first."""
    safe_limit = max(1, min(int(limit), 500))
    connection = _open_database(db_path)
    try:
        rows = connection.execute(
            """
            SELECT id, inspection_timestamp_utc, image_filename,
                   confidence_threshold, prediction_count, target_detection_count,
                   decision_status, decision_label, summary_source
            FROM inspections
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def get_inspection_report(
    inspection_id: int,
    db_path: str | Path = DEFAULT_HISTORY_DB,
) -> dict[str, Any] | None:
    """Load the complete JSON report for one history record."""
    connection = _open_database(db_path)
    try:
        row = connection.execute(
            "SELECT report_json FROM inspections WHERE id = ?",
            (int(inspection_id),),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row["report_json"])
    finally:
        connection.close()
