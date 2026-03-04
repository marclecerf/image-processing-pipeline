"""MetadataDB — SQLite-backed metadata store for all acquired images.

Design choices
--------------
WAL mode
    Allows the Analysis API to read concurrently while writer threads are
    inserting.  Without WAL, any ongoing write transaction would block reads.

Per-thread connections
    SQLite connections are not safe to share across threads.  Each thread
    obtains its own connection via ``threading.local``.  All connections
    point at the same database file.

Write-once enforced by DB
    ``UNIQUE (job_id, iteration, label)`` raises ``IntegrityError`` if the same
    (job, iteration, label) is inserted twice, mirroring the filesystem
    write-once contract.

Logical storage paths
    ``storage_path`` stores the logical path (e.g. ``"job0/000050/absorption.npy"``)
    not the physical path.  If ``storage_root`` moves, only the backend
    configuration changes — not every DB row.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

_CREATE_SQL = """\
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS jobs (
    job_id        TEXT PRIMARY KEY,
    started_at    REAL,
    completed_at  REAL,
    yaml_source   TEXT
);

CREATE TABLE IF NOT EXISTS images (
    record_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id        TEXT    NOT NULL,
    camera_id     TEXT    NOT NULL,
    label         TEXT    NOT NULL,
    iteration     INTEGER NOT NULL,
    timestamp_ns  INTEGER NOT NULL,
    exposure_ms   REAL    NOT NULL,
    gain          REAL    NOT NULL DEFAULT 0.0,
    rate_fps      REAL    NOT NULL,
    roi           TEXT,
    pixel_format  TEXT    NOT NULL,
    width         INTEGER NOT NULL,
    height        INTEGER NOT NULL,
    storage_path  TEXT    NOT NULL,
    backend_name  TEXT    NOT NULL DEFAULT 'local',
    is_deleted    INTEGER NOT NULL DEFAULT 0,
    deleted_at    REAL,
    is_offloaded  INTEGER NOT NULL DEFAULT 0,
    offloaded_at  REAL,
    UNIQUE (job_id, iteration, label),
    FOREIGN KEY (job_id) REFERENCES jobs (job_id)
);

CREATE INDEX IF NOT EXISTS idx_images_job_id         ON images (job_id);
CREATE INDEX IF NOT EXISTS idx_images_job_iter_label ON images (job_id, iteration, label);
CREATE INDEX IF NOT EXISTS idx_images_timestamp      ON images (timestamp_ns);
"""


@dataclass
class ImageRecord:
    job_id: str
    camera_id: str
    label: str
    iteration: int
    timestamp_ns: int
    exposure_ms: float
    gain: float
    rate_fps: float
    pixel_format: str
    width: int
    height: int
    storage_path: str
    backend_name: str = "local"
    roi: Optional[list] = None
    is_deleted: bool = False
    deleted_at: Optional[float] = None
    is_offloaded: bool = False
    offloaded_at: Optional[float] = None
    record_id: Optional[int] = None


class MetadataDB:
    """Thread-safe SQLite metadata store."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._local = threading.local()
        # Create the schema using a dedicated setup connection
        conn = sqlite3.connect(self._db_path)
        try:
            conn.executescript(_CREATE_SQL)
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    @property
    def _conn(self) -> sqlite3.Connection:
        """Return (or create) the per-thread SQLite connection."""
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(self._db_path)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode = WAL")
            self._local.conn.execute("PRAGMA synchronous = NORMAL")
        return self._local.conn

    # ------------------------------------------------------------------
    # Job operations
    # ------------------------------------------------------------------

    def register_job(self, job_id: str, yaml_source: str = "") -> None:
        """Record that a job has started."""
        self._conn.execute(
            "INSERT OR IGNORE INTO jobs (job_id, started_at, yaml_source) VALUES (?, ?, ?)",
            (job_id, time.time(), yaml_source),
        )
        self._conn.commit()

    def complete_job(self, job_id: str) -> None:
        self._conn.execute(
            "UPDATE jobs SET completed_at = ? WHERE job_id = ?",
            (time.time(), job_id),
        )
        self._conn.commit()

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Image operations
    # ------------------------------------------------------------------

    def insert_image(self, rec: ImageRecord) -> None:
        """Insert a new image record (write-once: raises on duplicate)."""
        self._conn.execute(
            """
            INSERT INTO images
                (job_id, camera_id, label, iteration, timestamp_ns,
                 exposure_ms, gain, rate_fps, roi, pixel_format,
                 width, height, storage_path, backend_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.job_id,
                rec.camera_id,
                rec.label,
                rec.iteration,
                rec.timestamp_ns,
                rec.exposure_ms,
                rec.gain,
                rec.rate_fps,
                json.dumps(rec.roi) if rec.roi else None,
                rec.pixel_format,
                rec.width,
                rec.height,
                rec.storage_path,
                rec.backend_name,
            ),
        )
        self._conn.commit()

    def get_image(self, job_id: str, iteration: int, label: str) -> Optional[ImageRecord]:
        """Look up a specific image record."""
        row = self._conn.execute(
            """
            SELECT * FROM images
            WHERE job_id = ? AND iteration = ? AND label = ?
            """,
            (job_id, iteration, label),
        ).fetchone()
        return _row_to_record(row) if row else None

    def mark_deleted(self, job_id: str, iteration: int, label: str) -> None:
        self._conn.execute(
            """
            UPDATE images SET is_deleted = 1, deleted_at = ?
            WHERE job_id = ? AND iteration = ? AND label = ?
            """,
            (time.time(), job_id, iteration, label),
        )
        self._conn.commit()

    def mark_offloaded(self, job_id: str, iteration: int, label: str) -> None:
        self._conn.execute(
            """
            UPDATE images SET is_offloaded = 1, offloaded_at = ?
            WHERE job_id = ? AND iteration = ? AND label = ?
            """,
            (time.time(), job_id, iteration, label),
        )
        self._conn.commit()

    def update_backend(self, job_id: str, iteration: int, label: str, backend_name: str) -> None:
        """Update the backend_name for an image (used when offloading to cold storage)."""
        self._conn.execute(
            """
            UPDATE images SET backend_name = ?
            WHERE job_id = ? AND iteration = ? AND label = ?
            """,
            (backend_name, job_id, iteration, label),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Query / summary operations
    # ------------------------------------------------------------------

    def job_summary(self, job_id: str) -> dict[str, Any]:
        """Return summary statistics for a job."""
        job = self.get_job(job_id)
        if job is None:
            raise KeyError(f"Job {job_id!r} not found")

        row = self._conn.execute(
            """
            SELECT
                COUNT(DISTINCT iteration) AS iterations_completed,
                COUNT(*) AS total_images,
                MIN(timestamp_ns) AS first_ts_ns,
                MAX(timestamp_ns) AS last_ts_ns,
                GROUP_CONCAT(DISTINCT camera_id) AS cameras,
                GROUP_CONCAT(DISTINCT label) AS labels,
                SUM(CASE WHEN is_deleted = 1 THEN 1 ELSE 0 END) AS deleted_count
            FROM images
            WHERE job_id = ?
            """,
            (job_id,),
        ).fetchone()

        return {
            "job_id": job_id,
            "started_at": job["started_at"],
            "completed_at": job["completed_at"],
            "iterations_completed": row["iterations_completed"] or 0,
            "total_images": row["total_images"] or 0,
            "deleted_count": row["deleted_count"] or 0,
            "first_timestamp": row["first_ts_ns"] / 1e9 if row["first_ts_ns"] else None,
            "last_timestamp": row["last_ts_ns"] / 1e9 if row["last_ts_ns"] else None,
            "cameras": row["cameras"].split(",") if row["cameras"] else [],
            "labels": row["labels"].split(",") if row["labels"] else [],
        }

    def find_expired(self, older_than_seconds: float) -> list[ImageRecord]:
        """Return images eligible for lifecycle action: not deleted, not offloaded,
        and with a timestamp older than *older_than_seconds* ago."""
        cutoff_ns = int((time.time() - older_than_seconds) * 1e9)
        rows = self._conn.execute(
            """
            SELECT * FROM images
            WHERE is_deleted = 0 AND is_offloaded = 0 AND timestamp_ns < ?
            ORDER BY timestamp_ns ASC
            """,
            (cutoff_ns,),
        ).fetchall()
        return [_row_to_record(r) for r in rows]

    def list_iterations(self, job_id: str) -> list[int]:
        """Return sorted list of iteration indices that have at least one image."""
        rows = self._conn.execute(
            "SELECT DISTINCT iteration FROM images WHERE job_id = ? ORDER BY iteration",
            (job_id,),
        ).fetchall()
        return [r[0] for r in rows]

    def close(self) -> None:
        if hasattr(self._local, "conn"):
            self._local.conn.close()
            del self._local.conn


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _row_to_record(row: sqlite3.Row) -> ImageRecord:
    roi_raw = row["roi"]
    return ImageRecord(
        record_id=row["record_id"],
        job_id=row["job_id"],
        camera_id=row["camera_id"],
        label=row["label"],
        iteration=row["iteration"],
        timestamp_ns=row["timestamp_ns"],
        exposure_ms=row["exposure_ms"],
        gain=row["gain"],
        rate_fps=row["rate_fps"],
        roi=json.loads(roi_raw) if roi_raw else None,
        pixel_format=row["pixel_format"],
        width=row["width"],
        height=row["height"],
        storage_path=row["storage_path"],
        backend_name=row["backend_name"],
        is_deleted=bool(row["is_deleted"]),
        deleted_at=row["deleted_at"],
        is_offloaded=bool(row["is_offloaded"]),
        offloaded_at=row["offloaded_at"],
    )
