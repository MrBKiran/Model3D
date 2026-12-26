"""SQLite job store shared by the web server and the worker process."""

from __future__ import annotations

import json
import secrets
import shutil
import sqlite3
import time
from contextlib import contextmanager
from typing import Any, Iterator

from .config import Settings

LOCAL_OWNER = "local"
MAX_ATTEMPTS = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    request_key TEXT NOT NULL,
    name TEXT NOT NULL,
    preset TEXT NOT NULL,
    preset_used TEXT,
    remove_background INTEGER NOT NULL,
    state TEXT NOT NULL,
    stage TEXT NOT NULL,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    delete_requested INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    finished_at REAL,
    vertices INTEGER,
    triangles INTEGER,
    stats TEXT,
    UNIQUE (owner, request_key)
);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs (state, created_at);
CREATE TABLE IF NOT EXISTS worker_status (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    payload TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""


class Store:
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.settings.db_path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def new_id() -> str:
        return secrets.token_hex(16)

    def create(
        self,
        job_id: str,
        owner: str,
        request_key: str,
        name: str,
        preset: str,
        remove_background: bool,
    ) -> tuple[str, bool]:
        """Insert a queued job. Returns (job id, created). A repeated key returns the first job."""
        try:
            with self._connect() as db:
                db.execute(
                    "INSERT INTO jobs (id, owner, request_key, name, preset, remove_background,"
                    " state, stage, created_at) VALUES (?, ?, ?, ?, ?, ?, 'queued', 'queued', ?)",
                    (job_id, owner, request_key, name, preset, int(remove_background), time.time()),
                )
            return job_id, True
        except sqlite3.IntegrityError:
            existing = self.find_by_key(owner, request_key)
            if existing is None:
                raise
            return existing["id"], False

    def find_by_key(self, owner: str, request_key: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM jobs WHERE owner = ? AND request_key = ?", (owner, request_key)
            ).fetchone()
        return dict(row) if row else None

    def get(self, job_id: str, owner: str | None = None) -> dict[str, Any] | None:
        query, args = "SELECT * FROM jobs WHERE id = ?", [job_id]
        if owner is not None:
            query += " AND owner = ?"
            args.append(owner)
        with self._connect() as db:
            row = db.execute(query, args).fetchone()
        return dict(row) if row else None

    def list(self, owner: str, search: str = "", limit: int = 50, offset: int = 0) -> tuple[list[dict], int]:
        where, args = "owner = ? AND delete_requested = 0", [owner]
        if search:
            escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            where += " AND name LIKE ? ESCAPE '\\'"
            args.append(f"%{escaped}%")
        with self._connect() as db:
            total = db.execute(f"SELECT COUNT(*) FROM jobs WHERE {where}", args).fetchone()[0]
            rows = db.execute(
                f"SELECT * FROM jobs WHERE {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                [*args, limit, offset],
            ).fetchall()
        return [dict(r) for r in rows], total

    def pending_count(self) -> int:
        with self._connect() as db:
            return db.execute("SELECT COUNT(*) FROM jobs WHERE state IN ('queued', 'running')").fetchone()[0]

    def queue_position(self, job: dict[str, Any]) -> int | None:
        """1 means next in line."""
        if job["state"] != "queued":
            return None
        with self._connect() as db:
            ahead = db.execute(
                "SELECT COUNT(*) FROM jobs WHERE state = 'queued' AND created_at < ?",
                (job["created_at"],),
            ).fetchone()[0]
        return ahead + 1

    def rename(self, job_id: str, owner: str, name: str) -> bool:
        with self._connect() as db:
            cur = db.execute("UPDATE jobs SET name = ? WHERE id = ? AND owner = ?", (name, job_id, owner))
        return cur.rowcount == 1

    def delete(self, job_id: str, owner: str) -> str | None:
        """Remove a job now, or flag a running one for the worker. Returns 'deleted' or 'deferred'."""
        with self._connect() as db:
            cur = db.execute(
                "DELETE FROM jobs WHERE id = ? AND owner = ? AND state != 'running'", (job_id, owner)
            )
            if cur.rowcount == 0:
                cur = db.execute(
                    "UPDATE jobs SET delete_requested = 1 WHERE id = ? AND owner = ?", (job_id, owner)
                )
                return "deferred" if cur.rowcount else None
        self.remove_files(job_id)
        return "deleted"

    def remove_files(self, job_id: str) -> None:
        shutil.rmtree(self.settings.job_dir(job_id), ignore_errors=True)

    # --- worker side -----------------------------------------------------

    def claim_next(self) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                "UPDATE jobs SET state = 'running', attempts = attempts + 1 WHERE id ="
                " (SELECT id FROM jobs WHERE state = 'queued' ORDER BY created_at LIMIT 1)"
                " RETURNING *"
            ).fetchone()
        return dict(row) if row else None

    def update(self, job_id: str, **fields: Any) -> None:
        if "stats" in fields:
            fields["stats"] = json.dumps(fields["stats"])
        columns = ", ".join(f"{k} = ?" for k in fields)
        with self._connect() as db:
            db.execute(f"UPDATE jobs SET {columns} WHERE id = ?", [*fields.values(), job_id])

    def finish(self, job_id: str) -> None:
        """Honour a delete that arrived while the job was running."""
        job = self.get(job_id)
        if job and job["delete_requested"]:
            with self._connect() as db:
                db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            self.remove_files(job_id)

    def recover_interrupted(self) -> None:
        """Called once when the worker starts: jobs left 'running' belong to a dead worker."""
        with self._connect() as db:
            interrupted = [r["id"] for r in db.execute("SELECT id FROM jobs WHERE state = 'running'")]
            db.execute(
                "UPDATE jobs SET state = 'queued', stage = 'queued' WHERE state = 'running' AND attempts < ?",
                (MAX_ATTEMPTS,),
            )
            db.execute(
                "UPDATE jobs SET state = 'failed', stage = 'failed', finished_at = ?,"
                " error = 'The worker stopped while generating this model. Please try again.'"
                " WHERE state = 'running'",
                (time.time(),),
            )
        for job_id in interrupted:
            self.finish(job_id)

    def set_worker_status(self, payload: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO worker_status (id, payload, updated_at) VALUES (1, ?, ?)"
                " ON CONFLICT (id) DO UPDATE SET payload = excluded.payload, updated_at = excluded.updated_at",
                (json.dumps(payload), time.time()),
            )

    def worker_status(self, stale_after: float = 10.0) -> dict[str, Any]:
        with self._connect() as db:
            row = db.execute("SELECT payload, updated_at FROM worker_status WHERE id = 1").fetchone()
        if not row or time.time() - row["updated_at"] > stale_after:
            return {"state": "offline", "detail": "The GPU worker is not running."}
        return json.loads(row["payload"])
