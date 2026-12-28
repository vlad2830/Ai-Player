"""SQLite catalog for projects, demonstrations, checkpoints and dataset entries.

Uses only the standard library (sqlite3).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    description TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS demonstrations (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT,
    path TEXT NOT NULL,
    fps INTEGER,
    resolution TEXT,
    duration REAL,
    frame_count INTEGER,
    event_count INTEGER,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
    name TEXT,
    path TEXT NOT NULL,
    metrics TEXT,
    epoch INTEGER,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    demonstration_id TEXT NOT NULL REFERENCES demonstrations(id) ON DELETE CASCADE,
    split TEXT NOT NULL,
    processed_path TEXT,
    created_at REAL NOT NULL
);
"""


class Database:
    """SQLite-backed catalog. Use as a context manager or call close()."""

    def __init__(self, db_path: str | Path) -> None:
        """Open (and create if needed) the SQLite database at db_path."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        LOGGER.info("Database ready: %s", self.db_path)

    # Projects -----------------------------------------------------------

    def create_project(self, name: str, description: str = "") -> str:
        """Create a project with a unique name and return its ID."""
        project_id = str(uuid.uuid4())
        now = time.time()
        self._conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (project_id, name, description, now, now),
        )
        self._conn.commit()
        LOGGER.info("Created project '%s' (%s)", name, project_id)
        return project_id

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        """Return a project by ID, or None."""
        row = self._conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return dict(row) if row else None

    def get_project_by_name(self, name: str) -> dict[str, Any] | None:
        """Return a project by name, or None."""
        row = self._conn.execute("SELECT * FROM projects WHERE name = ?", (name,)).fetchone()
        return dict(row) if row else None

    def list_projects(self) -> list[dict[str, Any]]:
        """Return all projects, newest first."""
        rows = self._conn.execute("SELECT * FROM projects ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def rename_project(self, project_id: str, new_name: str) -> None:
        """Rename a project. Raises sqlite3.IntegrityError if the name is taken."""
        self._conn.execute(
            "UPDATE projects SET name = ?, updated_at = ? WHERE id = ?",
            (new_name, time.time(), project_id),
        )
        self._conn.commit()

    def delete_project(self, project_id: str) -> None:
        """Delete a project; demonstrations and dataset entries cascade."""
        self._conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        self._conn.commit()
        LOGGER.info("Deleted project %s", project_id)

    def close(self) -> None:
        """Close the connection."""
        self._conn.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


    # Demonstrations -----------------------------------------------------

    def add_demonstration(
        self,
        project_id: str,
        name: str,
        path: str | Path,
        fps: int | None = None,
        resolution: str | None = None,
        duration: float | None = None,
        frame_count: int | None = None,
        event_count: int | None = None,
    ) -> str:
        """Register a recorded demonstration and return its ID."""
        demo_id = str(uuid.uuid4())
        self._conn.execute(
            "INSERT INTO demonstrations (id, project_id, name, path, fps, resolution, "
            "duration, frame_count, event_count, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (demo_id, project_id, name, str(path), fps, resolution,
             duration, frame_count, event_count, time.time()),
        )
        self._conn.commit()
        return demo_id

    def get_demonstration(self, demo_id: str) -> dict[str, Any] | None:
        """Return one demonstration by id, or None."""
        row = self._conn.execute(
            "SELECT * FROM demonstrations WHERE id = ?", (demo_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_demonstrations(self, project_id: str) -> list[dict[str, Any]]:
        """Return demonstrations of a project, newest first."""
        rows = self._conn.execute(
            "SELECT * FROM demonstrations WHERE project_id = ? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_demonstration(self, demo_id: str) -> None:
        """Delete a demonstration record (files are not touched)."""
        self._conn.execute("DELETE FROM demonstrations WHERE id = ?", (demo_id,))
        self._conn.commit()

    # Checkpoints --------------------------------------------------------

    def add_checkpoint(
        self,
        name: str,
        path: str | Path,
        project_id: str | None = None,
        metrics: dict[str, Any] | None = None,
        epoch: int | None = None,
    ) -> str:
        """Register a checkpoint file and return its ID."""
        ckpt_id = str(uuid.uuid4())
        self._conn.execute(
            "INSERT INTO checkpoints (id, project_id, name, path, metrics, epoch, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (ckpt_id, project_id, name, str(path),
             json.dumps(metrics) if metrics else None, epoch, time.time()),
        )
        self._conn.commit()
        return ckpt_id

    def list_checkpoints(self, project_id: str | None = None) -> list[dict[str, Any]]:
        """Return checkpoints (optionally of one project), newest first; metrics decoded."""
        if project_id is None:
            rows = self._conn.execute("SELECT * FROM checkpoints ORDER BY created_at DESC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM checkpoints WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            if d.get("metrics"):
                d["metrics"] = json.loads(d["metrics"])
            result.append(d)
        return result
