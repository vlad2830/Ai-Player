"""Shared pytest fixtures: temporary config and catalog database."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import AppConfig
from app.database import Database


@pytest.fixture
def tmp_config(tmp_path: Path) -> AppConfig:
    """Return a valid AppConfig whose directories live in tmp_path."""
    cfg = AppConfig(
        data_dir=str(tmp_path / "data"),
        checkpoints_dir=str(tmp_path / "checkpoints"),
        logs_dir=str(tmp_path / "logs"),
    )
    return cfg


@pytest.fixture
def db(tmp_path: Path) -> Database:
    """Return a Database backed by a temporary SQLite file."""
    database = Database(tmp_path / "catalog.sqlite3")
    yield database
    database.close()
