"""Phase 1 tests: configuration, database, CLI and system check."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.config import AppConfig
from app.config_io import config_from_dict, load_config, save_config, DEFAULT_CONFIG_PATH
from app.database import Database
from app.main import main as cli_main
from app.utils import system_check


def test_default_config_loads_and_is_valid() -> None:
    """configs/default.yaml must load into a valid AppConfig."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert cfg.fps == 15
    assert cfg.sequence_length == 8
    assert cfg.dry_run is True
    assert cfg.emergency_stop_key == "F8"


def test_config_roundtrip(tmp_path: Path) -> None:
    """Saving and reloading a config keeps every value."""
    original = AppConfig(fps=30, dropout=0.2, allowed_keys=["w", "a"])
    path = tmp_path / "cfg.yaml"
    save_config(original, path)
    loaded = load_config(path)
    assert loaded.fps == 30
    assert loaded.dropout == pytest.approx(0.2)
    assert loaded.allowed_keys == ["w", "a"]


def test_invalid_values_are_rejected() -> None:
    """Out-of-range values raise ValueError naming the problem."""
    with pytest.raises(ValueError, match="capture.fps"):
        config_from_dict({"capture": {"fps": 0}})
    with pytest.raises(ValueError, match="validation_split"):
        config_from_dict({"dataset": {"validation_split": 0.6, "test_split": 0.5}})


def test_unknown_color_mode_rejected() -> None:
    """Only rgb/grayscale are accepted for capture.color_mode."""
    with pytest.raises(ValueError, match="color_mode"):
        config_from_dict({"capture": {"color_mode": "bgr"}})


def test_database_project_crud(db: Database) -> None:
    """Projects can be created, found, renamed and deleted."""
    pid = db.create_project("alpha", "first")
    assert db.get_project(pid)["name"] == "alpha"
    assert db.get_project_by_name("alpha")["id"] == pid
    db.rename_project(pid, "beta")
    assert db.get_project(pid)["name"] == "beta"
    db.delete_project(pid)
    assert db.get_project(pid) is None


def test_project_names_are_unique(db: Database) -> None:
    """Duplicate project names violate the UNIQUE constraint."""
    db.create_project("dup")
    with pytest.raises(sqlite3.IntegrityError):
        db.create_project("dup")


def test_demonstrations_and_checkpoints(db: Database, tmp_path: Path) -> None:
    """Demonstrations cascade-delete with their project; checkpoint metrics round-trip."""
    pid = db.create_project("proj")
    demo_id = db.add_demonstration(pid, "demo1", tmp_path / "demo1", fps=15, resolution="1920x1080")
    assert db.list_demonstrations(pid)[0]["id"] == demo_id
    db.add_checkpoint("m1", tmp_path / "m1.pt", project_id=pid, metrics={"val_loss": 0.5}, epoch=3)
    ckpts = db.list_checkpoints(pid)
    assert ckpts[0]["metrics"] == {"val_loss": 0.5}
    db.delete_project(pid)
    assert db.list_demonstrations(pid) == []


def test_system_check_never_raises() -> None:
    """Every check returns a CheckResult even when optional packages are absent."""
    results = system_check.run_all_checks()
    assert len(results) == len(system_check.CHECKS)
    assert all(isinstance(r, system_check.CheckResult) for r in results)


def test_cli_help_lists_all_commands(capsys: pytest.CaptureFixture[str]) -> None:
    """--help must mention every planned subcommand."""
    with pytest.raises(SystemExit) as exc:
        cli_main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for command in ("system-check", "record", "prepare", "train", "evaluate", "run"):
        assert command in out


def test_cli_later_phase_command_is_not_silently_ok(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Commands from later phases return a non-zero code instead of pretending to work."""
    cfg_path = tmp_path / "cfg.yaml"
    save_config(AppConfig(data_dir=str(tmp_path / "d"), logs_dir=str(tmp_path / "l"),
                          checkpoints_dir=str(tmp_path / "c")), cfg_path)
    code = cli_main(["--config", str(cfg_path), "train", "--project", "p"])
    assert code != 0
    assert "следующей фазе" in capsys.readouterr().out
