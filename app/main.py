"""Command-line entry point.

Usage:
    python -m app.main --help
    python -m app.main system-check
    python -m app.main record --project NAME
    python -m app.main prepare --project NAME
    python -m app.main train --project NAME --config configs/default.yaml
    python -m app.main evaluate --checkpoint checkpoints/model.pt
    python -m app.main run --checkpoint checkpoints/model.pt --dry-run

Commands for later phases are registered here but report that they are not
implemented yet, so the CLI surface is stable from the start.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from app.config import AppConfig
from app.config_io import DEFAULT_CONFIG_PATH, load_config
from app.database import Database
from app.logging_setup import setup_logging
from app.utils import system_check

LOGGER = logging.getLogger("app.main")
PHASE_NOT_READY = 2  # exit code for commands belonging to a later phase


def _build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="python -m app.main",
        description="Local imitation learning platform (demonstrations -> model -> dry-run replay).",
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH,
        help="Path to YAML config (default: configs/default.yaml).",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sub.add_parser("system-check", help="Show Python/CUDA/capture/input diagnostics.")

    p_record = sub.add_parser("record", help="Record a demonstration (F9 start, F10 stop, F8 discard).")
    p_record.add_argument("--project", required=True, help="Project name.")
    p_record.add_argument("--fps", type=int, choices=(10, 15, 20, 30), default=None,
                          help="Capture FPS (default: capture.fps from config).")
    p_record.add_argument("--format", dest="frame_format", choices=("jpg", "png"), default="jpg",
                          help="Frame image format (default: jpg).")

    p_prepare = sub.add_parser("prepare", help="Build dataset from demonstrations (phase 3).")
    p_prepare.add_argument("--project", required=True, help="Project name.")

    p_train = sub.add_parser("train", help="Train a model (phase 4).")
    p_train.add_argument("--project", required=True, help="Project name.")
    p_train.add_argument("--config", type=Path, dest="train_config",
                         help="Training YAML config (overrides global --config).")

    p_eval = sub.add_parser("evaluate", help="Offline evaluation of a checkpoint (phase 5).")
    p_eval.add_argument("--checkpoint", required=True, type=Path, help="Path to .pt checkpoint.")

    p_run = sub.add_parser("run", help="Run a model (phase 5-6). Dry-run by default.")
    p_run.add_argument("--checkpoint", required=True, type=Path, help="Path to .pt checkpoint.")
    group = p_run.add_mutually_exclusive_group()
    group.add_argument("--dry-run", dest="dry_run", action="store_true", default=True,
                       help="Only log actions, do not send input (default).")
    group.add_argument("--live", dest="dry_run", action="store_false",
                       help="Send real input events (phase 6, requires confirmation).")

    sub.add_parser("list-projects", help="List projects in the catalog.")
    return parser


def _not_ready(command: str) -> int:
    """Report that a command belongs to a later development phase."""
    print(f"Команда '{command}' будет реализована в следующей фазе. Пока доступны: "
          "system-check, list-projects.")
    return PHASE_NOT_READY


def _record(cfg: AppConfig, project: str, fps: int | None, frame_format: str) -> int:
    """Record one demonstration for the given project (requires the project to exist)."""
    from app.capture.session import run_record_session

    db_path = Path(cfg.data_dir) / "catalog.sqlite3"
    with Database(db_path) as db:
        proj = db.get_project_by_name(project)
        if proj is None:
            print(f"Проект '{project}' не найден. Создайте его: list-projects покажет существующие.")
            return 1
        demo_root = Path(cfg.data_dir) / "demonstrations" / proj["id"]
        result = run_record_session(
            demo_root=demo_root,
            monitor="primary" if cfg.monitor in ("primary", None) else cfg.monitor,
            fps=fps or cfg.fps,
            frame_format=frame_format,
            region=cfg.region,
        )
        if result is None:
            print("Запись отменена, демонстрация удалена.")
            return 0
        db.add_demonstration(
            proj["id"], result.demo_dir.name, result.demo_dir,
            fps=fps or cfg.fps, resolution=None, duration=result.duration,
            frame_count=result.frame_count, event_count=result.event_count,
        )
    print(f"Сохранено: {result.demo_dir}")
    print(f"Кадры: {result.frame_count}, события: {result.event_count}, "
          f"длительность: {result.duration:.1f} с")
    if result.integrity_problems:
        print("Проблемы целостности:")
        for problem in result.integrity_problems:
            print(f"  - {problem}")
        return 1
    return 0


def _list_projects(cfg: AppConfig) -> int:
    """Print all projects stored in the catalog."""
    db_path = Path(cfg.data_dir) / "catalog.sqlite3"
    with Database(db_path) as db:
        projects = db.list_projects()
    if not projects:
        print("Проектов пока нет.")
    for p in projects:
        print(f"{p['name']}\t{p['id']}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "system-check":
        return system_check.main()

    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        return 1

    setup_logging(cfg.logs_dir)
    LOGGER.info("Command: %s", args.command)

    try:
        if args.command == "list-projects":
            return _list_projects(cfg)
        if args.command == "record":
            return _record(cfg, args.project, args.fps, args.frame_format)
        return _not_ready(args.command)
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted by user (Ctrl+C)")
        return 130
    except Exception:
        LOGGER.exception("Unhandled error in command '%s'", args.command)
        return 1


if __name__ == "__main__":
    sys.exit(main())
