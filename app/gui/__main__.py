"""Entry point for the desktop GUI: python -m app.gui

Loads the configuration, sets up logging and opens the main window.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from app.config_io import DEFAULT_CONFIG_PATH, load_config
from app.gui.main_window import MainWindow
from app.logging_setup import setup_logging

LOGGER = logging.getLogger("app.gui")


def main() -> int:
    """Start the Qt event loop with the main window. Returns the exit code."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    setup_logging(cfg.logs_dir)
    db_path = Path(cfg.data_dir) / "catalog.sqlite3"
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(
        db_path=db_path,
        data_dir=Path(cfg.data_dir),
        monitor=cfg.monitor,
        fps=cfg.fps,
        frame_format="jpg",
        region=cfg.region,
        validation_split=cfg.validation_split,
        test_split=cfg.test_split,
        seed=cfg.seed,
    )
    window.show()
    LOGGER.info("GUI started, catalog: %s", db_path)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
