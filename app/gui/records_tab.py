"""Records tab: list demonstrations of the selected project and start recording.

Recording runs in a QThread (RecordThread) so the window stays responsive.
Hotkeys F9/F10/F8 are handled by the recording session, not by this tab.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.database import Database

COLS = ("Название", "Длительность, с", "Кадры", "События", "FPS", "Разрешение", "Создана")


class RecordThread(QThread):
    """Runs one interactive recording session off the GUI thread."""

    finished_ok = Signal(object)  # RecordingResult, or None if discarded
    failed = Signal(str)

    def __init__(self, demo_root: Path, monitor: object, fps: int,
                 frame_format: str, region: dict | None) -> None:
        """Store parameters; the session starts when the thread runs."""
        super().__init__()
        self._demo_root = demo_root
        self._monitor = monitor
        self._fps = fps
        self._frame_format = frame_format
        self._region = region

    def run(self) -> None:
        """Run the recording session and report the result via signals."""
        from app.capture.session import run_record_session


class RecordsTab(QWidget):
    """Shows demonstrations of the active project and starts new recordings."""

    def __init__(self, db_path: Path, data_dir: Path, monitor: object,
                 fps: int, frame_format: str, region: dict | None) -> None:
        """Create the tab. Arguments come from the config (see main_window)."""
        super().__init__()
        self._db_path = Path(db_path)
        self._data_dir = Path(data_dir)
        self._monitor = monitor
        self._fps = fps
        self._frame_format = frame_format
        self._region = region
        self._project_id: str | None = None
        self._thread: RecordThread | None = None

        self._title = QLabel("Выберите проект на вкладке «Проекты».")
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        self._btn_record = QPushButton("Записать (F9 старт, F10 или F8 — сохранить)")
        self._btn_delete = QPushButton("Удалить выбранную запись")
        self._btn_refresh = QPushButton("Обновить")
        self._btn_record.clicked.connect(self._start_recording)
        self._btn_delete.clicked.connect(self._delete_selected)
        self._btn_refresh.clicked.connect(self.refresh)

        self._status = QLabel("")
        buttons = QHBoxLayout()
        buttons.addWidget(self._btn_record)
        buttons.addWidget(self._btn_delete)
        buttons.addStretch(1)
        buttons.addWidget(self._btn_refresh)

        root = QVBoxLayout(self)
        root.addWidget(self._title)
        root.addWidget(self.table, 1)
        root.addLayout(buttons)
        root.addWidget(self._status)

    def set_project(self, project_id: str, project_name: str) -> None:
        """Switch the tab to another project and reload its records."""
        self._project_id = project_id
        self._title.setText(f"Проект: {project_name}")
        self.refresh()

    def refresh(self) -> None:
        """Reload the demonstration list of the current project."""
        self.table.setRowCount(0)
        if not self._project_id:
            return
        with Database(self._db_path) as db:
            demos = db.list_demonstrations(self._project_id)
        self.table.setRowCount(len(demos))
        for i, d in enumerate(demos):
            duration = f"{d['duration']:.1f}" if d["duration"] is not None else ""
            values = (
                d["name"],
                duration,
                "" if d["frame_count"] is None else str(d["frame_count"]),
                "" if d["event_count"] is None else str(d["event_count"]),
                "" if d["fps"] is None else str(d["fps"]),
                d["resolution"] or "",
                str(d["created_at"]),
            )
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, d["id"])
                self.table.setItem(i, col, item)

    def _start_recording(self) -> None:
        """Run a recording session in the GUI thread.

        The session owns its own Qt event loop and hotkeys (F9/F10/F8), so it
        must run on the main thread. It blocks until the recording is stopped.
        """
        if not self._project_id:
            QMessageBox.warning(self, "Запись", "Сначала выберите проект.")
            return
        from app.capture.session import run_record_session

        demo_root = self._data_dir / "demonstrations" / self._project_id
        self._btn_record.setEnabled(False)
        self._status.setText("Запись: нажмите F9 в игре, F10 или F8 — сохранить.")
        try:
            result = run_record_session(
                demo_root=demo_root,
                monitor=self._monitor,
                fps=self._fps,
                frame_format=self._frame_format,
                region=self._region,
            )
        except Exception as exc:  # shown to the user, not swallowed
            self._on_record_failed(f"{type(exc).__name__}: {exc}")
            return
        self._on_record_done(result)

    def _on_record_done(self, result: object) -> None:
        """Register the recording in the catalog and refresh the list."""
        self._btn_record.setEnabled(True)
        if result is None:
            self._status.setText("Запись отменена, демонстрация не сохранена.")
            return
        with Database(self._db_path) as db:
            db.add_demonstration(
                self._project_id, result.demo_dir.name, result.demo_dir,
                fps=self._fps, resolution=self._read_resolution(result.demo_dir),
                duration=result.duration, frame_count=result.frame_count,
                event_count=result.event_count,
            )
        problems = len(result.integrity_problems)
        self._status.setText(
            f"Сохранено: {result.frame_count} кадров, {result.event_count} событий, "
            f"{result.duration:.1f} с" + (f", проблем целостности: {problems}" if problems else "")
        )
        self.refresh()

    def _read_resolution(self, demo_dir: Path) -> str:
        """Return 'WIDTHxHEIGHT' from the demonstration's metadata.json, or ''."""
        import json

        try:
            meta = json.loads((demo_dir / "metadata.json").read_text(encoding="utf-8"))
            width, height = meta["resolution"]
            return f"{width}x{height}"
        except (OSError, ValueError, KeyError, TypeError):
            return ""

    def _on_record_failed(self, message: str) -> None:
        """Show a recording error to the user."""
        self._btn_record.setEnabled(True)
        self._status.setText(f"Ошибка записи: {message}")
        QMessageBox.critical(self, "Запись", f"Ошибка записи:\n{message}")

    def _delete_selected(self) -> None:
        """Delete the selected recording from the catalog and from disk."""
        row = self.table.currentRow()
        if row < 0 and self.table.selectedItems():
            row = self.table.selectedItems()[0].row()
        if row < 0:
            self._status.setText("Сначала кликните по записи в таблице, затем «Удалить».")
            return
        item = self.table.item(row, 0)
        demo_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        name = item.text() if item else ""
        if not demo_id:
            self._status.setText("Не удалось определить запись. Нажмите «Обновить» и повторите.")
            return
        answer = QMessageBox.question(
            self, "Удалить запись",
            f"Удалить запись «{name}» и её файлы (кадры и события)?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        with Database(self._db_path) as db:
            demo = db.get_demonstration(demo_id)
            db.delete_demonstration(demo_id)
        if demo is not None:
            shutil.rmtree(demo["path"], ignore_errors=True)
        self._status.setText(f"Удалено: {name}")
        self.refresh()
