"""Projects tab: create, rename, delete and select projects.

Backed by the SQLite catalog (app.database.Database). Emits project_selected
so the Records tab can refresh its demonstration list.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.database import Database

COLS = ("Название", "Создан", "Изменён", "Описание")


class ProjectsTab(QWidget):
    """Table of projects with create/rename/delete controls."""

    project_selected = Signal(str)  # project id

    def __init__(self, db_path: Path) -> None:
        """Create the tab. db_path is the SQLite catalog file."""
        super().__init__()
        self._db_path = Path(db_path)

        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._on_selection)

        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("Название проекта")
        self._desc_edit = QLineEdit()
        self._desc_edit.setPlaceholderText("Описание (необязательно)")
        self._btn_create = QPushButton("Создать")
        self._btn_rename = QPushButton("Переименовать выбранный")
        self._btn_delete = QPushButton("Удалить выбранный")
        self._btn_refresh = QPushButton("Обновить")
        self._btn_create.clicked.connect(self._create_project)
        self._btn_rename.clicked.connect(self._rename_project)
        self._btn_delete.clicked.connect(self._delete_project)
        self._btn_refresh.clicked.connect(self.refresh)

        top = QHBoxLayout()
        top.addWidget(QLabel("Название:"))
        top.addWidget(self._name_edit, 1)
        top.addWidget(QLabel("Описание:"))
        top.addWidget(self._desc_edit, 2)
        top.addWidget(self._btn_create)

        bottom = QHBoxLayout()
        bottom.addWidget(self._btn_rename)
        bottom.addWidget(self._btn_delete)
        bottom.addStretch(1)
        bottom.addWidget(self._btn_refresh)

        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addWidget(self.table, 1)
        root.addLayout(bottom)
        self.refresh()

    def selected_project_id(self) -> str | None:
        """Return the id of the selected project, or None."""
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        return item.data(1) if item else None

    def selected_project_name(self) -> str | None:
        """Return the name of the selected project, or None."""
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        return item.text() if item else None

    def refresh(self) -> None:
        """Reload the project list from the database."""
        with Database(self._db_path) as db:
            projects = db.list_projects()
        self.table.setRowCount(len(projects))
        for i, p in enumerate(projects):
            name_item = QTableWidgetItem(p["name"])
            name_item.setData(1, p["id"])
            self.table.setItem(i, 0, name_item)
            self.table.setItem(i, 1, QTableWidgetItem(str(p["created_at"])))
            self.table.setItem(i, 2, QTableWidgetItem(str(p["updated_at"])))
            self.table.setItem(i, 3, QTableWidgetItem(p.get("description") or ""))

    def _create_project(self) -> None:
        name = self._name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "Новый проект", "Введите название проекта.")
            return
        try:
            with Database(self._db_path) as db:
                db.create_project(name, self._desc_edit.text().strip())
        except sqlite3.IntegrityError:
            QMessageBox.warning(self, "Новый проект", f"Проект «{name}» уже существует.")
            return
        self._name_edit.clear()
        self._desc_edit.clear()
        self.refresh()

    def _rename_project(self) -> None:
        pid = self.selected_project_id()
        new_name = self._name_edit.text().strip()
        if not pid or not new_name:
            QMessageBox.warning(self, "Переименовать", "Выберите проект и введите новое название в поле «Название».")
            return
        try:
            with Database(self._db_path) as db:
                db.rename_project(pid, new_name)
        except sqlite3.IntegrityError:
            QMessageBox.warning(self, "Переименовать", f"Проект «{new_name}» уже существует.")
            return
        self._name_edit.clear()
        self.refresh()

    def _delete_project(self) -> None:
        pid = self.selected_project_id()
        if not pid:
            return
        answer = QMessageBox.question(
            self, "Удалить проект",
            f"Удалить проект «{self.selected_project_name()}» из каталога?\n"
            "Файлы записей на диске не удаляются.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        with Database(self._db_path) as db:
            db.delete_project(pid)
        self.refresh()

    def _on_selection(self) -> None:
        pid = self.selected_project_id()
        if pid:
            self.project_selected.emit(pid)
