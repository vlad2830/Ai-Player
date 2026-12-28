"""Main window: tabs for Projects, Records and Training.

Projects, Records and Training (dataset preparation) are functional.
Model training itself is Phase 4.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QMainWindow, QTabWidget

from app.gui.projects_tab import ProjectsTab
from app.gui.records_tab import RecordsTab
from app.gui.training_tab import TrainingTab


class MainWindow(QMainWindow):
    """Top-level window with the three tabs of the platform."""

    def __init__(self, db_path: Path, data_dir: Path, monitor: object,
                 fps: int, frame_format: str, region: dict | None,
                 validation_split: float = 0.15, test_split: float = 0.15,
                 seed: int = 42) -> None:
        """Create the window. Arguments come from the config (see app.gui.__main__)."""
        super().__init__()
        self.setWindowTitle("Imitation Platform")
        self.resize(1100, 650)

        tabs = QTabWidget()
        self.projects_tab = ProjectsTab(db_path)
        tabs.addTab(self.projects_tab, "Проекты")
        self.records_tab = RecordsTab(db_path, data_dir, monitor, fps, frame_format, region)
        tabs.addTab(self.records_tab, "Записи")
        self.training_tab = TrainingTab(data_dir, validation_split, test_split, seed)
        tabs.addTab(self.training_tab, "Обучение")
        self.setCentralWidget(tabs)

        # Selecting a project in the Projects tab updates the other tabs.
        self.projects_tab.project_selected.connect(self._on_project_selected)

    def _on_project_selected(self, project_id: str) -> None:
        """Pass the newly selected project to the Records and Training tabs."""
        name = self.projects_tab.selected_project_name() or project_id
        self.records_tab.set_project(project_id, name)
        self.training_tab.set_project(project_id, name)
