"""Status window shown during recording: REC, elapsed time, FPS, event count.

Recording runs in the DemonstrationRecorder threads; this window only polls
its state on a Qt timer, so the UI stays responsive. Hotkeys F9 (start),
F10 (stop) and F8 (emergency stop) are wired through HotkeyController.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

from app.capture.recorder import DemonstrationRecorder, RecordingResult

LOGGER = logging.getLogger(__name__)


class RecordingIndicator(QWidget):
    """Small always-on-top panel with recording status."""

    def __init__(self, recorder: DemonstrationRecorder) -> None:
        """Build the indicator for an already created recorder."""
        super().__init__()
        self._recorder = recorder
        self.setWindowTitle("REC")
        self.setWindowFlags(Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self._rec = QLabel("● REC")
        self._rec.setStyleSheet("color: red; font-size: 22px; font-weight: bold;")
        self._info = QLabel("00:00  |  FPS: 0  |  События: 0")
        self._hint = QLabel("F10 или F8 — остановить и сохранить")
        layout = QVBoxLayout(self)
        for w in (self._rec, self._info, self._hint):
            layout.addWidget(w)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(250)
        self._last_count = 0
        self._last_time = 0.0

    def _refresh(self) -> None:
        """Update the labels from the recorder state."""
        elapsed = self._recorder.elapsed
        if elapsed == 0:
            self._rec.setText("● ЖДЁМ F9")
            self._rec.setStyleSheet("color: gray; font-size: 22px; font-weight: bold;")
            self._info.setText("Нажмите F9, чтобы начать запись")
            return
        self._rec.setText("● REC")
        self._rec.setStyleSheet("color: red; font-size: 22px; font-weight: bold;")
        frames = self._recorder.frame_count
        fps = frames / elapsed if elapsed > 0 else 0.0
        mins, secs = divmod(int(elapsed), 60)
        self._info.setText(
            f"{mins:02d}:{secs:02d}  |  FPS: {fps:4.1f}  |  "
            f"Кадры: {frames}  |  События: {self._recorder.event_count}"
        )
        if self._recorder.error is not None:
            self._rec.setText("● ОШИБКА")
            self._rec.setStyleSheet("color: orange; font-size: 22px; font-weight: bold;")
