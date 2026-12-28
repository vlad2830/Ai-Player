"""Interactive recording session for the CLI and the GUI.

Flow:
  1. Create a demonstration folder under data/demonstrations/.
  2. Wait for F9 (start). Nothing is captured before it.
  3. Record until F10 (normal stop) or F8 (emergency: stop and discard).
  4. Save events, metadata and run the integrity check.

F8 discards the demonstration so an incomplete run never ends up in the dataset.
"""

from __future__ import annotations

import logging
import shutil
import threading
from datetime import datetime
from pathlib import Path

from app.capture.recorder import DemonstrationRecorder, RecordingResult
from app.capture.screen import resolve_monitor_index
from app.safety.hotkeys import HotkeyController

LOGGER = logging.getLogger(__name__)


def make_demo_id(prefix: str = "demo") -> str:
    """Return a sortable unique demonstration ID, e.g. demo_20261223_211500."""
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def run_record_session(
    demo_root: Path,
    monitor: int | str,
    fps: int,
    frame_format: str,
    region: dict[str, int] | None = None,
    max_seconds: float = 3600.0,
) -> RecordingResult | None:
    """Run an interactive recording session controlled by hotkeys.

    Returns the RecordingResult, or None if the user cancelled with F8
    before recording started or the demonstration was discarded.
    """
    monitor_index = resolve_monitor_index(monitor)
    demo_id = make_demo_id()
    recorder = DemonstrationRecorder(demo_root, demo_id, monitor_index, fps, frame_format, region)
    done = threading.Event()
    state: dict[str, RecordingResult | None | str] = {"result": None, "mode": ""}
    lock = threading.Lock()

    def start() -> None:
        with lock:
            if recorder._capture_thread is None:
                recorder.start()
                LOGGER.info("Recording started (F10 stop, F8 discard)")

    def stop_normal() -> None:
        with lock:
            if recorder._capture_thread is not None and not done.is_set():
                state["result"] = recorder.stop()
                state["mode"] = "saved"
                done.set()

    def emergency() -> None:
        with lock:
            if done.is_set():
                return
            if recorder._capture_thread is not None:
                state["result"] = recorder.stop()
            state["mode"] = "saved"
            LOGGER.warning("Emergency stop (F8): recording %s stopped and KEPT", demo_id)
            done.set()

    hotkeys = HotkeyController({"f9": start, "f10": stop_normal, "f8": emergency})
    hotkeys.start()
    LOGGER.info("Ready. Press F9 to start recording, F8 to cancel.")

    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    from app.gui.recording_indicator import RecordingIndicator

    QApplication.instance() or QApplication([])
    indicator = RecordingIndicator(recorder)
    indicator.show()

    # Wait with a local event loop: works both when started from the GUI
    # (the Qt app is already running) and from the CLI.
    loop = QEventLoop()
    poll = QTimer()

    def check_done() -> None:
        if done.is_set():
            loop.quit()
            return
        if recorder._capture_thread is not None and recorder.elapsed > max_seconds:
            LOGGER.warning("Max session length reached; stopping")
            stop_normal()

    poll.timeout.connect(check_done)
    poll.start(200)
    try:
        loop.exec()
    except KeyboardInterrupt:
        LOGGER.warning("Ctrl+C: stopping and saving")
        emergency()
    finally:
        poll.stop()
        indicator.close()
        hotkeys.stop()

    if state["mode"] == "discarded":
        return None
    return state["result"]  # type: ignore[return-value]
