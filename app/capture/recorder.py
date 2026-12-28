"""Demonstration recorder: synchronised screen frames and input events.

A capture thread grabs frames at a fixed FPS and hands them to a writer
thread, so disk I/O never delays the capture clock. Frames and input events
share one perf_counter() origin, which keeps them aligned.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.capture.format import FRAME_FORMATS, DemonstrationMetadata, check_integrity
from app.capture.input_events import EventRecorder
from app.capture.screen import ScreenGrabber, save_frame

LOGGER = logging.getLogger(__name__)
SUPPORTED_FPS = (10, 15, 20, 30)


@dataclass
class RecordingResult:
    """Summary returned when a recording finishes."""

    demo_dir: Path
    frame_count: int
    event_count: int
    duration: float
    integrity_problems: list[str]


class DemonstrationRecorder:
    """Records one demonstration into <demo_root>/<demo_id>/."""

    def __init__(
        self,
        demo_root: Path,
        demo_id: str,
        monitor_index: int,
        fps: int = 15,
        frame_format: str = "jpg",
        region: dict[str, int] | None = None,
    ) -> None:
        """Prepare a recording; nothing is captured until start().

        Args:
            demo_root: Parent directory, normally data/demonstrations.
            demo_id: Unique name of the demonstration folder.
            monitor_index: mss monitor index to capture.
            fps: Capture frame rate, one of SUPPORTED_FPS.
            frame_format: "jpg" or "png".
            region: Optional sub-rectangle of the monitor.
        """
        if fps not in SUPPORTED_FPS:
            raise ValueError(f"fps must be one of {SUPPORTED_FPS}, got {fps}")
        if frame_format not in FRAME_FORMATS:
            raise ValueError(f"frame_format must be one of {FRAME_FORMATS}")
        self.demo_id = demo_id
        self.demo_dir = Path(demo_root) / demo_id
        self.frames_dir = self.demo_dir / "frames"
        self.monitor_index = monitor_index
        self.fps = fps
        self.frame_format = frame_format
        self.region = region
        self.resolution = (0, 0)
        self.frame_count = 0
        self._grabber: ScreenGrabber | None = None
        self._events = EventRecorder()
        self._queue: queue.Queue[tuple[int, float, Any] | None] = queue.Queue(maxsize=600)
        self._capture_thread: threading.Thread | None = None
        self._writer_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._t0 = 0.0
        self._duration = 0.0
        self._error: BaseException | None = None

    @property
    def elapsed(self) -> float:
        """Seconds since start (0 before start)."""
        return time.perf_counter() - self._t0 if self._t0 else 0.0

    @property
    def event_count(self) -> int:
        """Input events recorded so far."""
        return self._events.count

    @property
    def error(self) -> BaseException | None:
        """First exception raised by a worker thread, if any."""
        return self._error

    def start(self) -> None:
        """Create folders, start input listeners and the capture and writer threads."""
        if self._capture_thread is not None:
            raise RuntimeError("recording already started")
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._grabber = ScreenGrabber(self.monitor_index, self.region)
        self.resolution = self._grabber.resolution
        self._t0 = time.perf_counter()
        self._events.start(self._t0)
        self._writer_thread = threading.Thread(target=self._write_loop, name="frame-writer", daemon=True)
        self._capture_thread = threading.Thread(target=self._capture_loop, name="frame-capture", daemon=True)
        self._writer_thread.start()
        self._capture_thread.start()
        LOGGER.info("Recording %s: %d FPS, %s, monitor %d",
                    self.demo_id, self.fps, self.resolution, self.monitor_index)

    def _capture_loop(self) -> None:
        """Grab frames at a fixed rate and enqueue them with their timestamps."""
        interval = 1.0 / self.fps
        index = 0
        next_tick = self._t0
        try:
            while not self._stop.is_set():
                now = time.perf_counter()
                if now < next_tick:
                    self._stop.wait(next_tick - now)
                    continue
                frame = self._grabber.grab_bgr()  # type: ignore[union-attr]
                self._queue.put((index, round(now - self._t0, 6), frame))
                index += 1
                next_tick += interval
                if now - next_tick > interval:  # far behind: resync, do not burst
                    next_tick = now + interval
        except BaseException as exc:
            LOGGER.exception("Capture thread failed")
            self._error = exc
            self._stop.set()
        finally:
            self._queue.put(None)

    def _write_loop(self) -> None:
        """Write frames to disk and append each frame to frames/index.jsonl."""
        index_path = self.frames_dir / "index.jsonl"
        try:
            with open(index_path, "w", encoding="utf-8") as index_file:
                while True:
                    item = self._queue.get()
                    if item is None:
                        break
                    idx, ts, frame = item
                    name = f"{idx:06d}.{self.frame_format}"
                    save_frame(frame, self.frames_dir / name, self.frame_format)
                    index_file.write(json.dumps({"index": idx, "timestamp": ts, "file": name}) + "\n")
                    index_file.flush()
                    self.frame_count = idx + 1
        except BaseException as exc:
            LOGGER.exception("Frame writer failed")
            self._error = exc
            self._stop.set()

    def stop(self) -> RecordingResult:
        """Stop capture, flush frames, save events and metadata, check integrity."""
        if self._capture_thread is None:
            raise RuntimeError("recording was not started")
        self._stop.set()
        self._capture_thread.join(timeout=10.0)
        self._duration = time.perf_counter() - self._t0
        events = self._events.stop()
        if self._grabber is not None:
            self._grabber.close()
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=60.0)

        self.demo_dir.mkdir(parents=True, exist_ok=True)
        with open(self.demo_dir / "events.jsonl", "w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n")

        meta = DemonstrationMetadata(
            demo_id=self.demo_id,
            name=self.demo_id,
            fps=self.fps,
            monitor_index=self.monitor_index,
            resolution=self.resolution,
            frame_format=self.frame_format,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            duration=round(self._duration, 3),
            frame_count=self.frame_count,
            event_count=len(events),
        )
        (self.demo_dir / "metadata.json").write_text(
            json.dumps(meta.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

        problems = check_integrity(self.demo_dir)
        if self._error is not None:
            problems.insert(0, f"worker error: {self._error!r}")
        for p in problems:
            LOGGER.warning("Integrity: %s", p)
        LOGGER.info("Recording %s saved: %d frames, %d events, %.1f s",
                    self.demo_id, self.frame_count, len(events), self._duration)
        return RecordingResult(self.demo_dir, self.frame_count, len(events),
                               self._duration, problems)
