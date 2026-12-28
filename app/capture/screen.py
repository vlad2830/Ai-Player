"""Screen capture with mss: primary-monitor detection and frame saving.

Frames are written as JPEG or PNG with a monotonic timestamp each.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mss
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MonitorInfo:
    """Description of a physical monitor as reported by mss."""

    index: int
    left: int
    top: int
    width: int
    height: int
    is_primary: bool


def list_monitors() -> list[MonitorInfo]:
    """Return physical monitors (mss index >= 1). Index 0 is the virtual desktop."""
    with mss.MSS() as sct:
        monitors = []
        for idx, m in enumerate(sct.monitors[1:], start=1):
            monitors.append(MonitorInfo(
                index=idx,
                left=m["left"],
                top=m["top"],
                width=m["width"],
                height=m["height"],
                is_primary=bool(m.get("is_primary", False)),
            ))
        return monitors


def find_primary_monitor_index() -> int:
    """Return the mss index of the Windows primary monitor.

    Falls back to 1 if no monitor reports is_primary.
    """
    for mon in list_monitors():
        if mon.is_primary:
            return mon.index
    LOGGER.warning("No primary monitor flagged by mss; falling back to index 1")
    return 1


def resolve_monitor_index(configured: int | str) -> int:
    """Resolve the configured monitor value to an mss index.

    Args:
        configured: Integer index, or "primary" to auto-detect the main monitor.
    """
    if configured == "primary":
        return find_primary_monitor_index()
    index = int(configured)
    valid = [m.index for m in list_monitors()]
    if index not in valid:
        raise ValueError(f"Monitor {index} not found. Available: {valid}")
    return index


class ScreenGrabber:
    """Grabs one monitor (or region) and returns BGR numpy frames."""

    def __init__(self, monitor_index: int, region: dict[str, int] | None = None) -> None:
        """Create a grabber for the given monitor, optionally restricted to a region.

        Args:
            monitor_index: mss monitor index (>=1).
            region: Optional dict with left, top, width, height relative to the monitor.
        """
        self._sct = mss.MSS()
        monitors = self._sct.monitors
        if monitor_index >= len(monitors):
            self._sct.close()
            raise ValueError(f"Monitor {monitor_index} not found")
        base = monitors[monitor_index]
        if region:
            self._box: dict[str, int] = {
                "left": base["left"] + int(region["left"]),
                "top": base["top"] + int(region["top"]),
                "width": int(region["width"]),
                "height": int(region["height"]),
            }
        else:
            self._box = {k: base[k] for k in ("left", "top", "width", "height")}
        LOGGER.info("Capture box: %s", self._box)

    @property
    def resolution(self) -> tuple[int, int]:
        """Return (width, height) of the captured area."""
        return self._box["width"], self._box["height"]

    def grab_bgr(self) -> np.ndarray:
        """Capture the area and return a BGR uint8 array of shape (H, W, 3)."""
        shot = self._sct.grab(self._box)
        frame = np.asarray(shot)  # BGRA
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def close(self) -> None:
        """Release the underlying mss handle."""
        self._sct.close()

    def __enter__(self) -> "ScreenGrabber":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def save_frame(frame_bgr: np.ndarray, path: Path, frame_format: str) -> None:
    """Write a BGR frame as JPEG (quality 92) or PNG.

    Raises:
        ValueError: For unknown formats.
        OSError: If the file cannot be written.
    """
    if frame_format == "jpg":
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    elif frame_format == "png":
        ok, buf = cv2.imencode(".png", frame_bgr)
    else:
        raise ValueError(f"Unsupported frame format: {frame_format}")
    if not ok:
        raise OSError(f"Failed to encode frame for {path}")
    path.write_bytes(buf.tobytes())
