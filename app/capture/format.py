"""Demonstration storage format and integrity checks.

Layout of one demonstration::

    data/demonstrations/<demo_id>/
        frames/000000.jpg|png      one image per capture tick
        frames/index.jsonl         {"index", "timestamp", "file"} per frame
        events.jsonl               input events, one JSON object per line
        metadata.json              fps, resolution, counts, created_at, ...

All timestamps are monotonic seconds relative to the demonstration start.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

FORMAT_VERSION = 1
FRAME_FORMATS = ("jpg", "png")
EVENT_TYPES = (
    "mouse_move",
    "mouse_down",
    "mouse_up",
    "mouse_scroll",
    "key_down",
    "key_up",
)


@dataclass
class FrameRecord:
    """Index entry for one captured frame."""

    index: int
    timestamp: float
    file: str


@dataclass
class DemonstrationMetadata:
    """Top-level description stored in metadata.json."""

    demo_id: str
    name: str
    format_version: int = FORMAT_VERSION
    fps: int = 15
    monitor_index: int = 2
    resolution: tuple[int, int] = (0, 0)
    frame_format: str = "jpg"
    created_at: str = ""
    duration: float = 0.0
    frame_count: int = 0
    event_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        data = asdict(self)
        data["resolution"] = list(self.resolution)
        return data


def event_to_json(event: dict[str, Any]) -> str:
    """Serialise one event to a compact JSON line.

    Raises:
        ValueError: If the event type is unknown or timestamp is missing/negative.
    """
    event_type = event.get("type")
    if event_type not in EVENT_TYPES:
        raise ValueError(f"Unknown event type: {event_type!r}")
    timestamp = event.get("timestamp")
    if not isinstance(timestamp, (int, float)) or timestamp < 0:
        raise ValueError(f"Invalid timestamp in event: {event!r}")
    return json.dumps(event, ensure_ascii=False, separators=(",", ":"))


def parse_event_line(line: str) -> dict[str, Any]:
    """Parse and validate one line of events.jsonl."""
    event = json.loads(line)
    event_to_json(event)  # validates type and timestamp
    return event


def check_integrity(demo_dir: str | Path) -> list[str]:
    """Check a demonstration directory and return a list of problems.

    An empty list means the recording is consistent:
    - metadata.json exists and is readable;
    - frames/index.jsonl exists, timestamps are monotonic, frame files exist;
    - events.jsonl lines are valid and timestamps are monotonic;
    - counts in metadata match the actual files.
    """
    demo_dir = Path(demo_dir)
    problems: list[str] = []

    meta_path = demo_dir / "metadata.json"
    if not meta_path.exists():
        return [f"missing {meta_path.name}"]
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"metadata.json is corrupt: {exc}"]

    index_path = demo_dir / "frames" / "index.jsonl"
    frames: list[FrameRecord] = []
    if not index_path.exists():
        problems.append("frames/index.jsonl is missing")
    else:
        last_ts = -1.0
        for n, line in enumerate(index_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = FrameRecord(**json.loads(line))
            except (json.JSONDecodeError, TypeError) as exc:
                problems.append(f"frames/index.jsonl line {n}: {exc}")
                continue
            if rec.timestamp < last_ts:
                problems.append(f"frame {rec.index}: timestamp goes backwards")
            if not (demo_dir / "frames" / rec.file).exists():
                problems.append(f"frame file missing: {rec.file}")
            last_ts = rec.timestamp
            frames.append(rec)

    events_path = demo_dir / "events.jsonl"
    event_count = 0
    if not events_path.exists():
        problems.append("events.jsonl is missing")
    else:
        last_ts = -1.0
        for n, line in enumerate(events_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                ev = parse_event_line(line)
            except (json.JSONDecodeError, ValueError) as exc:
                problems.append(f"events.jsonl line {n}: {exc}")
                continue
            if ev["timestamp"] < last_ts:
                problems.append(f"events.jsonl line {n}: timestamp goes backwards")
            last_ts = ev["timestamp"]
            event_count += 1

    if meta.get("frame_count") != len(frames):
        problems.append(f"frame_count mismatch: metadata={meta.get('frame_count')} actual={len(frames)}")
    if meta.get("event_count") != event_count:
        problems.append(f"event_count mismatch: metadata={meta.get('event_count')} actual={event_count}")
    return problems
