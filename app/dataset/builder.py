"""Build training samples (frame + action labels) from demonstration folders.

A sample is one frame plus its FrameLabel. Frames whose file is missing or
cannot be decoded are skipped and counted, never silently dropped.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.dataset.labels import FrameLabel, build_frame_labels

LOGGER = logging.getLogger(__name__)


@dataclass
class Sample:
    """One training example: where the frame is and what happened next to it."""

    demo_id: str
    frame_path: Path
    label: FrameLabel


@dataclass
class DemoReport:
    """Per-recording statistics for the dataset report."""

    demo_id: str
    frames_total: int = 0
    frames_skipped: int = 0
    events_total: int = 0
    problems: list[str] = field(default_factory=list)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank lines; malformed lines raise ValueError."""
    rows: list[dict[str, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} line {n}: {exc}") from exc
    return rows


def load_demo_samples(demo_dir: Path) -> tuple[list[Sample], DemoReport]:
    """Build samples for one demonstration folder.

    Args:
        demo_dir: data/demonstrations/<project>/<demo>/ folder.

    Returns:
        The samples that could be used and a report with skip counts.
    """
    report = DemoReport(demo_id=demo_dir.name)
    index_path = demo_dir / "frames" / "index.jsonl"
    events_path = demo_dir / "events.jsonl"
    if not index_path.exists() or not events_path.exists():
        report.problems.append("missing frames/index.jsonl or events.jsonl")
        return [], report

    try:
        frame_rows = _read_jsonl(index_path)
        events = _read_jsonl(events_path)
    except ValueError as exc:
        report.problems.append(str(exc))
        return [], report

    frame_rows.sort(key=lambda r: int(r["index"]))
    report.frames_total = len(frame_rows)
    report.events_total = len(events)
    timestamps = [float(r["timestamp"]) for r in frame_rows]
    try:
        labels = build_frame_labels(timestamps, events)
    except ValueError as exc:
        report.problems.append(str(exc))
        return [], report

    samples: list[Sample] = []
    for row, label in zip(frame_rows, labels):
        frame_path = demo_dir / "frames" / str(row["file"])
        if not frame_path.exists():
            report.frames_skipped += 1
            continue
        samples.append(Sample(demo_id=demo_dir.name, frame_path=frame_path, label=label))
    if report.frames_skipped:
        LOGGER.warning("%s: skipped %d frames with missing files",
                       demo_dir.name, report.frames_skipped)
    return samples, report
