"""Phase 2 tests: event format, integrity check and frame saving.

No real screen capture or input hooks are used here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.capture.format import check_integrity, event_to_json, parse_event_line
from app.capture.screen import save_frame


def test_event_serialisation_roundtrip() -> None:
    """A mouse_move event survives JSON encode/decode with the same fields."""
    ev = {"timestamp": 12.345, "type": "mouse_move", "x": 800, "y": 450, "dx": 4, "dy": -2}
    line = event_to_json(ev)
    assert json.loads(line) == ev
    assert parse_event_line(line) == ev


def test_unknown_event_type_rejected() -> None:
    """Unknown event types raise ValueError instead of being stored."""
    with pytest.raises(ValueError, match="Unknown event type"):
        event_to_json({"timestamp": 1.0, "type": "teleport"})


def test_negative_timestamp_rejected() -> None:
    """Timestamps are relative to the start, so negative values are invalid."""
    with pytest.raises(ValueError, match="timestamp"):
        event_to_json({"timestamp": -0.1, "type": "key_down", "key": "w"})


def test_key_event_format() -> None:
    """key_down example from the spec serialises with the expected keys."""
    line = event_to_json({"timestamp": 12.51, "type": "key_down", "key": "w"})
    assert json.loads(line) == {"timestamp": 12.51, "type": "key_down", "key": "w"}


def test_save_frame_jpg_and_png(tmp_path: Path) -> None:
    """JPG and PNG frames are written and decode back to the same shape."""
    import cv2

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[:, :, 1] = 200
    for fmt_name in ("jpg", "png"):
        path = tmp_path / f"f.{fmt_name}"
        save_frame(frame, path, fmt_name)
        decoded = cv2.imread(str(path))
        assert decoded is not None
        assert decoded.shape == frame.shape


def test_save_frame_rejects_unknown_format(tmp_path: Path) -> None:
    """Unsupported frame formats raise ValueError."""
    with pytest.raises(ValueError):
        save_frame(np.zeros((2, 2, 3), dtype=np.uint8), tmp_path / "x.bmp", "bmp")


def _make_demo(root: Path, frames: int = 3, events: int = 2) -> Path:
    """Create a consistent fake demonstration folder and return its path."""
    demo = root / "demo"
    (demo / "frames").mkdir(parents=True)
    lines = []
    for i in range(frames):
        name = f"{i:06d}.jpg"
        (demo / "frames" / name).write_bytes(b"x")
        lines.append(json.dumps({"index": i, "timestamp": i / 15, "file": name}))
    (demo / "frames" / "index.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ev_lines = [event_to_json({"timestamp": 0.1 * (i + 1), "type": "key_down", "key": "w"})
                for i in range(events)]
    (demo / "events.jsonl").write_text("\n".join(ev_lines) + "\n", encoding="utf-8")
    (demo / "metadata.json").write_text(json.dumps({"frame_count": frames, "event_count": events}))
    return demo


def test_integrity_ok_for_consistent_demo(tmp_path: Path) -> None:
    """A complete, consistent demonstration has no problems."""
    assert check_integrity(_make_demo(tmp_path)) == []


def test_integrity_detects_missing_frame_file(tmp_path: Path) -> None:
    """A frame listed in the index but absent on disk is reported."""
    demo = _make_demo(tmp_path)
    (demo / "frames" / "000001.jpg").unlink()
    assert any("000001.jpg" in p for p in check_integrity(demo))


def test_integrity_detects_count_mismatch(tmp_path: Path) -> None:
    """Metadata counts that disagree with the files are reported."""
    demo = _make_demo(tmp_path, frames=3, events=2)
    (demo / "metadata.json").write_text(json.dumps({"frame_count": 5, "event_count": 2}))
    assert any("frame_count mismatch" in p for p in check_integrity(demo))


def test_integrity_detects_backwards_timestamps(tmp_path: Path) -> None:
    """Non-monotonic event timestamps are reported."""
    demo = _make_demo(tmp_path, frames=1, events=0)
    bad = [event_to_json({"timestamp": 2.0, "type": "key_down", "key": "a"}),
           event_to_json({"timestamp": 1.0, "type": "key_up", "key": "a"})]
    (demo / "events.jsonl").write_text("\n".join(bad) + "\n")
    (demo / "metadata.json").write_text(json.dumps({"frame_count": 1, "event_count": 2}))
    assert any("goes backwards" in p for p in check_integrity(demo))


def test_integrity_reports_missing_metadata(tmp_path: Path) -> None:
    """A demonstration without metadata.json is reported, not crashed on."""
    assert check_integrity(tmp_path) == ["missing metadata.json"]
