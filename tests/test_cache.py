"""Tests for the dataset cache: round trip and fingerprint invalidation."""

from __future__ import annotations

import json
from pathlib import Path

from app.dataset.builder import load_demo_samples
from app.dataset.cache import dataset_fingerprint, load_cache, save_cache


def _make_demo(root: Path, name: str, n_frames: int = 4) -> Path:
    """Create a minimal recording with frames, index and events."""
    demo = root / name
    (demo / "frames").mkdir(parents=True)
    rows = []
    for i in range(n_frames):
        fname = f"{i:06d}.jpg"
        (demo / "frames" / fname).write_bytes(b"x")
        rows.append({"index": i, "timestamp": 1.0 + i * 0.1, "file": fname})
    (demo / "frames" / "index.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    events = [{"type": "key_down", "key": "w", "timestamp": 1.05}]
    (demo / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events), encoding="utf-8")
    return demo


def test_cache_round_trip(tmp_path: Path) -> None:
    demo = _make_demo(tmp_path, "demo_a")
    samples, _ = load_demo_samples(demo)
    fp = dataset_fingerprint([demo])
    cache = tmp_path / "cache.pkl"
    save_cache(samples, fp, cache)

    loaded = load_cache(cache, fp)
    assert loaded is not None
    assert len(loaded) == len(samples)
    assert loaded[0].label.key_down == samples[0].label.key_down
    assert loaded[0].frame_path == samples[0].frame_path


def test_cache_invalidated_when_recording_changes(tmp_path: Path) -> None:
    demo = _make_demo(tmp_path, "demo_a")
    samples, _ = load_demo_samples(demo)
    cache = tmp_path / "cache.pkl"
    save_cache(samples, dataset_fingerprint([demo]), cache)

    # Changing the events file must change the fingerprint and miss the cache.
    (demo / "events.jsonl").write_text(
        json.dumps({"type": "key_down", "key": "s", "timestamp": 1.2}), encoding="utf-8")
    assert load_cache(cache, dataset_fingerprint([demo])) is None


def test_cache_missing_file_returns_none(tmp_path: Path) -> None:
    assert load_cache(tmp_path / "absent.pkl", "anything") is None
