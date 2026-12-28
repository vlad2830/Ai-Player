"""Cache for built dataset samples.

The cache is one pickle file holding the samples plus a fingerprint of the
source recordings. It is used only when the fingerprint matches, so a changed,
added or deleted recording always triggers a rebuild.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any

from app.dataset.builder import Sample
from app.dataset.labels import FrameLabel

CACHE_VERSION = 3  # 3: last mouse move per interval (reverted from sum)


def dataset_fingerprint(demo_dirs: list[Path]) -> str:
    """Hash the size and mtime of each recording's index and events files."""
    digest = hashlib.sha256(f"v{CACHE_VERSION}".encode())
    for demo in sorted(demo_dirs, key=lambda p: p.name):
        for part in (demo / "frames" / "index.jsonl", demo / "events.jsonl"):
            if part.exists():
                st = part.stat()
                digest.update(f"{demo.name}|{part.name}|{st.st_size}|{st.st_mtime_ns}".encode())
            else:
                digest.update(f"{demo.name}|{part.name}|missing".encode())
    return digest.hexdigest()


def _sample_to_dict(s: Sample) -> dict[str, Any]:
    """Serialize a Sample to plain Python types."""
    lbl = s.label
    return {
        "demo_id": s.demo_id,
        "frame_path": str(s.frame_path),
        "label": {
            "timestamp": lbl.timestamp,
            "mouse_dx": lbl.mouse_dx,
            "mouse_dy": lbl.mouse_dy,
            "mouse_moved": lbl.mouse_moved,
            "clicks": dict(lbl.clicks),
            "scroll": lbl.scroll,
            "key_down": list(lbl.key_down),
            "keys_held": list(lbl.keys_held),
        },
    }


def _dict_to_sample(d: dict[str, Any]) -> Sample:
    """Restore a Sample from the dict made by _sample_to_dict."""
    lbl = d["label"]
    label = FrameLabel(
        timestamp=lbl["timestamp"],
        mouse_dx=lbl["mouse_dx"],
        mouse_dy=lbl["mouse_dy"],
        mouse_moved=lbl["mouse_moved"],
        clicks=dict(lbl["clicks"]),
        scroll=lbl["scroll"],
        key_down=tuple(lbl["key_down"]),
        keys_held=tuple(lbl["keys_held"]),
    )
    return Sample(demo_id=d["demo_id"], frame_path=Path(d["frame_path"]), label=label)


def save_cache(samples: list[Sample], fingerprint: str, cache_path: Path) -> None:
    """Write samples and their fingerprint to cache_path."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": CACHE_VERSION,
        "fingerprint": fingerprint,
        "samples": [_sample_to_dict(s) for s in samples],
    }
    with open(cache_path, "wb") as f:
        pickle.dump(payload, f)


def load_cache(cache_path: Path, fingerprint: str) -> list[Sample] | None:
    """Return cached samples if the file exists and matches fingerprint, else None."""
    if not cache_path.exists():
        return None
    try:
        with open(cache_path, "rb") as f:
            payload = pickle.load(f)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("version") != CACHE_VERSION or payload.get("fingerprint") != fingerprint:
        return None
    return [_dict_to_sample(d) for d in payload["samples"]]
