"""Dry-run inference: predict actions for recorded frames without sending any input.

This module only reads frames, runs the policy and writes predictions next to
the ground truth. It never imports or calls input-injection code, so it is safe
to run while the game is open. Live control is a separate, later step.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from app.dataset.builder import Sample
from app.dataset.torch_data import MOVE_SCALE, make_loader
from app.training.trainer import load_checkpoint

BUTTON_INDEX = {"left": 3, "right": 4, "middle": 5}
MOVED_INDEX = 2
SCROLL_UP_INDEX = 6
SCROLL_DOWN_INDEX = 7
KEY_OFFSET = 8  # first key entry in the target vector


@dataclass
class FramePrediction:
    """Predicted and recorded actions for one frame."""

    demo_id: str
    timestamp: float
    mouse_dx: float
    mouse_dy: float
    mouse_moved_p: float
    clicks: list[str]
    scroll: int
    keys: list[str]
    truth_moved: bool
    truth_clicks: list[str]
    truth_keys: list[str]


def _decode_row(row: torch.Tensor, sample: Sample, key_vocab: list[str], threshold: float) -> FramePrediction:
    """Turn one raw model output row into a FramePrediction."""
    probs = torch.sigmoid(row[MOVED_INDEX:]).tolist()

    def on(index: int) -> bool:
        return probs[index - MOVED_INDEX] > threshold

    clicks = [name for name, idx in BUTTON_INDEX.items() if on(idx)]
    up, down = on(SCROLL_UP_INDEX), on(SCROLL_DOWN_INDEX)
    scroll = 1 if up and not down else (-1 if down and not up else 0)
    keys = [k for j, k in enumerate(key_vocab) if on(KEY_OFFSET + j)]
    label = sample.label
    return FramePrediction(
        demo_id=sample.demo_id,
        timestamp=label.timestamp,
        mouse_dx=float(row[0]) * MOVE_SCALE,
        mouse_dy=float(row[1]) * MOVE_SCALE,
        mouse_moved_p=probs[0],
        clicks=clicks,
        scroll=scroll,
        keys=keys,
        truth_moved=bool(label.mouse_moved),
        truth_clicks=[b for b in BUTTON_INDEX if label.clicks.get(b)],
        truth_keys=sorted(label.key_down),
    )


@torch.no_grad()
def predict_samples(
    checkpoint: Path,
    samples: list[Sample],
    threshold: float = 0.5,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> list[FramePrediction]:
    """Run the checkpoint over samples in order and return one prediction per sample."""
    dev = device or torch.device("cpu")
    model, meta = load_checkpoint(Path(checkpoint), dev)
    key_vocab = list(meta["key_vocab"])
    image_size = tuple(meta["config"]["image_size"])
    loader = make_loader(samples, key_vocab, image_size, batch_size, shuffle=False)

    predictions: list[FramePrediction] = []
    for x, _ in loader:
        out = model(x.to(dev)).cpu()
        for row in out:
            sample = samples[len(predictions)]
            predictions.append(_decode_row(row, sample, key_vocab, threshold))
    return predictions


def summarize(predictions: list[FramePrediction], threshold: float = 0.5) -> dict[str, Any]:
    """Aggregate agreement statistics between predictions and recorded actions."""
    n = len(predictions)
    if n == 0:
        return {"frames": 0}
    moved_pred = sum(p.mouse_moved_p >= threshold for p in predictions)
    moved_true = sum(p.truth_moved for p in predictions)
    moved_agree = sum((p.mouse_moved_p >= threshold) == p.truth_moved for p in predictions)
    keys_exact = sum(sorted(p.keys) == p.truth_keys for p in predictions)
    return {
        "frames": n,
        "mouse_moved_predicted_frames": moved_pred,
        "mouse_moved_recorded_frames": moved_true,
        "mouse_moved_agreement": moved_agree / n,
        "frames_with_predicted_keys": sum(bool(p.keys) for p in predictions),
        "frames_with_recorded_keys": sum(bool(p.truth_keys) for p in predictions),
        "key_set_exact_match": keys_exact / n,
        "frames_with_predicted_clicks": sum(bool(p.clicks) for p in predictions),
        "frames_with_recorded_clicks": sum(bool(p.truth_clicks) for p in predictions),
        "threshold": threshold,
    }


def write_report(predictions: list[FramePrediction], out_dir: Path, threshold: float = 0.5) -> dict[str, Any]:
    """Write predictions.jsonl and summary.json into out_dir. Returns the summary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
    summary = summarize(predictions, threshold)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
