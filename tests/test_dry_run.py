"""Tests for dry-run inference: decoding, order, and the no-input guarantee."""

from __future__ import annotations

import ast
from pathlib import Path

import cv2
import numpy as np
import torch

from app.dataset.builder import Sample
from app.dataset.labels import FrameLabel
from app.dataset.torch_data import BASE_TARGETS, MOVE_SCALE
from app.inference import dry_run
from app.inference.dry_run import _decode_row, predict_samples, summarize
from app.models.policy import FramePolicy
from app.training.trainer import TrainConfig, save_checkpoint

SIZE = (32, 18)
VOCAB = ["a", "w"]


def _sample(root: Path, i: int, label: FrameLabel) -> Sample:
    img = np.full((18, 32, 3), 40 * (i % 5), dtype=np.uint8)
    path = root / f"f{i:03d}.jpg"
    assert cv2.imwrite(str(path), img)
    return Sample(demo_id="d", frame_path=path, label=label)


def test_decode_thresholds_and_keys() -> None:
    label = FrameLabel(timestamp=1.0, key_down=("w",), clicks={"left": True, "right": False, "middle": False})
    sample = Sample("d", Path("x.jpg"), label)
    row = torch.full((len(BASE_TARGETS) + len(VOCAB),), -5.0)  # everything off by default
    row[0] = 0.5  # mouse_dx raw -> 50 px
    row[2] = 5.0  # mouse_moved logit -> high
    row[3] = 5.0  # left click on
    row[6] = 5.0  # scroll up on
    row[7] = 5.0  # scroll down on too -> cancels to 0
    row[8 + VOCAB.index("w")] = 5.0  # key w on
    pred = _decode_row(row, sample, VOCAB, threshold=0.5)
    assert pred.mouse_dx == 0.5 * MOVE_SCALE
    assert pred.mouse_moved_p > 0.9
    assert pred.clicks == ["left"]
    assert pred.scroll == 0
    assert pred.keys == ["w"]
    assert pred.truth_keys == ["w"]


def test_predictions_follow_sample_order(tmp_path: Path) -> None:
    samples = [_sample(tmp_path, i, FrameLabel(timestamp=float(i))) for i in range(7)]
    model = FramePolicy(len(BASE_TARGETS) + len(VOCAB), input_size=SIZE)
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, model, VOCAB, TrainConfig(image_size=SIZE), epoch=1, metrics={})

    preds = predict_samples(ckpt, samples, batch_size=3)
    assert len(preds) == len(samples)
    assert [p.timestamp for p in preds] == [float(i) for i in range(7)]


def test_summary_counts_agreement() -> None:
    label_move = FrameLabel(timestamp=0.0, mouse_moved=True)
    sample = Sample("d", Path("x.jpg"), label_move)
    row = torch.zeros(len(BASE_TARGETS) + len(VOCAB))
    row[2] = 5.0
    preds = [_decode_row(row, sample, VOCAB, 0.5)]
    s = summarize(preds)
    assert s["frames"] == 1
    assert s["mouse_moved_agreement"] == 1.0


def test_dry_run_module_cannot_send_input() -> None:
    """The dry-run module must not import any input-injection library."""
    src = Path(dry_run.__file__).read_text(encoding="utf-8")
    forbidden = {"pynput", "pyautogui", "keyboard", "ctypes", "win32api", "SendInput"}
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not (imported & forbidden)
    assert "SendInput" not in src
