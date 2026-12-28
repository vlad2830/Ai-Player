"""Tests for the PyTorch dataset and DataLoader."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from app.dataset.builder import Sample
from app.dataset.labels import FrameLabel
from app.dataset.torch_data import (
    BASE_TARGETS,
    MOVE_SCALE,
    DemoFrameDataset,
    build_key_vocab,
    make_loader,
    make_target,
    target_names,
)


def _frame(path: Path) -> Path:
    """Write a small BGR test image and return its path."""
    img = np.zeros((40, 80, 3), dtype=np.uint8)
    img[:, :, 2] = 255  # red in BGR
    cv2.imwrite(str(path), img)
    return path


def test_target_layout_and_names(tmp_path: Path) -> None:
    vocab = ["a", "w"]
    names = target_names(vocab)
    assert names[: len(BASE_TARGETS)] == list(BASE_TARGETS)
    assert names[-2:] == ["key:a", "key:w"]

    label = FrameLabel(
        timestamp=0.0,
        mouse_dx=50,
        mouse_dy=-900,
        mouse_moved=True,
        clicks={"left": True, "right": False, "middle": False},
        scroll=-1,
        key_down=("w",),
    )
    y = make_target(label, {"a": 0, "w": 1}, len(vocab))
    assert y.shape == (len(BASE_TARGETS) + 2,)
    assert y[0] == np.float32(50 / MOVE_SCALE)
    assert y[1] == np.float32(-1.0)  # clipped (-900 / 500 < -1)
    assert y[2] == 1.0  # mouse_moved
    assert y[3] == 1.0 and y[4] == 0.0 and y[5] == 0.0  # clicks
    assert y[6] == 0.0 and y[7] == 1.0  # scroll down
    assert y[len(BASE_TARGETS)] == 0.0  # key a not pressed
    assert y[len(BASE_TARGETS) + 1] == 1.0  # key w pressed


def test_key_vocab_is_sorted_and_unique(tmp_path: Path) -> None:
    f = _frame(tmp_path / "f.jpg")
    samples = [
        Sample("d", f, FrameLabel(0.0, key_down=("w", "a"))),
        Sample("d", f, FrameLabel(0.1, key_down=("a", "space"))),
    ]
    assert build_key_vocab(samples) == ["a", "space", "w"]


def test_item_shape_and_range(tmp_path: Path) -> None:
    f = _frame(tmp_path / "f.jpg")
    ds = DemoFrameDataset([Sample("d", f, FrameLabel(0.0))], ["w"], image_size=(64, 36))
    x, y = ds[0]
    assert x.shape == (3, 36, 64)
    assert x.dtype == torch.float32
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
    # red in RGB order: channel 0 is high, channel 2 is zero
    assert float(x[0].mean()) > 0.9 and float(x[2].mean()) < 0.1
    assert y.shape == (len(BASE_TARGETS) + 1,)


def test_missing_frame_raises(tmp_path: Path) -> None:
    ds = DemoFrameDataset([Sample("d", tmp_path / "nope.jpg", FrameLabel(0.0))], [])
    try:
        ds[0]
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")


def test_loader_batches_all_samples(tmp_path: Path) -> None:
    f = _frame(tmp_path / "f.jpg")
    samples = [Sample("d", f, FrameLabel(float(i))) for i in range(5)]
    loader = make_loader(samples, [], image_size=(32, 18), batch_size=2, shuffle=True, seed=1)
    batches = list(loader)
    assert len(batches) == 3
    assert sum(x.shape[0] for x, _ in batches) == 5
    assert batches[0][0].shape[1:] == (3, 18, 32)
