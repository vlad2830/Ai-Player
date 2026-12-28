"""Tests for the policy model and the training loop (CPU, tiny synthetic data)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from app.dataset.builder import Sample
from app.dataset.labels import FrameLabel
from app.dataset.torch_data import BASE_TARGETS, make_loader
from app.models.policy import FramePolicy
from app.training.trainer import TrainConfig, compute_loss, evaluate, load_checkpoint, train

CPU = torch.device("cpu")
SIZE = (32, 18)


def _synthetic_samples(root: Path, n: int = 24) -> list[Sample]:
    """Frames whose colour tells the model whether 'w' is held (learnable signal)."""
    root.mkdir(parents=True, exist_ok=True)
    samples = []
    for i in range(n):
        pressed = i % 2 == 0
        img = np.zeros((18, 32, 3), dtype=np.uint8)
        img[:, :, 0 if pressed else 2] = 255  # blue when 'w' pressed, red otherwise (BGR)
        path = root / f"f{i:03d}.jpg"
        assert cv2.imwrite(str(path), img), f"failed to write {path}"
        label = FrameLabel(timestamp=float(i), key_down=("w",) if pressed else ())
        samples.append(Sample(demo_id="synthetic", frame_path=path, label=label))
    return samples


def test_model_output_shape() -> None:
    model = FramePolicy(n_outputs=15, input_size=(128, 72))
    out = model(torch.zeros(2, 3, 72, 128))
    assert out.shape == (2, 15)


def test_loss_is_zero_for_perfect_prediction() -> None:
    y = torch.zeros(4, len(BASE_TARGETS) + 2)
    y[:, 2] = 1.0
    out = torch.full_like(y, 0.0)
    out[:, 2] = 50.0  # strongly positive logit where the target is 1
    out[:, 3:] = -50.0  # strongly negative where the target is 0
    out[:, :2] = y[:, :2]
    total, mse, bce = compute_loss(out, y)
    assert float(mse) == 0.0
    assert float(bce) < 1e-6


def test_evaluate_reports_baseline(tmp_path: Path) -> None:
    samples = _synthetic_samples(tmp_path, n=8)
    loader = make_loader(samples, ["w"], image_size=SIZE, batch_size=4)
    model = FramePolicy(len(BASE_TARGETS) + 1, input_size=SIZE)
    m = evaluate(model, loader, CPU)
    assert 0.0 <= m["binary_accuracy"] <= 1.0
    assert 0.0 < m["binary_positive_rate"] < 1.0
    assert abs(m["baseline_accuracy"] - (1.0 - m["binary_positive_rate"])) < 1e-9


def test_training_reduces_loss_and_saves_checkpoints(tmp_path: Path) -> None:
    samples = _synthetic_samples(tmp_path / "frames", n=24)
    out_dir = tmp_path / "run"
    cfg = TrainConfig(epochs=12, lr=3e-3, batch_size=8, image_size=SIZE, amp=False)
    result = train(samples[:16], samples[16:], ["w"], out_dir, cfg, device=CPU)

    assert result.best_checkpoint.exists()
    assert result.last_checkpoint.exists()
    assert (out_dir / "history.json").exists()
    assert len(result.history) == 12
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]

    model, meta = load_checkpoint(result.best_checkpoint, CPU)
    assert meta["key_vocab"] == ["w"]
    assert meta["epoch"] == result.best_epoch
    assert model(torch.zeros(1, 3, 18, 32)).shape == (1, len(BASE_TARGETS) + 1)


def test_training_without_validation_uses_train_loss(tmp_path: Path) -> None:
    samples = _synthetic_samples(tmp_path / "frames", n=8)
    cfg = TrainConfig(epochs=2, batch_size=4, image_size=SIZE, amp=False)
    result = train(samples, [], ["w"], tmp_path / "run", cfg, device=CPU)
    assert result.best_checkpoint.exists()
    assert "val_loss" not in result.history[0]
