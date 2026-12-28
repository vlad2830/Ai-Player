"""Training loop for the behavior-cloning policy.

Loss: mouse deltas use MSE (regression); all other targets use BCE with logits.
The best checkpoint is picked by validation loss (or train loss when there is no
validation split). Each epoch writes last.pt; the best epoch is written to best.pt.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from app.dataset.builder import Sample
from app.dataset.torch_data import BASE_TARGETS, make_loader
from app.models.policy import FramePolicy

LOGGER = logging.getLogger(__name__)
N_MOUSE = 2  # mouse_dx, mouse_dy are regressed; everything after is binary


@dataclass
class TrainConfig:
    """Hyperparameters for one training run."""

    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    image_size: tuple[int, int] = (128, 72)
    seed: int = 42
    amp: bool = True


@dataclass
class TrainResult:
    """Outcome of a training run: checkpoint paths, best epoch and per-epoch history."""

    best_checkpoint: Path
    last_checkpoint: Path
    best_epoch: int
    best_metric: float
    history: list[dict[str, Any]]


def compute_loss(out: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (total, mouse_mse, binary_bce) for a batch."""
    mouse = nn.functional.mse_loss(out[:, :N_MOUSE], y[:, :N_MOUSE])
    binary = nn.functional.binary_cross_entropy_with_logits(out[:, N_MOUSE:], y[:, N_MOUSE:])
    return mouse + binary, mouse.detach(), binary.detach()


@torch.no_grad()
def evaluate(model: nn.Module, loader: Any, device: torch.device) -> dict[str, float]:
    """Loss and accuracy over a loader, weighted by batch size.

    baseline_accuracy is what an always-zero predictor scores, so high accuracy
    on sparse actions can be read against it.
    """
    model.eval()
    n_total = 0
    loss_sum = mse_sum = bce_sum = 0.0
    n_bin = correct = positives = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss, mse, bce = compute_loss(out, y)
        n = x.shape[0]
        n_total += n
        loss_sum += float(loss) * n
        mse_sum += float(mse) * n
        bce_sum += float(bce) * n
        pred = (torch.sigmoid(out[:, N_MOUSE:]) >= 0.5).float()
        target = y[:, N_MOUSE:]
        correct += int((pred == target).sum())
        positives += int(target.sum())
        n_bin += int(target.numel())
    if n_total == 0:
        return {}
    return {
        "loss": loss_sum / n_total,
        "mouse_mse": mse_sum / n_total,
        "binary_loss": bce_sum / n_total,
        "binary_accuracy": correct / n_bin,
        "binary_positive_rate": positives / n_bin,
        "baseline_accuracy": 1.0 - positives / n_bin,
    }


def save_checkpoint(path: Path, model: nn.Module, key_vocab: list[str],
                    cfg: TrainConfig, epoch: int, metrics: dict[str, float]) -> None:
    """Save weights plus what is needed to rebuild the model and its targets."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "key_vocab": list(key_vocab),
        "config": asdict(cfg),
        "epoch": epoch,
        "metrics": metrics,
    }, path)


def load_checkpoint(path: Path, device: torch.device | None = None) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model from a checkpoint. Returns (model in eval mode, metadata)."""
    dev = device or torch.device("cpu")
    blob = torch.load(path, map_location=dev, weights_only=False)
    key_vocab = blob["key_vocab"]
    cfg = blob["config"]
    model = FramePolicy(len(BASE_TARGETS) + len(key_vocab), input_size=tuple(cfg["image_size"]))
    model.load_state_dict(blob["model_state"])
    model.to(dev).eval()
    meta = {"key_vocab": key_vocab, "config": cfg, "epoch": blob["epoch"], "metrics": blob["metrics"]}
    return model, meta


def _run_epoch(model: nn.Module, loader: Any, opt: torch.optim.Optimizer,
               scaler: torch.amp.GradScaler, dev: torch.device, use_amp: bool) -> float:
    """One pass over the training loader. Returns mean loss per sample."""
    model.train()
    total = 0.0
    seen = 0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            out = model(x)
        loss, _, _ = compute_loss(out.float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total += loss.detach().item() * x.shape[0]
        seen += x.shape[0]
    return total / max(seen, 1)


def train(
    train_samples: list[Sample],
    val_samples: list[Sample],
    key_vocab: list[str],
    out_dir: Path,
    cfg: TrainConfig | None = None,
    device: torch.device | None = None,
) -> TrainResult:
    """Train the policy; save last.pt, best.pt and history.json to out_dir."""
    cfg = cfg or TrainConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.amp and dev.type == "cuda"

    model = FramePolicy(len(BASE_TARGETS) + len(key_vocab), input_size=cfg.image_size).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(dev.type, enabled=use_amp)
    train_loader = make_loader(train_samples, key_vocab, cfg.image_size, cfg.batch_size,
                               shuffle=True, seed=cfg.seed)
    val_loader = make_loader(val_samples, key_vocab, cfg.image_size, cfg.batch_size) if val_samples else None

    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    best_metric = math.inf
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        started = time.perf_counter()
        train_loss = _run_epoch(model, train_loader, opt, scaler, dev, use_amp)
        record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "seconds": round(time.perf_counter() - started, 2),
        }
        metrics: dict[str, float] = {"train_loss": train_loss}
        if val_loader is not None:
            val = evaluate(model, val_loader, dev)
            record.update({f"val_{k}": v for k, v in val.items()})
            metrics.update({f"val_{k}": v for k, v in val.items()})
            selection = val["loss"]
        else:
            selection = train_loss
        history.append(record)

        save_checkpoint(last_path, model, key_vocab, cfg, epoch, metrics)
        if selection < best_metric:
            best_metric = selection
            best_epoch = epoch
            save_checkpoint(best_path, model, key_vocab, cfg, epoch, metrics)
        LOGGER.info("epoch %d: %s", epoch, {k: round(v, 4) if isinstance(v, float) else v for k, v in record.items()})

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return TrainResult(
        best_checkpoint=best_path,
        last_checkpoint=last_path,
        best_epoch=best_epoch,
        best_metric=best_metric,
        history=history,
    )
