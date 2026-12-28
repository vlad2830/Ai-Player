"""Application configuration dataclass with validation.

Field names are flat; the YAML layout (sections) is handled by app/config_io.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALID_COLOR_MODES = ("rgb", "grayscale")
VALID_BACKBONES = ("resnet18", "small_cnn")


@dataclass
class AppConfig:
    """Flat application configuration mirroring configs/default.yaml sections."""

    # app
    data_dir: str = "data"
    checkpoints_dir: str = "checkpoints"
    logs_dir: str = "logs"
    # capture
    fps: int = 15
    monitor: int = 1
    region: dict[str, int] | None = None
    image_width: int = 224
    image_height: int = 224
    color_mode: str = "rgb"
    # dataset
    sequence_length: int = 8
    stride: int = 1
    validation_split: float = 0.15
    test_split: float = 0.15
    # model
    backbone: str = "resnet18"
    pretrained: bool = True
    hidden_size: int = 256
    num_layers: int = 1
    dropout: float = 0.1
    # training
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    mixed_precision: bool = True
    num_workers: int = 4
    patience: int = 8
    gradient_accumulation_steps: int = 1
    seed: int = 42
    # inference
    inference_fps: int = 15
    confidence_threshold: float = 0.7
    max_mouse_delta: int = 50
    dry_run: bool = True
    emergency_stop_key: str = "F8"
    click_cooldown_ms: int = 100
    key_cooldown_ms: int = 50
    max_session_seconds: int = 3600
    allowed_keys: list[str] = field(default_factory=list)
    # loss weights
    loss_weights: dict[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        """Check values and raise ValueError listing every invalid field."""
        errors: list[str] = []
        checks: list[tuple[bool, str]] = [
            (self.fps > 0, "capture.fps must be positive"),
            (self.image_width > 0 and self.image_height > 0,
             "capture.image_width/image_height must be positive"),
            (self.color_mode in VALID_COLOR_MODES,
             f"capture.color_mode must be one of {VALID_COLOR_MODES}"),
            (self.sequence_length > 0, "dataset.sequence_length must be positive"),
            (self.stride > 0, "dataset.stride must be positive"),
            (0.0 <= self.validation_split < 1.0, "dataset.validation_split must be in [0, 1)"),
            (0.0 <= self.test_split < 1.0, "dataset.test_split must be in [0, 1)"),
            (self.validation_split + self.test_split < 1.0,
             "validation_split + test_split must be < 1"),
            (self.backbone in VALID_BACKBONES, f"model.backbone must be one of {VALID_BACKBONES}"),
        ]
        checks += [
            (self.hidden_size > 0, "model.hidden_size must be positive"),
            (self.num_layers > 0, "model.num_layers must be positive"),
            (0.0 <= self.dropout < 1.0, "model.dropout must be in [0, 1)"),
            (self.batch_size > 0, "training.batch_size must be positive"),
            (self.epochs > 0, "training.epochs must be positive"),
            (self.learning_rate > 0, "training.learning_rate must be positive"),
            (self.weight_decay >= 0, "training.weight_decay must be non-negative"),
            (self.num_workers >= 0, "training.num_workers must be non-negative"),
            (self.patience >= 0, "training.patience must be non-negative"),
            (self.gradient_accumulation_steps > 0,
             "training.gradient_accumulation_steps must be positive"),
            (0.0 <= self.confidence_threshold <= 1.0,
             "inference.confidence_threshold must be in [0, 1]"),
            (self.inference_fps > 0, "inference.fps must be positive"),
            (self.max_mouse_delta > 0, "inference.max_mouse_delta must be positive"),
            (self.click_cooldown_ms >= 0, "inference.click_cooldown_ms must be non-negative"),
            (self.key_cooldown_ms >= 0, "inference.key_cooldown_ms must be non-negative"),
            (self.max_session_seconds > 0, "inference.max_session_seconds must be positive"),
        ]
        for ok, message in checks:
            if not ok:
                errors.append(message)
        if errors:
            raise ValueError("Invalid configuration: " + "; ".join(errors))

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a nested dict matching the YAML layout."""
        return {
            "app": {
                "data_dir": self.data_dir,
                "checkpoints_dir": self.checkpoints_dir,
                "logs_dir": self.logs_dir,
            },
            "capture": {
                "fps": self.fps,
                "monitor": self.monitor,
                "region": self.region,
                "image_width": self.image_width,
                "image_height": self.image_height,
                "color_mode": self.color_mode,
            },
            "dataset": {
                "sequence_length": self.sequence_length,
                "stride": self.stride,
                "validation_split": self.validation_split,
                "test_split": self.test_split,
            },
            "model": {
                "backbone": self.backbone,
                "pretrained": self.pretrained,
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
            },
            "training": {
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
                "mixed_precision": self.mixed_precision,
                "num_workers": self.num_workers,
                "patience": self.patience,
                "gradient_accumulation_steps": self.gradient_accumulation_steps,
                "seed": self.seed,
            },
            "inference": {
                "fps": self.inference_fps,
                "confidence_threshold": self.confidence_threshold,
                "max_mouse_delta": self.max_mouse_delta,
                "dry_run": self.dry_run,
                "emergency_stop_key": self.emergency_stop_key,
                "click_cooldown_ms": self.click_cooldown_ms,
                "key_cooldown_ms": self.key_cooldown_ms,
                "max_session_seconds": self.max_session_seconds,
                "allowed_keys": self.allowed_keys,
            },
            "loss_weights": dict(self.loss_weights),
        }

