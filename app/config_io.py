"""Load and save YAML configuration files.

Reads configs/default.yaml (or any YAML file with the same layout) and
produces a validated AppConfig. Missing keys fall back to AppConfig defaults.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from app.config import AppConfig

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

# (yaml_section, yaml_key) -> AppConfig attribute name
_FIELD_MAP: dict[tuple[str, str], str] = {
    ("app", "data_dir"): "data_dir",
    ("app", "checkpoints_dir"): "checkpoints_dir",
    ("app", "logs_dir"): "logs_dir",
    ("capture", "fps"): "fps",
    ("capture", "monitor"): "monitor",
    ("capture", "region"): "region",
    ("capture", "image_width"): "image_width",
    ("capture", "image_height"): "image_height",
    ("capture", "color_mode"): "color_mode",
    ("dataset", "sequence_length"): "sequence_length",
    ("dataset", "stride"): "stride",
    ("dataset", "validation_split"): "validation_split",
    ("dataset", "test_split"): "test_split",
    ("model", "backbone"): "backbone",
    ("model", "pretrained"): "pretrained",
    ("model", "hidden_size"): "hidden_size",
    ("model", "num_layers"): "num_layers",
    ("model", "dropout"): "dropout",
    ("training", "batch_size"): "batch_size",
    ("training", "epochs"): "epochs",
    ("training", "learning_rate"): "learning_rate",
    ("training", "weight_decay"): "weight_decay",
    ("training", "mixed_precision"): "mixed_precision",
    ("training", "num_workers"): "num_workers",
    ("training", "patience"): "patience",
    ("training", "gradient_accumulation_steps"): "gradient_accumulation_steps",
    ("training", "seed"): "seed",
    ("inference", "fps"): "inference_fps",
    ("inference", "confidence_threshold"): "confidence_threshold",
    ("inference", "max_mouse_delta"): "max_mouse_delta",
    ("inference", "dry_run"): "dry_run",
    ("inference", "emergency_stop_key"): "emergency_stop_key",
    ("inference", "click_cooldown_ms"): "click_cooldown_ms",
    ("inference", "key_cooldown_ms"): "key_cooldown_ms",
    ("inference", "max_session_seconds"): "max_session_seconds",
    ("inference", "allowed_keys"): "allowed_keys",
}


def config_from_dict(raw: dict[str, Any]) -> AppConfig:
    """Build and validate an AppConfig from a parsed YAML mapping."""
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a mapping")
    cfg = AppConfig()
    for (section, key), attr in _FIELD_MAP.items():
        section_data = raw.get(section) or {}
        if not isinstance(section_data, dict):
            raise ValueError(f"Section '{section}' must be a mapping")
        if key in section_data and section_data[key] is not None:
            setattr(cfg, attr, section_data[key])
    cfg.loss_weights = {str(k): float(v) for k, v in (raw.get("loss_weights") or {}).items()}
    cfg.validate()
    return cfg


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from YAML.

    Args:
        path: YAML file path. Defaults to configs/default.yaml in the project.

    Returns:
        Validated AppConfig.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the YAML is malformed or values are invalid.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = config_from_dict(raw)
    LOGGER.info("Loaded configuration from %s", path)
    return cfg


def save_config(cfg: AppConfig, path: str | Path) -> None:
    """Validate and write configuration to a YAML file."""
    cfg.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)
    LOGGER.info("Saved configuration to %s", path)
