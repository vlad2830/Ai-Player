"""PyTorch Dataset and DataLoader over the project samples.

Each item is (image, target):
    image   float32 tensor (3, H, W), RGB, values in [0, 1]
    target  float32 vector, layout given by target_names(key_vocab)

Mouse deltas are divided by MOVE_SCALE and clipped to [-1, 1].
Keys are a multi-hot vector over key_vocab (keys pressed in the interval).
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from app.dataset.builder import Sample
from app.dataset.labels import FrameLabel

MOVE_SCALE = 100.0
BASE_TARGETS = (
    "mouse_dx",
    "mouse_dy",
    "mouse_moved",
    "click_left",
    "click_right",
    "click_middle",
    "scroll_up",
    "scroll_down",
)


def build_key_vocab(samples: Sequence[Sample]) -> list[str]:
    """Return the sorted set of keys pressed in any sample."""
    keys: set[str] = set()
    for s in samples:
        keys.update(s.label.key_down)
    return sorted(keys)


def target_names(key_vocab: Sequence[str]) -> list[str]:
    """Names of the target vector entries, in order."""
    return list(BASE_TARGETS) + [f"key:{k}" for k in key_vocab]


def make_target(label: FrameLabel, key_index: dict[str, int], n_keys: int) -> np.ndarray:
    """Convert one FrameLabel into the target vector."""
    out = np.zeros(len(BASE_TARGETS) + n_keys, dtype=np.float32)
    out[0] = np.clip(label.mouse_dx / MOVE_SCALE, -1.0, 1.0)
    out[1] = np.clip(label.mouse_dy / MOVE_SCALE, -1.0, 1.0)
    out[2] = 1.0 if label.mouse_moved else 0.0
    out[3] = 1.0 if label.clicks.get("left") else 0.0
    out[4] = 1.0 if label.clicks.get("right") else 0.0
    out[5] = 1.0 if label.clicks.get("middle") else 0.0
    out[6] = 1.0 if label.scroll > 0 else 0.0
    out[7] = 1.0 if label.scroll < 0 else 0.0
    for k in label.key_down:
        idx = key_index.get(k)
        if idx is not None:
            out[len(BASE_TARGETS) + idx] = 1.0
    return out


class DemoFrameDataset(Dataset):
    """Frames from the recordings, resized and paired with action targets."""

    def __init__(
        self,
        samples: Sequence[Sample],
        key_vocab: Sequence[str],
        image_size: tuple[int, int] = (128, 72),
    ) -> None:
        """Args:
            samples: Samples to serve, in order.
            key_vocab: Keys that get their own target entry. Keys outside it are ignored.
            image_size: (width, height) the frame is resized to.
        """
        self.samples = list(samples)
        self.key_vocab = list(key_vocab)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self._key_index = {k: i for i, k in enumerate(self.key_vocab)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        img = cv2.imread(str(s.frame_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"cannot decode frame: {s.frame_path}")
        img = cv2.resize(img, self.image_size, interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
        y = torch.from_numpy(make_target(s.label, self._key_index, len(self.key_vocab)))
        return x, y


def make_loader(
    samples: Sequence[Sample],
    key_vocab: Sequence[str],
    image_size: tuple[int, int] = (128, 72),
    batch_size: int = 32,
    shuffle: bool = False,
    seed: int = 0,
) -> DataLoader:
    """DataLoader over the samples. Uses pinned memory when CUDA is present."""
    dataset = DemoFrameDataset(samples, key_vocab, image_size)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
