"""Behavior-cloning policy: a small CNN that maps one frame to action outputs.

Output vector layout matches app.dataset.torch_data.target_names():
    [0:2]   mouse_dx, mouse_dy     regression (raw, no activation)
    [2:]    binary actions         logits (buttons, scroll, keys)
"""

from __future__ import annotations

import torch
from torch import nn


class FramePolicy(nn.Module):
    """Four stride-2 conv blocks followed by an MLP head.

    The encoder keeps spatial layout (flatten, not global average pooling),
    because where the cursor and HUD sit matters for the actions.
    """

    def __init__(self, n_outputs: int, input_size: tuple[int, int] = (128, 72), width: int = 32) -> None:
        """Args:
            n_outputs: Length of the target vector.
            input_size: (width, height) of the input frames.
            width: Channel count of the first conv block.
        """
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.encoder = nn.Sequential(
            block(3, width),
            block(width, 2 * width),
            block(2 * width, 4 * width),
            block(4 * width, 4 * width),
            nn.Flatten(),
        )
        with torch.no_grad():
            feat = self.encoder(torch.zeros(1, 3, input_size[1], input_size[0])).shape[1]
        self.head = nn.Sequential(
            nn.Linear(feat, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of frames (N, 3, H, W) in [0, 1] to raw outputs (N, n_outputs)."""
        return self.head(self.encoder(x))
