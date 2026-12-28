"""Live control loop: capture the screen, run the policy, send the predicted input.

Safety:
- Nothing is sent unless the sender is enabled (start is an explicit action).
- emergency_stop() (bound to F8 by the GUI) disables input and releases held keys.
- The loop checks the sender before every step, so a stop takes effect within one frame.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np
import torch

from app.capture.screen import ScreenGrabber
from app.control.sender import InputSender
from app.dataset.torch_data import MOVE_SCALE
from app.training.trainer import load_checkpoint

LOGGER = logging.getLogger(__name__)
MOVED_INDEX = 2
BUTTON_INDEX = {"left": 3, "right": 4, "middle": 5}
SCROLL_UP, SCROLL_DOWN = 6, 7
KEY_OFFSET = 8


def decode_action(row: torch.Tensor, key_vocab: list[str], threshold: float = 0.5):
    """Turn one raw output row into (dx, dy, moved, clicks, scroll, keys)."""
    probs = torch.sigmoid(row[MOVED_INDEX:]).tolist()

    def on(index: int) -> bool:
        return probs[index - MOVED_INDEX] > threshold

    dx = float(row[0]) * MOVE_SCALE
    dy = float(row[1]) * MOVE_SCALE
    clicks = [name for name, idx in BUTTON_INDEX.items() if on(idx)]
    up, down = on(SCROLL_UP), on(SCROLL_DOWN)
    scroll = 1 if up and not down else (-1 if down and not up else 0)
    keys = {k for j, k in enumerate(key_vocab) if on(KEY_OFFSET + j)}
    return dx, dy, on(MOVED_INDEX), clicks, scroll, keys


class LiveController:
    """Runs the policy in a background thread and sends its predictions."""

    def __init__(self, checkpoint: Path, sender: InputSender, region: dict | None,
                 monitor_index: int, fps: float = 5.0) -> None:
        """Create a controller. Nothing runs until start() is called."""
        self._checkpoint = Path(checkpoint)
        self._sender = sender
        self._region = region
        self._monitor = monitor_index
        self._period = 1.0 / fps
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.steps = 0

    def start(self) -> None:
        """Load the model, enable input and start the loop thread."""
        self._model, meta = load_checkpoint(self._checkpoint, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self._vocab = list(meta["key_vocab"])
        self._size = tuple(meta["config"]["image_size"])
        self._dev = next(self._model.parameters()).device
        self._sender.enable()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="live-control", daemon=True)
        self._thread.start()
        LOGGER.warning("Live control STARTED (checkpoint %s)", self._checkpoint)

    def stop(self) -> None:
        """Stop the loop and the sender. Safe to call more than once."""
        self._stop.set()
        released = self._sender.emergency_stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        LOGGER.warning("Live control STOPPED after %d steps; released keys: %s", self.steps, released)

    @property
    def running(self) -> bool:
        """True while the loop thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    def _loop(self) -> None:
        import cv2
        grabber = ScreenGrabber(self._monitor, self._region)
        try:
            while not self._stop.is_set() and self._sender.is_active():
                started = time.perf_counter()
                frame = grabber.grab_bgr()
                img = cv2.resize(frame, self._size, interpolation=cv2.INTER_AREA)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                x = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(self._dev)
                with torch.no_grad():
                    row = self._model(x)[0].cpu()
                dx, dy, moved, clicks, scroll, keys = decode_action(row, self._vocab)
                if self._sender.is_active():
                    if moved:
                        self._sender.move_relative(round(dx), round(dy))
                    for btn in clicks:
                        self._sender.click(btn)
                    self._sender.scroll(scroll)
                    self._sender.set_keys(keys)
                self.steps += 1
                time.sleep(max(0.0, self._period - (time.perf_counter() - started)))
        except Exception:
            LOGGER.exception("Live control loop failed; stopping input")
            self._sender.emergency_stop()
        finally:
            grabber.close()
            # emergency_stop releases held keys even when the sender is already stopped.
            self._sender.emergency_stop()
