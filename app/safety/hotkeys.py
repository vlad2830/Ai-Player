"""Global hotkeys for controlling recording and playback.

The listener is passive: it observes key presses and calls callbacks. It
never suppresses or re-sends keys, so the user keeps normal control of the
computer. Callbacks must be quick; heavy work belongs in other threads.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from pynput import keyboard

from app.capture.input_events import key_name

LOGGER = logging.getLogger(__name__)


class HotkeyController:
    """Calls a callback when a bound key is pressed (listen-only)."""

    def __init__(self, bindings: dict[str, Callable[[], None]]) -> None:
        """Create a controller.

        Args:
            bindings: Mapping of key name (e.g. "f9", "f10", "f8") to callback.
        """
        self._bindings = {name.lower(): cb for name, cb in bindings.items()}
        self._listener: keyboard.Listener | None = None

    def start(self) -> None:
        """Start listening for the bound keys in a background thread."""
        if self._listener is not None:
            return
        self._listener = keyboard.Listener(on_press=self._on_press)
        self._listener.start()
        LOGGER.info("Hotkeys active: %s", ", ".join(sorted(self._bindings)))

    def stop(self) -> None:
        """Stop the listener. Safe to call more than once."""
        if self._listener is not None:
            self._listener.stop()
            self._listener.join(timeout=2.0)
            self._listener = None

    def _on_press(self, key: object) -> None:
        """Dispatch a key press to its callback; errors are logged, not raised."""
        callback = self._bindings.get(key_name(key))
        if callback is None:
            return
        try:
            callback()
        except Exception:
            LOGGER.exception("Hotkey callback failed")
