"""Input event recording with pynput (listen-only, never blocks or suppresses input).

Events are stamped with time.perf_counter() relative to the recording start,
so timestamps are monotonic. Listeners are passive: they observe the system
input, they do not send or suppress anything.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from pynput import keyboard, mouse

LOGGER = logging.getLogger(__name__)

# Hotkeys that control the recorder itself; they are still delivered to other apps.
CONTROL_KEYS = frozenset({"f8", "f9", "f10"})


def key_name(key: Any) -> str:
    """Return a stable lowercase name for a pynput key (e.g. 'w', 'shift', 'f9')."""
    if isinstance(key, keyboard.KeyCode):
        # Letters and digits: use the virtual key code so the name does not
        # depend on the active keyboard layout (e.g. Cyrillic 'ц' is the 'W' key).
        if key.vk is not None and (0x30 <= key.vk <= 0x39 or 0x41 <= key.vk <= 0x5A):
            return chr(key.vk).lower()
        if key.char is not None and key.char.isascii() and key.char.isprintable():
            return key.char.lower()
        if key.vk is not None:
            return f"vk{key.vk}"
        return "unknown"
    if isinstance(key, keyboard.Key):
        return key.name
    return "unknown"


class EventRecorder:
    """Records mouse and keyboard events into an in-memory list.

    Auto-repeat key_down events while a key is held are ignored: only the first
    key_down is stored, and the matching key_up closes it.
    """

    def __init__(self, on_event: Callable[[dict[str, Any]], None] | None = None) -> None:
        """Create a recorder.

        Args:
            on_event: Optional callback invoked for every stored event
                (the GUI uses it to update the event counter).
        """
        self._on_event = on_event
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._t0: float | None = None
        self._pressed_keys: set[str] = set()
        self._pressed_buttons: set[str] = set()
        self._last_pos: tuple[int, int] | None = None
        self._mouse_listener: mouse.Listener | None = None
        self._keyboard_listener: keyboard.Listener | None = None

    def start(self, t0: float | None = None) -> None:
        """Start listening. t0 is the perf_counter() value of the demo start."""
        self._t0 = t0 if t0 is not None else time.perf_counter()
        self._mouse_listener = mouse.Listener(
            on_move=self._on_move,
            on_click=self._on_click,
            on_scroll=self._on_scroll,
        )
        self._keyboard_listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._mouse_listener.start()
        self._keyboard_listener.start()
        LOGGER.info("Input recording started")

    def stop(self) -> list[dict[str, Any]]:
        """Release any held keys/buttons, stop listeners and return all events."""
        self.release_all()
        for listener in (self._mouse_listener, self._keyboard_listener):
            if listener is not None:
                listener.stop()
        for listener in (self._mouse_listener, self._keyboard_listener):
            if listener is not None:
                listener.join(timeout=2.0)
        self._mouse_listener = None
        self._keyboard_listener = None
        LOGGER.info("Input recording stopped: %d events", self.count)
        return self.events

    @property
    def events(self) -> list[dict[str, Any]]:
        """Copy of recorded events (thread-safe)."""
        with self._lock:
            return list(self._events)

    @property
    def count(self) -> int:
        """Number of events recorded so far."""
        with self._lock:
            return len(self._events)

    def _now(self) -> float:
        """Seconds since recording start (monotonic)."""
        if self._t0 is None:
            return 0.0
        return round(time.perf_counter() - self._t0, 6)

    def _store(self, event: dict[str, Any]) -> None:
        """Append an event and notify the callback."""
        with self._lock:
            self._events.append(event)
        if self._on_event is not None:
            self._on_event(event)

    def _on_move(self, x: int, y: int) -> None:
        dx = dy = 0
        if self._last_pos is not None:
            dx = x - self._last_pos[0]
            dy = y - self._last_pos[1]
        self._last_pos = (x, y)
        self._store({"timestamp": self._now(), "type": "mouse_move",
                     "x": x, "y": y, "dx": dx, "dy": dy})

    def _on_press(self, key: Any) -> None:
        name = key_name(key)
        if name in CONTROL_KEYS:
            return  # recorder hotkeys are not part of the demonstration
        if name in self._pressed_keys:
            return  # auto-repeat while the key is held
        self._pressed_keys.add(name)
        self._store({"timestamp": self._now(), "type": "key_down", "key": name})

    def _on_release(self, key: Any) -> None:
        name = key_name(key)
        if name in CONTROL_KEYS or name not in self._pressed_keys:
            return  # control hotkeys excluded; releases without a press are ignored
        self._pressed_keys.discard(name)
        self._store({"timestamp": self._now(), "type": "key_up", "key": name})

    def release_all(self) -> None:
        """Emit key_up / mouse_up for everything still held and clear the state.

        Called on stop so a recording never ends with a stuck key or button.
        """
        now = self._now()
        for name in sorted(self._pressed_keys):
            self._store({"timestamp": now, "type": "key_up", "key": name})
        for name in sorted(self._pressed_buttons):
            x, y = self._last_pos or (0, 0)
            self._store({"timestamp": now, "type": "mouse_up", "x": x, "y": y, "button": name})
        self._pressed_keys.clear()
        self._pressed_buttons.clear()

    def _on_click(self, x: int, y: int, button: mouse.Button, pressed: bool) -> None:
        name = button.name
        if pressed:
            self._pressed_buttons.add(name)
        else:
            self._pressed_buttons.discard(name)
        self._store({"timestamp": self._now(),
                     "type": "mouse_down" if pressed else "mouse_up",
                     "x": x, "y": y, "button": name})

    def _on_scroll(self, x: int, y: int, dx: int, dy: int) -> None:
        self._store({"timestamp": self._now(), "type": "mouse_scroll",
                     "x": x, "y": y, "dx": dx, "dy": dy})
