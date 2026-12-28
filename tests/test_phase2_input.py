"""Phase 2 tests: input event recorder logic with fake pynput listeners.

The real pynput listeners are replaced, so no input is captured or sent.
"""

from __future__ import annotations

import pytest
from pynput import keyboard

from app.capture import input_events as ie


class FakeListener:
    """Stand-in for pynput listeners; never touches the real input system."""

    def __init__(self, **callbacks: object) -> None:
        self.callbacks = callbacks

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def join(self, timeout: float | None = None) -> None:
        pass


@pytest.fixture
def fake_listeners(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace pynput listeners for the duration of a test."""
    monkeypatch.setattr(ie.mouse, "Listener", lambda **kw: FakeListener(**kw))
    monkeypatch.setattr(ie.keyboard, "Listener", lambda **kw: FakeListener(**kw))


def test_key_name_normalisation() -> None:
    """Letters are lowercased; special keys use their pynput name."""
    assert ie.key_name(keyboard.KeyCode.from_char("W")) == "w"
    assert ie.key_name(keyboard.Key.space) == "space"
    assert ie.key_name(keyboard.Key.f9) == "f9"


def test_autorepeat_is_ignored_and_held_keys_released(fake_listeners: None) -> None:
    """Auto-repeat yields one key_down; stop() releases keys still held."""
    rec = ie.EventRecorder()
    rec.start(t0=0.0)
    rec._on_press(keyboard.KeyCode.from_char("w"))
    rec._on_press(keyboard.KeyCode.from_char("w"))  # auto-repeat, ignored
    rec._on_press(keyboard.Key.shift)
    rec._on_release(keyboard.KeyCode.from_char("w"))
    events = rec.stop()  # shift is still held -> must be released

    keys = [(e["type"], e["key"]) for e in events if "key" in e]
    assert keys == [("key_down", "w"), ("key_down", "shift"),
                    ("key_up", "w"), ("key_up", "shift")]


def test_stuck_mouse_button_released_on_stop(fake_listeners: None) -> None:
    """A button still down when recording stops gets a mouse_up event."""
    rec = ie.EventRecorder()
    rec.start(t0=0.0)
    rec._on_click(10, 20, ie.mouse.Button.left, True)
    events = rec.stop()
    assert events[-1]["type"] == "mouse_up"
    assert events[-1]["button"] == "left"


def test_release_without_press_is_ignored(fake_listeners: None) -> None:
    """A key released that was never pressed during recording is not stored."""
    rec = ie.EventRecorder()
    rec.start(t0=0.0)
    rec._on_release(keyboard.KeyCode.from_char("q"))
    assert rec.stop() == []


def test_mouse_move_computes_delta(fake_listeners: None) -> None:
    """dx/dy are the difference from the previous position."""
    rec = ie.EventRecorder()
    rec.start(t0=0.0)
    rec._on_move(100, 100)
    rec._on_move(104, 98)
    events = rec.stop()
    assert events[1]["dx"] == 4 and events[1]["dy"] == -2
