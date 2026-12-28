"""Tests for the input sender safety rules. SendInput is replaced by a recorder,
so these tests never send real input to the system."""

from __future__ import annotations

from app.control import sender as s


def _recorder(monkeypatch):
    calls: list = []
    monkeypatch.setattr(s, "send_inputs", lambda inputs: calls.append(len(inputs)))
    return calls


def test_disabled_sender_sends_nothing(monkeypatch) -> None:
    calls = _recorder(monkeypatch)
    snd = s.InputSender()
    snd.move_relative(10, 10)
    snd.click("left")
    snd.scroll(1)
    snd.set_keys({"w"})
    assert calls == []
    assert not snd.is_active()


def test_enabled_sender_sends_and_tracks_keys(monkeypatch) -> None:
    calls = _recorder(monkeypatch)
    snd = s.InputSender()
    snd.enable()
    snd.set_keys({"w", "shift"})
    snd.set_keys({"w"})  # shift released
    assert calls == [1, 1, 1]  # press w, press shift, release shift


def test_emergency_stop_releases_held_keys_and_blocks_input(monkeypatch) -> None:
    calls = _recorder(monkeypatch)
    snd = s.InputSender()
    snd.enable()
    snd.set_keys({"w", "a"})
    released = snd.emergency_stop()
    assert released == ["a", "w"]
    assert not snd.is_active()
    before = len(calls)
    snd.set_keys({"s"})
    snd.click("right")
    assert len(calls) == before  # nothing sent after stop


def test_enable_clears_emergency_stop(monkeypatch) -> None:
    _recorder(monkeypatch)
    snd = s.InputSender()
    snd.enable()
    snd.emergency_stop()
    snd.enable()
    assert snd.is_active()


def test_virtual_key_codes_cover_movement_keys() -> None:
    for name in ("w", "a", "s", "d", "shift", "space", "f9"):
        assert name in s.VK_CODES
    assert s.VK_CODES["w"] == ord("W")
