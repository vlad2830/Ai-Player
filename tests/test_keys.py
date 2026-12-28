"""Tests for key name normalisation across keyboard layouts."""

from pynput import keyboard

from app.capture.input_events import key_name


def test_layout_independent_letter_name() -> None:
    """A Cyrillic character produced by the W key is still named 'w'."""
    assert key_name(keyboard.KeyCode(vk=0x57, char="ц")) == "w"


def test_digit_name_from_vk() -> None:
    """Digit keys are named by their virtual code."""
    assert key_name(keyboard.KeyCode(vk=0x31, char="!")) == "1"


def test_ascii_char_fallback() -> None:
    """Keys without a virtual code use their ASCII character."""
    assert key_name(keyboard.KeyCode.from_char("-")) == "-"


def test_non_ascii_without_vk_falls_back_to_unknown() -> None:
    """A non-ASCII character with no virtual code is not stored as text."""
    assert key_name(keyboard.KeyCode.from_char("ї")) == "unknown"
