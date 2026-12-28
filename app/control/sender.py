"""Input injection for live control on Windows (SendInput via ctypes).

Only this module sends input to the system. Every call goes through
InputSender, which refuses to send when it is disabled or when an emergency
stop has been triggered. Keys are sent by virtual-key code, so they do not
depend on the keyboard layout.
"""

from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800

# Virtual-key codes for the key names used by the recorder (see key_name).
VK_CODES: dict[str, int] = {
    "shift": 0x10, "shift_l": 0xA0, "shift_r": 0xA1,
    "ctrl": 0x11, "ctrl_l": 0xA2, "ctrl_r": 0xA3,
    "alt": 0x12, "alt_l": 0xA4, "alt_r": 0xA5,
    "tab": 0x09, "enter": 0x0D, "esc": 0x1B, "space": 0x20, "backspace": 0x08,
}
for _c in "abcdefghijklmnopqrstuvwxyz0123456789":
    VK_CODES[_c] = ord(_c.upper())
for _i in range(1, 13):
    VK_CODES[f"f{_i}"] = 0x6F + _i


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t)]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


def send_inputs(inputs: list[_INPUT]) -> None:
    """Call SendInput for a batch of events. Raises OSError if not all were sent."""
    arr = (_INPUT * len(inputs))(*inputs)
    sent = ctypes.windll.user32.SendInput(len(inputs), arr, ctypes.sizeof(_INPUT))
    if sent != len(inputs):
        raise OSError(f"SendInput sent {sent} of {len(inputs)} events")


def key_event(vk: int, up: bool) -> _INPUT:
    """Build one keyboard event for a virtual-key code."""
    ki = _KEYBDINPUT(wVk=vk, wScan=0, dwFlags=KEYEVENTF_KEYUP if up else 0, time=0, dwExtraInfo=0)
    return _INPUT(type=INPUT_KEYBOARD, u=_INPUT_UNION(ki=ki))


def mouse_event(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> _INPUT:
    """Build one mouse event."""
    mi = _MOUSEINPUT(dx=dx, dy=dy, mouseData=data, dwFlags=flags, time=0, dwExtraInfo=0)
    return _INPUT(type=INPUT_MOUSE, u=_INPUT_UNION(mi=mi))



class InputSender:
    """Sends input only while enabled and not emergency-stopped."""

    def __init__(self) -> None:
        """Create a sender. It starts disabled."""
        self._enabled = False
        self._stopped = False
        self._lock = threading.Lock()
        self._held: set[str] = set()

    def enable(self) -> None:
        """Allow sending input. Clears a previous emergency stop."""
        with self._lock:
            self._enabled = True
            self._stopped = False

    def is_active(self) -> bool:
        """True when input may be sent right now."""
        with self._lock:
            return self._enabled and not self._stopped

    def emergency_stop(self) -> list[str]:
        """Disable input and release every key still held. Returns the released keys."""
        with self._lock:
            self._enabled = False
            self._stopped = True
            held = sorted(self._held)
            self._held.clear()
        for name in held:
            vk = VK_CODES.get(name)
            if vk is not None:
                send_inputs([key_event(vk, up=True)])
        return held

    def move_relative(self, dx: int, dy: int) -> None:
        """Move the cursor by (dx, dy) pixels."""
        if self.is_active() and (dx or dy):
            send_inputs([mouse_event(MOUSEEVENTF_MOVE, dx=int(dx), dy=int(dy))])

    def click(self, button: str) -> None:
        """Press and release a mouse button: left, right or middle."""
        if not self.is_active():
            return
        down, up = {
            "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
            "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
            "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
        }[button]
        send_inputs([mouse_event(down), mouse_event(up)])

    def scroll(self, direction: int) -> None:
        """Scroll one notch: +1 up, -1 down."""
        if self.is_active() and direction:
            send_inputs([mouse_event(MOUSEEVENTF_WHEEL, data=120 * direction)])

    def set_keys(self, wanted: set[str]) -> None:
        """Make the held keys equal to wanted: press new ones, release the rest."""
        if not self.is_active():
            return
        with self._lock:
            current = set(self._held)
        for name in sorted(wanted - current):
            vk = VK_CODES.get(name)
            if vk is not None:
                send_inputs([key_event(vk, up=False)])
                with self._lock:
                    self._held.add(name)
        for name in sorted(current - wanted):
            vk = VK_CODES.get(name)
            if vk is not None:
                send_inputs([key_event(vk, up=True)])
            with self._lock:
                self._held.discard(name)
