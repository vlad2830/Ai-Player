"""Build per-frame action labels from recorded input events.

For each frame i with timestamp t_i, the actions are the events with
t_i <= t < t_{i+1} (the last frame uses the demonstration duration as its end).

Label layout (one row per frame):
    mouse_dx, mouse_dy    last mouse movement delta in the interval (after thinning)
    mouse_moved           1.0 if at least one mouse_move happened in the interval
    left_click, right_click, middle_click   1.0 if the button was pressed in the interval
    scroll                sign of the summed scroll dy in the interval (-1, 0, +1)
    key_down              sorted tuple of keys pressed in the interval
    keys_held             sorted tuple of keys held at the start of the interval
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

BUTTONS = ("left", "right", "middle")


@dataclass
class FrameLabel:
    """Actions that happened in the interval starting at one frame."""

    timestamp: float
    mouse_dx: int = 0
    mouse_dy: int = 0
    mouse_moved: bool = False
    clicks: dict[str, bool] = field(default_factory=lambda: {b: False for b in BUTTONS})
    scroll: int = 0
    key_down: tuple[str, ...] = ()
    keys_held: tuple[str, ...] = ()


def _sorted_events(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return events sorted by timestamp (stable)."""
    return sorted(events, key=lambda e: float(e["timestamp"]))


def build_frame_labels(
    frame_timestamps: Sequence[float],
    events: Sequence[dict[str, Any]],
    end_time: float | None = None,
) -> list[FrameLabel]:
    """Assign input events to frames.

    Args:
        frame_timestamps: Monotonic timestamps of frames, ascending.
        events: Input events with a "timestamp" field.
        end_time: End of the last frame's interval. Defaults to the last event
            time or the last frame time, whichever is later.

    Returns:
        One FrameLabel per frame, in the same order as frame_timestamps.
    """
    if not frame_timestamps:
        return []
    ts = [float(t) for t in frame_timestamps]
    if any(b < a for a, b in zip(ts, ts[1:])):
        raise ValueError("frame timestamps must be non-decreasing")

    ordered = _sorted_events(events)
    if end_time is None:
        last_event = float(ordered[-1]["timestamp"]) if ordered else ts[-1]
        end_time = max(last_event, ts[-1])

    labels = [FrameLabel(timestamp=t) for t in ts]
    # Keys held at the start of each interval, tracked while walking events in order.
    held: set[str] = set()
    ev_idx = 0
    n_events = len(ordered)

    for i, t_start in enumerate(ts):
        t_end = ts[i + 1] if i + 1 < len(ts) else end_time
        label = labels[i]
        # Advance state over events before this interval (update held keys).
        while ev_idx < n_events and float(ordered[ev_idx]["timestamp"]) < t_start:
            _apply_state(ordered[ev_idx], held)
            ev_idx += 1
        label.keys_held = tuple(sorted(held))

        pressed: set[str] = set()
        scroll_sum = 0
        move_dx = move_dy = 0
        any_move = False
        j = ev_idx
        while j < n_events and float(ordered[j]["timestamp"]) < t_end:
            ev = ordered[j]
            kind = ev.get("type")
            if kind == "mouse_move":
                label.mouse_moved = True
                any_move = True
                move_dx += int(ev.get("dx", 0))
                move_dy += int(ev.get("dy", 0))
            elif kind == "mouse_down":
                btn = str(ev.get("button", ""))
                if btn in BUTTONS:
                    label.clicks[btn] = True
            elif kind == "mouse_scroll":
                scroll_sum += int(ev.get("dy", 0))
            elif kind == "key_down":
                pressed.add(str(ev.get("key", "")))
            j += 1
        if any_move:
            label.mouse_dx, label.mouse_dy = move_dx, move_dy
        label.scroll = (scroll_sum > 0) - (scroll_sum < 0)
        label.key_down = tuple(sorted(pressed))
        # Advance the shared cursor past this interval and update held keys.
        while ev_idx < j:
            _apply_state(ordered[ev_idx], held)
            ev_idx += 1
    return labels


def _apply_state(ev: dict[str, Any], held: set[str]) -> None:
    """Update the set of held keys for one event."""
    kind = ev.get("type")
    if kind == "key_down":
        held.add(str(ev.get("key", "")))
    elif kind == "key_up":
        held.discard(str(ev.get("key", "")))
