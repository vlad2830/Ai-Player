"""Tests for assigning input events to frames (labels)."""

from app.dataset.labels import build_frame_labels


def test_click_and_move_fall_into_the_right_interval() -> None:
    """Events between frame i and i+1 belong to frame i."""
    frames = [0.0, 1.0, 2.0]
    events = [
        {"timestamp": 0.5, "type": "mouse_move", "x": 1, "y": 1, "dx": 3, "dy": -2},
        {"timestamp": 1.2, "type": "mouse_down", "x": 1, "y": 1, "button": "left"},
    ]
    labels = build_frame_labels(frames, events, end_time=3.0)
    assert labels[0].mouse_moved and (labels[0].mouse_dx, labels[0].mouse_dy) == (3, -2)
    assert not labels[0].clicks["left"]
    assert labels[1].clicks["left"]
    assert not labels[2].mouse_moved


def test_held_keys_are_tracked_across_frames() -> None:
    """A key pressed before a frame and not released is in keys_held for that frame."""
    frames = [0.0, 1.0, 2.0]
    events = [
        {"timestamp": 0.2, "type": "key_down", "key": "w"},
        {"timestamp": 1.5, "type": "key_up", "key": "w"},
    ]
    labels = build_frame_labels(frames, events, end_time=3.0)
    assert labels[0].key_down == ("w",)
    assert labels[1].keys_held == ("w",)
    assert labels[2].keys_held == ()


def test_scroll_direction_is_sign_of_sum() -> None:
    """Scroll sums inside an interval; the label is only its sign."""
    frames = [0.0, 1.0]
    events = [
        {"timestamp": 0.1, "type": "mouse_scroll", "x": 0, "y": 0, "dx": 0, "dy": 1},
        {"timestamp": 0.2, "type": "mouse_scroll", "x": 0, "y": 0, "dx": 0, "dy": 2},
    ]
    labels = build_frame_labels(frames, events, end_time=2.0)
    assert labels[0].scroll == 1


def test_empty_frames_and_unsorted_timestamps() -> None:
    """No frames gives no labels; decreasing frame times are rejected."""
    import pytest

    assert build_frame_labels([], []) == []
    with pytest.raises(ValueError):
        build_frame_labels([1.0, 0.5], [])


def test_mouse_movement_is_summed_within_interval() -> None:
    """Two moves in one interval are summed, not replaced by the last one."""
    frames = [0.0, 1.0]
    events = [
        {"timestamp": 0.1, "type": "mouse_move", "x": 0, "y": 0, "dx": 3, "dy": -2},
        {"timestamp": 0.4, "type": "mouse_move", "x": 0, "y": 0, "dx": 4, "dy": 5},
    ]
    labels = build_frame_labels(frames, events, end_time=2.0)
    assert (labels[0].mouse_dx, labels[0].mouse_dy) == (7, 3)
    assert labels[0].mouse_moved
    assert not labels[1].mouse_moved
