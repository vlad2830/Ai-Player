"""Tests for splitting recordings into train / validation / test."""

import pytest

from app.dataset.splits import split_recordings


def _all(s):
    return set(s.train) | set(s.validation) | set(s.test)


def test_splits_do_not_overlap_and_cover_everything() -> None:
    """Each recording lands in exactly one split."""
    ids = [f"d{i}" for i in range(20)]
    s = split_recordings(ids, 0.15, 0.15, seed=1)
    assert _all(s) == set(ids)
    assert not (set(s.train) & set(s.validation))
    assert not (set(s.train) & set(s.test))
    assert not (set(s.validation) & set(s.test))


def test_train_is_never_empty() -> None:
    """Even with three recordings, training keeps at least one recording."""
    s = split_recordings(["a", "b", "c"], 0.5, 0.5, seed=3)
    assert len(s.train) >= 1
    assert _all(s) == {"a", "b", "c"}


def test_three_recordings_give_one_per_split_when_possible() -> None:
    """Three recordings: one each for train, validation and test."""
    s = split_recordings(["a", "b", "c"], 0.15, 0.15, seed=0)
    assert len(s.train) == 1 and len(s.validation) == 1 and len(s.test) == 1


def test_few_recordings_warn_and_skip_validation() -> None:
    """One or two recordings: all go to train with a warning."""
    s = split_recordings(["only"], 0.15, 0.15)
    assert s.train == ["only"] and s.validation == [] and s.test == []
    assert any("validation" in w for w in s.warnings)


def test_split_is_reproducible() -> None:
    """The same seed gives the same split."""
    ids = [f"d{i}" for i in range(9)]
    assert split_recordings(ids, seed=7).train == split_recordings(ids, seed=7).train


def test_duplicate_ids_rejected() -> None:
    """Duplicate recording ids are an error."""
    with pytest.raises(ValueError):
        split_recordings(["a", "a"])
