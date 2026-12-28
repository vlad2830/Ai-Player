"""Split demonstrations into train / validation / test by whole recording.

Splitting by recording (not by frame) prevents leakage: frames of one
recording are highly correlated, so they must stay in the same split.

With very few recordings the split is best-effort: every split gets at least
one recording when there are three or more, and a warning is returned when
there are fewer, so the caller can tell the user that validation is weak.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Split:
    """Recording ids assigned to each split, plus warnings."""

    train: list[str] = field(default_factory=list)
    validation: list[str] = field(default_factory=list)
    test: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def split_recordings(
    demo_ids: list[str],
    validation_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
) -> Split:
    """Assign whole recordings to train, validation and test.

    Args:
        demo_ids: Ids of the recordings to split (order does not matter).
        validation_split: Target fraction of recordings for validation.
        test_split: Target fraction of recordings for test.
        seed: Seed for a reproducible shuffle.

    Returns:
        Split with the id lists and any warnings.
    """
    if len(set(demo_ids)) != len(demo_ids):
        raise ValueError("demonstration ids must be unique")
    result = Split()
    n = len(demo_ids)
    if n == 0:
        result.warnings.append("no recordings to split")
        return result

    ids = list(demo_ids)
    random.Random(seed).shuffle(ids)

    if n < 3:
        # Too few recordings: everything goes to train, validation is not possible.
        result.train = ids
        result.warnings.append(
            f"only {n} recording(s): validation and test sets are empty; "
            "add at least 3 recordings for a meaningful evaluation"
        )
        return result

    n_val = max(1, round(n * validation_split))
    n_test = max(1, round(n * test_split))
    # Always keep at least one recording for training.
    while n_val + n_test > n - 1:
        if n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break

    result.test = ids[:n_test]
    result.validation = ids[n_test:n_test + n_val]
    result.train = ids[n_test + n_val:]
    if n < 10:
        result.warnings.append(
            f"only {n} recordings: validation metrics will be noisy; record more demonstrations"
        )
    return result
