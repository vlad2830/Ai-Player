"""Build the dataset for a whole project: samples, split and a report.

Usage:
    report = build_project_dataset(demo_root, validation_split, test_split, seed)

The report is plain data (dict-friendly) so the GUI can show it and the
training code can use the split lists directly.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from app.dataset.builder import DemoReport, Sample, load_demo_samples
from app.dataset.cache import dataset_fingerprint, load_cache, save_cache
from app.dataset.splits import Split, split_recordings


@dataclass
class ProjectDataset:
    """All samples of a project, grouped by split, plus statistics."""

    samples: dict[str, list[Sample]] = field(default_factory=lambda: {"train": [], "validation": [], "test": []})
    split: Split = field(default_factory=Split)
    demo_reports: list[DemoReport] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        """Return counts per split and action statistics, for display."""
        out: dict[str, object] = {"splits": {}, "warnings": list(self.split.warnings)}
        for name, items in self.samples.items():
            actions: Counter[str] = Counter()
            for s in items:
                lb = s.label
                if lb.mouse_moved:
                    actions["mouse_move"] += 1
                for btn, pressed in lb.clicks.items():
                    if pressed:
                        actions[f"click_{btn}"] += 1
                if lb.scroll:
                    actions["scroll"] += 1
                if lb.key_down:
                    actions["key_press"] += 1
            out["splits"][name] = {
                "samples": len(items),
                "recordings": len({s.demo_id for s in items}),
                "actions": dict(actions),
            }
        out["frames_skipped"] = sum(r.frames_skipped for r in self.demo_reports)
        out["problems"] = [p for r in self.demo_reports for p in r.problems]
        return out


CACHE_FILENAME = "dataset_cache.pkl"


def build_project_dataset(
    demo_root: Path,
    validation_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
    use_cache: bool = True,
) -> ProjectDataset:
    """Load every recording under demo_root and split it by recording.

    Samples are cached in demo_root/dataset_cache.pkl. The cache is reused only
    when the recordings are unchanged (see app.dataset.cache).

    Args:
        demo_root: Folder with one subfolder per recording (the project folder).
        validation_split: Target fraction of recordings for validation.
        test_split: Target fraction of recordings for test.
        seed: Seed for the recording shuffle.
        use_cache: Set False to ignore and overwrite the cache.

    Returns:
        ProjectDataset with samples per split and per-recording reports.
    """
    root = Path(demo_root)
    demo_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "metadata.json").exists())
    fingerprint = dataset_fingerprint(demo_dirs)
    cache_path = root / CACHE_FILENAME

    cached = load_cache(cache_path, fingerprint) if use_cache else None
    per_demo: dict[str, list[Sample]] = {}
    reports: list[DemoReport] = []
    if cached is not None:
        for s in cached:
            per_demo.setdefault(s.demo_id, []).append(s)
        reports = [DemoReport(demo_id=d.name) for d in demo_dirs]
    else:
        all_samples: list[Sample] = []
        for demo_dir in demo_dirs:
            samples, report = load_demo_samples(demo_dir)
            reports.append(report)
            if samples:
                per_demo[demo_dir.name] = samples
                all_samples.extend(samples)
        if use_cache:
            save_cache(all_samples, fingerprint, cache_path)

    split = split_recordings(list(per_demo), validation_split, test_split, seed)
    dataset = ProjectDataset(split=split, demo_reports=reports)
    for name, ids in (("train", split.train), ("validation", split.validation), ("test", split.test)):
        for demo_id in ids:
            dataset.samples[name].extend(per_demo[demo_id])
    return dataset
