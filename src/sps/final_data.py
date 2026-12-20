"""Dataset adapters for the final, real-photo assignment.

Two layouts are supported deliberately:

* labelled development set (testA): each group has ``GT.jpg`` (the human's final
  pick) and numbered PNG alternatives.  The ground truth is a *positive
  example*, not another negative to be ranked;
* blind submission set (testB): numbered pictures only.

The loader never reads the testB submission template as data, never trains on
the numbered testA files as if they were top-ranked, and never includes
``GT.jpg`` among a group's alternatives.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .image_ops import IMAGE_EXTENSIONS


@dataclass(frozen=True)
class SeriesGroup:
    """One same-scene photo series on disk."""

    name: str
    directory: Path
    ground_truth: Path | None
    candidates: tuple[Path, ...]

    @property
    def is_labelled(self) -> bool:
        return self.ground_truth is not None

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(path.stem for path in self.candidates)


def _natural_key(path: Path) -> tuple[int, str]:
    """Order 01, 02, ... 10 numerically (and remain stable for other names)."""
    stem = path.stem
    try:
        return int(stem), stem
    except ValueError:
        return 10**9, stem


def _candidate_files(directory: Path) -> tuple[Path, ...]:
    files = [
        p for p in directory.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and p.name.lower() != "gt.jpg"
        and not p.name.startswith(".")
    ]
    return tuple(sorted(files, key=_natural_key))


def _group_dirs(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    return sorted(
        (p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: p.name,
    )


def load_labelled_groups(root: str | Path) -> list[SeriesGroup]:
    """Load testA-style groups: ``GT.jpg`` is the label for each group."""
    groups: list[SeriesGroup] = []
    for directory in _group_dirs(root):
        gt = directory / "GT.jpg"
        candidates = _candidate_files(directory)
        if not gt.is_file() or not candidates:
            continue
        groups.append(SeriesGroup(
            name=directory.name,
            directory=directory,
            ground_truth=gt,
            candidates=candidates,
        ))
    if not groups:
        raise ValueError(f"No labelled groups found under {root}")
    return groups


def load_blind_groups(root: str | Path) -> list[SeriesGroup]:
    """Load testB-style groups without inventing or reading any labels."""
    groups: list[SeriesGroup] = []
    for directory in _group_dirs(root):
        candidates = _candidate_files(directory)
        if not candidates:
            continue
        groups.append(SeriesGroup(
            name=directory.name,
            directory=directory,
            ground_truth=None,
            candidates=candidates,
        ))
    if not groups:
        # Convenience for the desktop GUI: a user may choose one concrete photo
        # group directory instead of its parent dataset directory.
        candidates = _candidate_files(Path(root))
        if candidates:
            groups.append(SeriesGroup(
                name=Path(root).resolve().name,
                directory=Path(root),
                ground_truth=None,
                candidates=candidates,
            ))
    if not groups:
        raise ValueError(f"No unlabelled groups found under {root}")
    return groups


def parse_ranking_csv(path: str | Path) -> dict[str, list[str]]:
    """Read a ``folder,ranking`` CSV (also used by the submission validator)."""
    import csv

    ranking: dict[str, list[str]] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["folder", "ranking"]:
            raise ValueError(
                f"Expected CSV columns ['folder', 'ranking'], got {reader.fieldnames}"
            )
        for row in reader:
            folder = (row.get("folder") or "").strip()
            raw = (row.get("ranking") or "").strip()
            if not folder:
                raise ValueError("CSV row has an empty folder")
            if folder in ranking:
                raise ValueError(f"Duplicate folder in CSV: {folder}")
            ids = [part.strip() for part in raw.split("|")] if raw else []
            ranking[folder] = ids
    return ranking


def validate_ranking_csv(
    path: str | Path,
    groups: Iterable[SeriesGroup],
) -> list[str]:
    """Return human-readable validation problems; an empty list means valid."""
    groups = list(groups)
    problems: list[str] = []
    try:
        ranking = parse_ranking_csv(path)
    except (OSError, ValueError) as exc:
        return [str(exc)]

    expected = {g.name for g in groups}
    got = set(ranking)
    if got != expected:
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        if missing:
            problems.append(f"Missing folders: {missing}")
        if extra:
            problems.append(f"Unexpected folders: {extra}")
    for group in groups:
        ids = ranking.get(group.name)
        if ids is None:
            continue
        wanted = list(group.candidate_ids)
        if len(ids) != len(wanted):
            problems.append(
                f"{group.name}: expected {len(wanted)} IDs, got {len(ids)}"
            )
        if len(set(ids)) != len(ids):
            problems.append(f"{group.name}: duplicate IDs")
        if set(ids) != set(wanted):
            problems.append(
                f"{group.name}: expected IDs {wanted}, got {ids}"
            )
    return problems
