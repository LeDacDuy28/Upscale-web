"""Synchronize paired HR and LR directories by removing unmatched orphan LR files.

Fixes the historical bug where ``unmatched_hr`` was deleted instead of ``unmatched_lr``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
from typing import Sequence


LOGGER = logging.getLogger(__name__)

_TAG_SUFFIX_PATTERN = re.compile(r"(?:_HR\d*|_LR(?:_?x?\d+)?|_x\d+)$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class SyncResult:
    """Summary of HR/LR stem matching for one dataset split."""

    matched_pairs: tuple[tuple[Path, Path], ...]
    unmatched_hr: tuple[Path, ...]
    unmatched_lr: tuple[Path, ...]


def normalize_pair_stem(filename: str) -> str:
    """Extract canonical pair stem by stripping trailing HR/LR/scale suffixes."""
    stem = Path(filename).stem
    return _TAG_SUFFIX_PATTERN.sub("", stem)


def find_unmatched_pairs(hr_dir: Path, lr_dir: Path) -> SyncResult:
    """Compare files in ``hr_dir`` and ``lr_dir`` by canonical stem."""
    hr_files = sorted(p for p in hr_dir.iterdir() if p.is_file()) if hr_dir.is_dir() else []
    lr_files = sorted(p for p in lr_dir.iterdir() if p.is_file()) if lr_dir.is_dir() else []

    lr_by_stem: dict[str, list[Path]] = {}
    for lr_path in lr_files:
        lr_by_stem.setdefault(normalize_pair_stem(lr_path.name), []).append(lr_path)

    matched: list[tuple[Path, Path]] = []
    unmatched_hr: list[Path] = []
    matched_lr_paths: set[Path] = set()

    for hr_path in hr_files:
        stem = normalize_pair_stem(hr_path.name)
        candidates = lr_by_stem.get(stem, [])
        if candidates:
            lr_match = candidates[0]
            matched.append((hr_path, lr_match))
            matched_lr_paths.add(lr_match)
        else:
            unmatched_hr.append(hr_path)

    unmatched_lr = [lr_path for lr_path in lr_files if lr_path not in matched_lr_paths]
    return SyncResult(
        matched_pairs=tuple(matched),
        unmatched_hr=tuple(unmatched_hr),
        unmatched_lr=tuple(unmatched_lr),
    )


def sync_split(
    hr_dir: Path,
    lr_dir: Path,
    *,
    dry_run: bool = False,
) -> SyncResult:
    """Delete orphan ``unmatched_lr`` files while preserving all HR images."""
    result = find_unmatched_pairs(hr_dir, lr_dir)
    for lr_path in result.unmatched_lr:
        if dry_run:
            LOGGER.info("[dry-run] Would delete unmatched LR: %s", lr_path)
        else:
            lr_path.unlink(missing_ok=True)
            LOGGER.info("Deleted unmatched LR: %s", lr_path)

    if result.unmatched_hr:
        LOGGER.warning(
            "Found %d HR files without LR in %s (kept intact): %s",
            len(result.unmatched_hr),
            hr_dir,
            [p.name for p in result.unmatched_hr[:5]],
        )
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    parser = argparse.ArgumentParser(description="Remove orphan LR files without matching HR.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=data_root / "dataset",
        help="Root dataset directory containing split folders (default: ${DATA_ROOT}/dataset)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Splits to synchronize (default: train val test)",
    )
    parser.add_argument("--hr-subdir", type=str, default="HR", help="HR subfolder name")
    parser.add_argument("--lr-subdir", type=str, default="LR_x4", help="LR subfolder name")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report unmatched LR files without deleting them",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)

    for split in args.splits:
        hr_dir = args.dataset_dir / split / args.hr_subdir
        lr_dir = args.dataset_dir / split / args.lr_subdir
        if not hr_dir.is_dir() or not lr_dir.is_dir():
            LOGGER.warning("Skipping %s (missing %s or %s).", split, hr_dir, lr_dir)
            continue
        res = sync_split(hr_dir, lr_dir, dry_run=args.dry_run)
        LOGGER.info(
            "%s: matched=%d, unmatched_hr=%d, unmatched_lr=%d (dry_run=%s)",
            split,
            len(res.matched_pairs),
            len(res.unmatched_hr),
            len(res.unmatched_lr),
            args.dry_run,
        )


if __name__ == "__main__":
    main()
