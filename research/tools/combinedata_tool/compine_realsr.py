"""Combine RealSR (ICCV2019 / V2 / V3) HR-LR pairs strictly filtered by scale.

Defaults to ``--scales 4`` so x3 pairs are never mixed into x4 training/eval sets,
and preserves original Train vs. Test split boundaries to avoid data leakage.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import random
import re
import shutil
from typing import Sequence


LOGGER = logging.getLogger(__name__)

_HR_STEM_PATTERN = re.compile(r"_HR(?:\d+)?$", re.IGNORECASE)
_BRANDS: tuple[str, ...] = ("Canon", "Nikon")


@dataclass(frozen=True, slots=True)
class RealSRPair:
    """Single paired RealSR HR/LR sample with normalized destination filenames."""

    hr_src: Path
    lr_src: Path
    hr_name: str
    lr_name: str
    scale: int
    split: str


def _resolve_optional_dirs(
    data_root: Path,
    explicit_dirs: Sequence[Path] | None,
) -> list[tuple[str, Path]]:
    if explicit_dirs:
        return [(p.name, p) for p in explicit_dirs]

    candidates = [
        ("ICCV_", data_root / "RealSR_ICCV2019"),
        ("ICCV_", data_root / "RealSR (ICCV2019)"),
        ("V2_", data_root / "RealSR(V2)"),
        ("V2_", data_root / "RealSR_V2"),
        ("V3_", data_root / "RealSR(V3)"),
        ("V3_", data_root / "RealSR_V3"),
    ]
    seen: set[Path] = set()
    found: list[tuple[str, Path]] = []
    for prefix, path in candidates:
        resolved = path.resolve()
        if path.is_dir() and resolved not in seen:
            seen.add(resolved)
            found.append((prefix, path))
    return found


def collect_pairs(
    base_dir: Path,
    scales: Sequence[int],
    *,
    dataset_prefix: str = "",
) -> tuple[list[RealSRPair], list[RealSRPair]]:
    """Collect matched HR/LR pairs for requested scales only."""
    train_pairs: list[RealSRPair] = []
    test_pairs: list[RealSRPair] = []

    for brand in _BRANDS:
        for orig_split in ("Train", "Test"):
            for scale in scales:
                folder = base_dir / brand / orig_split / str(scale)
                if not folder.is_dir():
                    LOGGER.debug("Missing folder %s, skipping.", folder)
                    continue

                files_by_name = {p.name: p for p in folder.iterdir() if p.is_file()}
                hr_files = sorted(
                    p for name, p in files_by_name.items() if "HR" in Path(name).stem.upper()
                )
                for hr_path in hr_files:
                    base_stem = _HR_STEM_PATTERN.sub("", hr_path.stem)
                    lr_candidates = (
                        f"{base_stem}_LR{scale}.png",
                        f"{base_stem}_LR{scale}{hr_path.suffix}",
                        f"{base_stem}_LR.png",
                    )
                    lr_path = next(
                        (files_by_name[name] for name in lr_candidates if name in files_by_name),
                        None,
                    )
                    if lr_path is None:
                        LOGGER.warning("Missing LR pair for %s (scale=%d).", hr_path, scale)
                        continue

                    stem_out = f"{dataset_prefix}{brand}_{orig_split}_x{scale}_{base_stem}"
                    pair = RealSRPair(
                        hr_src=hr_path,
                        lr_src=lr_path,
                        hr_name=f"{stem_out}{hr_path.suffix.lower()}",
                        lr_name=f"{stem_out}{lr_path.suffix.lower()}",
                        scale=scale,
                        split=orig_split.lower(),
                    )
                    if orig_split == "Train":
                        train_pairs.append(pair)
                    else:
                        test_pairs.append(pair)

    return train_pairs, test_pairs


def split_train_val(
    train_pairs: Sequence[RealSRPair],
    val_ratio: float,
    seed: int,
) -> tuple[list[RealSRPair], list[RealSRPair]]:
    """Deterministically split Train pairs into train and val without touching Test."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}.")
    items = list(train_pairs)
    random.Random(seed).shuffle(items)
    val_count = int(round(len(items) * val_ratio)) if len(items) > 1 and val_ratio > 0 else 0
    return items[val_count:], items[:val_count]


def copy_pairs(
    pairs: Sequence[RealSRPair],
    output_dir: Path,
    split_name: str,
    *,
    dry_run: bool = False,
    overwrite: bool = False,
) -> tuple[int, int]:
    """Copy paired HR/LR files non-destructively into ``split_name/{HR, LR_x<scale>}``."""
    added = 0
    skipped = 0
    for pair in pairs:
        hr_dst = output_dir / split_name / "HR" / pair.hr_name
        lr_dst = output_dir / split_name / f"LR_x{pair.scale}" / pair.lr_name
        if (hr_dst.exists() or lr_dst.exists()) and not overwrite:
            skipped += 1
            continue
        if not dry_run:
            hr_dst.parent.mkdir(parents=True, exist_ok=True)
            lr_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pair.hr_src, hr_dst)
            shutil.copy2(pair.lr_src, lr_dst)
        added += 1
    return added, skipped


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    parser = argparse.ArgumentParser(description="Combine RealSR datasets cleanly by scale.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=data_root,
        help="Root directory containing RealSR_* folders (default: ${DATA_ROOT})",
    )
    parser.add_argument(
        "--source-dirs",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit RealSR dataset directories",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=data_root / "RealSR_x4",
        help="Output directory (default: ${DATA_ROOT}/RealSR_x4)",
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=[4],
        help="Scales to include (default: [4]; never mixes x3 into x4)",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation ratio from Train")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    parser.add_argument("--dry-run", action="store_true", help="Plan copies without writing files")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)

    source_dirs = _resolve_optional_dirs(args.data_root, args.source_dirs)
    if not source_dirs:
        raise FileNotFoundError(
            f"No RealSR source directories found under {args.data_root}. Pass --source-dirs explicitly."
        )

    all_train: list[RealSRPair] = []
    all_test: list[RealSRPair] = []
    for prefix, src_dir in source_dirs:
        tr, te = collect_pairs(src_dir, args.scales, dataset_prefix=prefix)
        LOGGER.info("Collected %d train and %d test pairs from %s", len(tr), len(te), src_dir)
        all_train.extend(tr)
        all_test.extend(te)

    if not all_train and not all_test:
        raise ValueError(f"No matching RealSR pairs found for scales={args.scales}.")

    train_pairs, val_pairs = split_train_val(all_train, args.val_ratio, args.seed)
    LOGGER.info(
        "Split summary (scales=%s): train=%d, val=%d, test=%d",
        args.scales,
        len(train_pairs),
        len(val_pairs),
        len(all_test),
    )

    for split_name, subset in (("train", train_pairs), ("val", val_pairs), ("test", all_test)):
        added, skipped = copy_pairs(
            subset,
            args.output_dir,
            split_name,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
        LOGGER.info("%s: added=%d, skipped=%d (dry_run=%s)", split_name, added, skipped, args.dry_run)


if __name__ == "__main__":
    main()
