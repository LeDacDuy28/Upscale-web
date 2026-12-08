"""Prepare Unsplash HR images cleanly without mixing x2/x4/x6 LR scales.

Defaults to ``--hr-only`` so clean high-resolution images (>= min_size px on both axes)
are collected into ``{train,val,test}/HR`` for synthetic degradation via ``generator.py``.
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

_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
_UNSPLASH_LR_SCALE_PATTERN = re.compile(r"^(?P<stem>.+)_(?P<scale>[246])$")


@dataclass(frozen=True, slots=True)
class UnsplashItem:
    """Validated Unsplash HR (and optional matched single-scale LR) entry."""

    hr_src: Path
    lr_src: Path | None
    out_stem: str
    width: int
    height: int


def _read_image_size(path: Path) -> tuple[int, int] | None:
    """Read (width, height) using Pillow or OpenCV without loading full decoded pixels."""
    try:
        from PIL import Image

        with Image.open(path) as img:
            return img.size
    except ModuleNotFoundError:
        import cv2

        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            return None
        return (int(arr.shape[1]), int(arr.shape[0]))
    except Exception as exc:
        LOGGER.warning("Skipping unreadable image %s: %s", path, exc)
        return None


def collect_unsplash_items(
    input_dir: Path,
    *,
    hr_only: bool = True,
    scale: int = 4,
    min_size: int = 480,
) -> tuple[list[UnsplashItem], int]:
    """Collect valid Unsplash HR images with ``H >= min_size`` and ``W >= min_size``."""
    hr_dir = input_dir / "high res"
    if not hr_dir.is_dir():
        hr_dir = input_dir / "HR"
    if not hr_dir.is_dir():
        hr_dir = input_dir
    if not hr_dir.is_dir():
        raise FileNotFoundError(f"Unsplash HR directory does not exist: {hr_dir}")

    lr_dir = input_dir / "low res"
    if not lr_dir.is_dir():
        lr_dir = input_dir / "LR"

    lr_by_stem: dict[str, Path] = {}
    if not hr_only and lr_dir.is_dir():
        for lr_path in sorted(lr_dir.iterdir()):
            if not lr_path.is_file() or lr_path.suffix.lower() not in _IMAGE_EXTENSIONS:
                continue
            match = _UNSPLASH_LR_SCALE_PATTERN.match(lr_path.stem)
            if match and int(match.group("scale")) == scale:
                lr_by_stem[match.group("stem")] = lr_path

    items: list[UnsplashItem] = []
    filtered_out = 0
    for hr_path in sorted(hr_dir.iterdir()):
        if not hr_path.is_file() or hr_path.suffix.lower() not in _IMAGE_EXTENSIONS:
            continue
        size = _read_image_size(hr_path)
        if size is None:
            filtered_out += 1
            continue
        width, height = size
        if width < min_size or height < min_size:
            filtered_out += 1
            continue
        lr_match: Path | None = None
        if not hr_only:
            lr_match = lr_by_stem.get(hr_path.stem)
            if lr_match is None:
                filtered_out += 1
                continue
        items.append(
            UnsplashItem(
                hr_src=hr_path,
                lr_src=lr_match,
                out_stem=f"Unsplash_{hr_path.stem}",
                width=width,
                height=height,
            )
        )
    return items, filtered_out


def split_items(
    items: Sequence[UnsplashItem],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[UnsplashItem]]:
    """Split items deterministically into ``train``, ``val``, ``test``."""
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError(f"Invalid split ratios: val={val_ratio}, test={test_ratio}.")
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))
    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test : n_test + n_val],
        "train": shuffled[n_test + n_val :],
    }


def copy_split_items(
    splits: dict[str, list[UnsplashItem]],
    output_dir: Path,
    *,
    hr_only: bool,
    scale: int,
    dry_run: bool = False,
    overwrite: bool = False,
) -> None:
    """Copy split HR (and optional single-scale LR) files into output_dir."""
    for split_name, subset in splits.items():
        copied = 0
        for item in subset:
            hr_dst = output_dir / split_name / "HR" / f"{item.out_stem}{item.hr_src.suffix.lower()}"
            if not dry_run and (overwrite or not hr_dst.exists()):
                hr_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item.hr_src, hr_dst)
            if not hr_only and item.lr_src is not None:
                lr_dst = (
                    output_dir
                    / split_name
                    / f"LR_x{scale}"
                    / f"{item.out_stem}{item.lr_src.suffix.lower()}"
                )
                if not dry_run and (overwrite or not lr_dst.exists()):
                    lr_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item.lr_src, lr_dst)
            copied += 1
        LOGGER.info("%s: prepared %d items (dry_run=%s)", split_name, copied, dry_run)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    parser = argparse.ArgumentParser(description="Filter and split Unsplash HR images cleanly.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=data_root / "Unsplash",
        help="Input Unsplash directory (default: ${DATA_ROOT}/Unsplash)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=data_root / "Unsplash_prepared",
        help="Output directory (default: ${DATA_ROOT}/Unsplash_prepared)",
    )
    parser.add_argument(
        "--hr-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Collect HR images only for synthetic degradation (default: True)",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=4,
        choices=[2, 4, 6],
        help="Single LR scale to retain when --no-hr-only is set (default: 4)",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=480,
        help="Minimum allowed width and height in pixels (default: 480)",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation fraction")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test fraction")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    parser.add_argument("--dry-run", action="store_true", help="Count and validate without copying")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)
    items, filtered_out = collect_unsplash_items(
        args.input_dir,
        hr_only=args.hr_only,
        scale=args.scale,
        min_size=args.min_size,
    )
    LOGGER.info(
        "Found %d valid Unsplash items (filtered out %d below %dpx or unmatched).",
        len(items),
        filtered_out,
        args.min_size,
    )
    if not items:
        raise ValueError("No valid Unsplash items found.")
    splits = split_items(items, args.val_ratio, args.test_ratio, args.seed)
    copy_split_items(
        splits,
        args.output_dir,
        hr_only=args.hr_only,
        scale=args.scale,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
