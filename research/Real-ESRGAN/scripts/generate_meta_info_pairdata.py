"""Generate paired meta-info text files with stem alignment checks and POSIX paths."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import re
from typing import Sequence


LOGGER = logging.getLogger(__name__)

_TAG_SUFFIX_PATTERN = re.compile(r"(?:_HR\d*|_LR(?:_?x?\d+)?|_x\d+)$", re.IGNORECASE)


def _canonical_stem(path: Path) -> str:
    return _TAG_SUFFIX_PATTERN.sub("", path.stem)


def generate_meta_info(
    gt_dir: Path,
    lq_dir: Path,
    meta_info_path: Path,
    *,
    gt_root: Path | None = None,
    lq_root: Path | None = None,
) -> int:
    """Write ``<gt_rel_posix>, <lq_rel_posix>`` lines after verifying exact stem parity."""
    if not gt_dir.is_dir():
        raise FileNotFoundError(f"GT folder does not exist: {gt_dir}")
    if not lq_dir.is_dir():
        raise FileNotFoundError(f"LQ folder does not exist: {lq_dir}")

    gt_paths = sorted(p for p in gt_dir.iterdir() if p.is_file())
    lq_paths = sorted(p for p in lq_dir.iterdir() if p.is_file())
    if len(gt_paths) != len(lq_paths):
        raise AssertionError(
            f"GT folder and LQ folder must have the same count, got {len(gt_paths)} vs {len(lq_paths)}."
        )
    if not gt_paths:
        raise ValueError(f"No files found in {gt_dir} and {lq_dir}.")

    resolved_gt_root = gt_dir.parent if gt_root is None else gt_root
    resolved_lq_root = lq_dir.parent if lq_root is None else lq_root

    lines: list[str] = []
    for gt_path, lq_path in zip(gt_paths, lq_paths):
        gt_stem = _canonical_stem(gt_path)
        lq_stem = _canonical_stem(lq_path)
        if gt_stem != lq_stem:
            raise AssertionError(
                f"Mismatched GT/LQ stems: {gt_path.name!r} ({gt_stem!r}) != {lq_path.name!r} ({lq_stem!r})."
            )
        rel_gt = gt_path.relative_to(resolved_gt_root).as_posix()
        rel_lq = lq_path.relative_to(resolved_lq_root).as_posix()
        lines.append(f"{rel_gt}, {rel_lq}")

    meta_info_path.parent.mkdir(parents=True, exist_ok=True)
    meta_info_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOGGER.info("Wrote %d matched pairs to %s", len(lines), meta_info_path)
    return len(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    parser = argparse.ArgumentParser(description="Generate paired meta_info.txt with POSIX paths.")
    parser.add_argument(
        "--input",
        nargs=2,
        type=Path,
        default=[data_root / "train" / "HR_sub", data_root / "train" / "LR_x4_sub"],
        metavar=("GT_DIR", "LQ_DIR"),
        help="Input pair folders [gt_folder, lq_folder] (default: ${DATA_ROOT}/train/{HR_sub,LR_x4_sub})",
    )
    parser.add_argument(
        "--root",
        nargs=2,
        default=[None, None],
        metavar=("GT_ROOT", "LQ_ROOT"),
        help="Optional root directories for relative paths",
    )
    parser.add_argument(
        "--meta_info",
        "--meta-info",
        dest="meta_info",
        type=Path,
        default=data_root / "meta_info" / "meta_info_train_x4_pair.txt",
        help="Output meta_info txt path",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)
    gt_root = Path(args.root[0]) if args.root[0] is not None else None
    lq_root = Path(args.root[1]) if args.root[1] is not None else None
    generate_meta_info(
        args.input[0],
        args.input[1],
        args.meta_info,
        gt_root=gt_root,
        lq_root=lq_root,
    )


if __name__ == "__main__":
    main()
