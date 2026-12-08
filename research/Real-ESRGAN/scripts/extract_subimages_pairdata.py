"""Extract paired HR and LR sub-image patches cleanly for fast training I/O.

Fixes:
- Replaces hardcoded machine-specific paths with CLI argparse + ``${DATA_ROOT}``.
- Guards against images smaller than ``crop_size`` (prevents ``IndexError`` on ``h_space[-1]``).
- Preserves filename stems safely without mangling substrings like ``'x2'`` or ``'x4'``.
"""

from __future__ import annotations

import argparse
import logging
from multiprocessing import Pool, cpu_count
import os
from pathlib import Path
import re
from typing import Any, Sequence


LOGGER = logging.getLogger(__name__)

_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
_TRAILING_TAG_PATTERN = re.compile(r"_(?:HR\d*|LR(?:_?x?\d+)?|x\d+)$", re.IGNORECASE)


def sanitize_stem(filename: str) -> str:
    """Strip only trailing ``_HR`` / ``_LR`` / ``_x4`` tags while preserving interior text."""
    return _TRAILING_TAG_PATTERN.sub("", Path(filename).stem)


def compute_crop_positions(length: int, crop_size: int, step: int, thresh_size: int) -> list[int]:
    """Return 1D crop start indices, or empty list if ``length < crop_size``."""
    import numpy as np

    if length < crop_size or crop_size <= 0 or step <= 0:
        return []
    positions = np.arange(0, length - crop_size + 1, step, dtype=np.int64)
    if positions.size == 0:
        return []
    if length - (int(positions[-1]) + crop_size) > thresh_size:
        positions = np.append(positions, length - crop_size)
    return [int(p) for p in positions]


def _worker(task: tuple[str, dict[str, Any]]) -> tuple[str, int]:
    import cv2
    import numpy as np

    path_str, opt = task
    crop_size: int = opt["crop_size"]
    step: int = opt["step"]
    thresh_size: int = opt["thresh_size"]
    save_folder: str = opt["save_folder"]
    compression_level: int = opt["compression_level"]

    path = Path(path_str)
    img_stem = sanitize_stem(path.name)
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        LOGGER.warning("Skipping unreadable image: %s", path)
        return ("failed", 0)

    h, w = img.shape[:2]
    if h < crop_size or w < crop_size:
        LOGGER.warning(
            "Skipping %s (%dx%d < crop_size=%d).",
            path.name,
            w,
            h,
            crop_size,
        )
        return ("skipped_small", 0)

    h_space = compute_crop_positions(h, crop_size, step, thresh_size)
    w_space = compute_crop_positions(w, crop_size, step, thresh_size)
    if not h_space or not w_space:
        return ("skipped_small", 0)

    index = 0
    for y in h_space:
        for x in w_space:
            index += 1
            cropped = np.ascontiguousarray(img[y : y + crop_size, x : x + crop_size, ...])
            out_path = Path(save_folder) / f"{img_stem}_s{index:03d}.png"
            cv2.imwrite(
                str(out_path),
                cropped,
                [cv2.IMWRITE_PNG_COMPRESSION, compression_level],
            )
    return ("ok", index)


def extract_subimages(
    input_folder: Path,
    save_folder: Path,
    *,
    crop_size: int,
    step: int,
    thresh_size: int = 0,
    n_thread: int = 8,
    compression_level: int = 3,
    overwrite: bool = False,
) -> dict[str, int]:
    """Crop all images in ``input_folder`` into sub-images in ``save_folder``."""
    if not input_folder.is_dir():
        raise FileNotFoundError(f"Input folder not found: {input_folder}")

    if save_folder.exists() and not overwrite and any(save_folder.iterdir()):
        raise FileExistsError(
            f"Output folder {save_folder} already exists and is non-empty. Pass --overwrite to reuse."
        )
    save_folder.mkdir(parents=True, exist_ok=True)

    img_list = sorted(
        str(p)
        for p in input_folder.rglob("*")
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    opt = {
        "save_folder": str(save_folder),
        "crop_size": crop_size,
        "step": step,
        "thresh_size": thresh_size,
        "compression_level": compression_level,
    }
    tasks = [(p, opt) for p in img_list]
    if n_thread <= 1:
        results = [_worker(t) for t in tasks]
    else:
        with Pool(processes=n_thread) as pool:
            results = pool.map(_worker, tasks)

    return {
        "images": len(img_list),
        "ok": sum(1 for status, _ in results if status == "ok"),
        "skipped_small": sum(1 for status, _ in results if status == "skipped_small"),
        "failed": sum(1 for status, _ in results if status == "failed"),
        "patches": sum(count for _, count in results),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    parser = argparse.ArgumentParser(description="Extract paired HR/LR sub-images cleanly.")
    parser.add_argument(
        "--hr-dir",
        type=Path,
        default=data_root / "train" / "HR",
        help="Input HR directory (default: ${DATA_ROOT}/train/HR)",
    )
    parser.add_argument(
        "--lr-dir",
        type=Path,
        default=data_root / "train" / "LR_x4",
        help="Input LR directory (default: ${DATA_ROOT}/train/LR_x4)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=data_root / "train",
        help="Base output directory for HR_sub and LR_x<scale>_sub",
    )
    parser.add_argument("--scale", type=int, default=4, choices=[2, 4], help="Upscaling factor")
    parser.add_argument("--crop-size", type=int, default=480, help="HR crop size (default: 480)")
    parser.add_argument("--step", type=int, default=240, help="HR sliding step (default: 240)")
    parser.add_argument("--thresh-size", type=int, default=0, help="Remainder threshold")
    parser.add_argument(
        "--n-thread",
        type=int,
        default=max(1, cpu_count() - 1),
        help="Worker process count",
    )
    parser.add_argument("--compression-level", type=int, default=3, help="PNG compression (0-9)")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into existing folder")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)

    if args.crop_size % args.scale != 0 or args.step % args.scale != 0:
        raise ValueError(
            f"crop_size ({args.crop_size}) and step ({args.step}) must be divisible by scale={args.scale}."
        )

    hr_stats = extract_subimages(
        args.hr_dir,
        args.out_dir / "HR_sub",
        crop_size=args.crop_size,
        step=args.step,
        thresh_size=args.thresh_size,
        n_thread=args.n_thread,
        compression_level=args.compression_level,
        overwrite=args.overwrite,
    )
    LOGGER.info("HR_sub stats: %s", hr_stats)

    lr_stats = extract_subimages(
        args.lr_dir,
        args.out_dir / f"LR_x{args.scale}_sub",
        crop_size=args.crop_size // args.scale,
        step=args.step // args.scale,
        thresh_size=args.thresh_size // args.scale,
        n_thread=args.n_thread,
        compression_level=args.compression_level,
        overwrite=args.overwrite,
    )
    LOGGER.info("LR_x%d_sub stats: %s", args.scale, lr_stats)


if __name__ == "__main__":
    main()
