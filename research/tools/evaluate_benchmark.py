"""Unified SR evaluation benchmark matching BasicSR Y-channel and perceptual protocols.

Computes:
- PSNR & SSIM on BT.601 Y-channel (or RGB) with ``crop_border=4`` (11x11 Gaussian SSIM)
- Single-crop Y-channel NIQE (never double-cropped)
- RGB ``[-1, 1]`` LPIPS (VGG / Alex / Squeeze)
- Optional ``pyiqa`` metrics: ``dists``, ``maniqa``, ``clipiqa+``
Outputs both CSV (per-image + summary) and Markdown summary table.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import statistics
import sys
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import numpy as np


LOGGER = logging.getLogger(__name__)

_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
_REPO_BASICSR_DIR = Path(__file__).resolve().parents[1] / "BasicSR"


@dataclass(frozen=True, slots=True)
class ImageMetricRecord:
    """Computed metrics for a single SR/GT image pair."""

    image: str
    psnr: float | None
    ssim: float | None
    niqe: float | None
    lpips: float | None
    dists: float | None = None
    maniqa: float | None = None
    clipiqa_plus: float | None = None


def bgr_to_y_channel(img_bgr: "np.ndarray") -> "np.ndarray":
    """Convert BGR ``[0, 255]`` image to BT.601 Y-channel matching BasicSR ``to_y_channel``."""
    import numpy as np

    img_f = img_bgr.astype(np.float32) / 255.0
    y = 16.0 + (
        24.966 * img_f[..., 0] + 128.553 * img_f[..., 1] + 65.481 * img_f[..., 2]
    )
    return y.astype(np.float64)


def compute_psnr_basicsr(
    sr_bgr: "np.ndarray",
    gt_bgr: "np.ndarray",
    *,
    crop_border: int = 4,
    y_channel: bool = True,
) -> float:
    """Calculate PSNR matching ``basicsr.metrics.psnr_ssim.calculate_psnr``."""
    import numpy as np

    if sr_bgr.shape != gt_bgr.shape:
        raise ValueError(f"Shape mismatch: SR {sr_bgr.shape} vs GT {gt_bgr.shape}.")
    sr = sr_bgr
    gt = gt_bgr
    if crop_border > 0:
        sr = sr[crop_border:-crop_border, crop_border:-crop_border, ...]
        gt = gt[crop_border:-crop_border, crop_border:-crop_border, ...]
    if y_channel:
        sr_eval = bgr_to_y_channel(sr)
        gt_eval = bgr_to_y_channel(gt)
    else:
        sr_eval = sr.astype(np.float64)
        gt_eval = gt.astype(np.float64)

    mse = float(np.mean((sr_eval - gt_eval) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def _ssim_single_channel(img1: "np.ndarray", img2: "np.ndarray") -> float:
    import cv2
    import numpy as np

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float((num / den).mean())


def compute_ssim_basicsr(
    sr_bgr: "np.ndarray",
    gt_bgr: "np.ndarray",
    *,
    crop_border: int = 4,
    y_channel: bool = True,
) -> float:
    """Calculate SSIM matching ``basicsr.metrics.psnr_ssim.calculate_ssim``."""
    import numpy as np

    if sr_bgr.shape != gt_bgr.shape:
        raise ValueError(f"Shape mismatch: SR {sr_bgr.shape} vs GT {gt_bgr.shape}.")
    sr = sr_bgr
    gt = gt_bgr
    if crop_border > 0:
        sr = sr[crop_border:-crop_border, crop_border:-crop_border, ...]
        gt = gt[crop_border:-crop_border, crop_border:-crop_border, ...]
    if y_channel:
        return _ssim_single_channel(bgr_to_y_channel(sr), bgr_to_y_channel(gt))

    sr_f = sr.astype(np.float64)
    gt_f = gt.astype(np.float64)
    return float(
        np.mean([_ssim_single_channel(sr_f[..., c], gt_f[..., c]) for c in range(sr_f.shape[2])])
    )


def _ensure_basicsr_importable() -> None:
    if _REPO_BASICSR_DIR.is_dir() and str(_REPO_BASICSR_DIR) not in sys.path:
        sys.path.insert(0, str(_REPO_BASICSR_DIR))


def compute_niqe_single_crop(sr_bgr: "np.ndarray", *, crop_border: int = 4) -> float | None:
    """Compute BasicSR Y-channel NIQE passing uncropped ``sr_bgr`` (single crop inside BasicSR)."""
    h, w = sr_bgr.shape[:2]
    if h - 2 * crop_border < 96 or w - 2 * crop_border < 96:
        LOGGER.warning("Image too small (%dx%d) for 96x96 NIQE blocks; skipping NIQE.", w, h)
        return None
    _ensure_basicsr_importable()
    try:
        from basicsr.metrics.niqe import calculate_niqe
    except ImportError as exc:
        LOGGER.warning("BasicSR NIQE unavailable (%s); skipping NIQE.", exc)
        return None
    val = float(calculate_niqe(sr_bgr, crop_border=crop_border, input_order="HWC", convert_to="y"))
    return None if math.isnan(val) else val


def bgr_to_rgb_tensor_norm(
    img_bgr: "np.ndarray",
    *,
    crop_border: int = 0,
    normalize_neg1_1: bool = True,
) -> Any:
    """Convert BGR uint8 image to ``(1, 3, H, W)`` RGB float32 tensor in ``[-1, 1]`` or ``[0, 1]``."""
    import numpy as np
    import torch

    arr = img_bgr
    if crop_border > 0:
        arr = arr[crop_border:-crop_border, crop_border:-crop_border, ...]
    rgb = np.ascontiguousarray(arr[..., ::-1]).astype(np.float32) / 255.0
    if normalize_neg1_1:
        rgb = rgb * 2.0 - 1.0
    return torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _match_pairs(sr_dir: Path, gt_dir: Path | None) -> list[tuple[Path, Path | None]]:
    sr_files = sorted(
        p for p in sr_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if gt_dir is None:
        return [(p, None) for p in sr_files]

    gt_by_stem = {
        p.stem: p
        for p in gt_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    }
    pairs: list[tuple[Path, Path | None]] = []
    for sr_path in sr_files:
        gt_path = gt_by_stem.get(sr_path.stem)
        if gt_path is None:
            # Also match BasicSR visualization naming e.g. <stem>_<model_tag>.png
            candidate = next(
                (gp for gstem, gp in gt_by_stem.items() if sr_path.stem.startswith(f"{gstem}_")),
                None,
            )
            gt_path = candidate
        if gt_path is None:
            LOGGER.warning("No matching GT file for %s; skipping FR metrics.", sr_path.name)
        pairs.append((sr_path, gt_path))
    return pairs


def evaluate_directory(
    sr_dir: Path,
    gt_dir: Path | None,
    *,
    crop_border: int = 4,
    y_channel: bool = True,
    use_niqe: bool = True,
    use_lpips: bool = True,
    lpips_net: str = "vgg",
    use_pyiqa: bool = False,
    device: str = "auto",
) -> list[ImageMetricRecord]:
    """Evaluate all images in ``sr_dir`` (optionally paired with ``gt_dir``)."""
    import cv2

    pairs = _match_pairs(sr_dir, gt_dir)
    if not pairs:
        raise FileNotFoundError(f"No images found in {sr_dir}.")

    lpips_fn = None
    torch_mod = None
    resolved_device = "cpu"
    if use_lpips or use_pyiqa:
        import torch

        torch_mod = torch
        resolved_device = _resolve_device(device)

    if use_lpips and gt_dir is not None:
        try:
            import lpips  # type: ignore[import-untyped]

            lpips_fn = lpips.LPIPS(net=lpips_net).to(resolved_device).eval()
        except ModuleNotFoundError:
            LOGGER.warning("lpips package not installed; skipping LPIPS.")

    pyiqa_models: dict[str, Any] = {}
    if use_pyiqa:
        try:
            import pyiqa  # type: ignore[import-untyped]

            for metric_name in ("dists", "maniqa", "clipiqa+"):
                if metric_name == "dists" and gt_dir is None:
                    continue
                pyiqa_models[metric_name] = pyiqa.create_metric(
                    metric_name, device=resolved_device
                )
        except ModuleNotFoundError:
            LOGGER.warning("pyiqa package not installed; skipping DISTS/MANIQA/CLIPIQA+.")

    records: list[ImageMetricRecord] = []
    for sr_path, gt_path in pairs:
        sr_bgr = cv2.imread(str(sr_path), cv2.IMREAD_COLOR)
        if sr_bgr is None:
            LOGGER.warning("Skipping unreadable SR image: %s", sr_path)
            continue

        psnr_val: float | None = None
        ssim_val: float | None = None
        lpips_val: float | None = None
        dists_val: float | None = None
        maniqa_val: float | None = None
        clipiqa_val: float | None = None

        gt_bgr = None
        if gt_path is not None:
            gt_bgr = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
            if gt_bgr is not None:
                psnr_val = compute_psnr_basicsr(
                    sr_bgr, gt_bgr, crop_border=crop_border, y_channel=y_channel
                )
                ssim_val = compute_ssim_basicsr(
                    sr_bgr, gt_bgr, crop_border=crop_border, y_channel=y_channel
                )

        niqe_val = compute_niqe_single_crop(sr_bgr, crop_border=crop_border) if use_niqe else None

        if lpips_fn is not None and gt_bgr is not None and torch_mod is not None:
            with torch_mod.no_grad():
                sr_t = bgr_to_rgb_tensor_norm(
                    sr_bgr, crop_border=crop_border, normalize_neg1_1=True
                ).to(resolved_device)
                gt_t = bgr_to_rgb_tensor_norm(
                    gt_bgr, crop_border=crop_border, normalize_neg1_1=True
                ).to(resolved_device)
                lpips_val = float(lpips_fn(sr_t, gt_t).item())

        if pyiqa_models and torch_mod is not None:
            with torch_mod.no_grad():
                sr_01 = bgr_to_rgb_tensor_norm(
                    sr_bgr, crop_border=crop_border, normalize_neg1_1=False
                ).to(resolved_device)
                if "dists" in pyiqa_models and gt_bgr is not None:
                    gt_01 = bgr_to_rgb_tensor_norm(
                        gt_bgr, crop_border=crop_border, normalize_neg1_1=False
                    ).to(resolved_device)
                    dists_val = float(pyiqa_models["dists"](sr_01, gt_01).item())
                if "maniqa" in pyiqa_models:
                    maniqa_val = float(pyiqa_models["maniqa"](sr_01).item())
                if "clipiqa+" in pyiqa_models:
                    clipiqa_val = float(pyiqa_models["clipiqa+"](sr_01).item())

        records.append(
            ImageMetricRecord(
                image=sr_path.name,
                psnr=psnr_val,
                ssim=ssim_val,
                niqe=niqe_val,
                lpips=lpips_val,
                dists=dists_val,
                maniqa=maniqa_val,
                clipiqa_plus=clipiqa_val,
            )
        )
    return records


def summarize_records(records: Sequence[ImageMetricRecord]) -> dict[str, float | None]:
    """Compute arithmetic mean across non-null values for each metric."""
    fields = ("psnr", "ssim", "niqe", "lpips", "dists", "maniqa", "clipiqa_plus")
    summary: dict[str, float | None] = {}
    for field in fields:
        vals = [getattr(r, field) for r in records if getattr(r, field) is not None]
        finite_vals = [float(v) for v in vals if math.isfinite(float(v))]
        summary[field] = statistics.fmean(finite_vals) if finite_vals else None
    return summary


def format_markdown_summary(
    model_name: str,
    summary: dict[str, float | None],
    count: int,
) -> str:
    """Format a Markdown table row summarizing benchmark results."""
    def _fmt(val: float | None, spec: str) -> str:
        return "-" if val is None else format(val, spec)

    header = "| Model | N | PSNR (↑) | SSIM (↑) | NIQE (↓) | LPIPS (↓) | DISTS (↓) | MANIQA (↑) | CLIPIQA+ (↑) |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    row = (
        f"| {model_name} | {count} | {_fmt(summary['psnr'], '.2f')} | {_fmt(summary['ssim'], '.4f')} | "
        f"{_fmt(summary['niqe'], '.3f')} | {_fmt(summary['lpips'], '.4f')} | "
        f"{_fmt(summary['dists'], '.4f')} | {_fmt(summary['maniqa'], '.4f')} | "
        f"{_fmt(summary['clipiqa_plus'], '.4f')} |"
    )
    return "\n".join((header, sep, row)) + "\n"


def write_csv(records: Sequence[ImageMetricRecord], summary: dict[str, float | None], csv_path: Path) -> None:
    """Write per-image rows plus a trailing ``AVERAGE`` row to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image", "psnr", "ssim", "niqe", "lpips", "dists", "maniqa", "clipiqa_plus"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "image": rec.image,
                    "psnr": rec.psnr,
                    "ssim": rec.ssim,
                    "niqe": rec.niqe,
                    "lpips": rec.lpips,
                    "dists": rec.dists,
                    "maniqa": rec.maniqa,
                    "clipiqa_plus": rec.clipiqa_plus,
                }
            )
        writer.writerow({"image": "AVERAGE", **summary})


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified SR evaluation benchmark (BasicSR + LPIPS + pyiqa).")
    parser.add_argument("--sr-dir", type=Path, required=True, help="Directory of SR output images")
    parser.add_argument("--gt-dir", type=Path, default=None, help="Optional directory of GT HR images")
    parser.add_argument("--model-name", type=str, default="student_kd", help="Label for Markdown summary")
    parser.add_argument("--crop-border", type=int, default=4, help="Border pixels cropped (default: 4)")
    parser.add_argument(
        "--y-channel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate PSNR/SSIM on BT.601 Y-channel (default: True)",
    )
    parser.add_argument("--lpips-net", type=str, default="vgg", choices=["vgg", "alex", "squeeze"])
    parser.add_argument("--no-lpips", action="store_true", help="Disable LPIPS computation")
    parser.add_argument("--no-niqe", action="store_true", help="Disable NIQE computation")
    parser.add_argument("--pyiqa", action="store_true", help="Enable pyiqa DISTS/MANIQA/CLIPIQA+")
    parser.add_argument("--device", type=str, default="auto", help="Torch device (auto, cpu, cuda)")
    parser.add_argument("--csv-out", type=Path, default=None, help="Optional CSV output path")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional Markdown table output path")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)

    records = evaluate_directory(
        args.sr_dir,
        args.gt_dir,
        crop_border=args.crop_border,
        y_channel=args.y_channel,
        use_niqe=not args.no_niqe,
        use_lpips=not args.no_lpips,
        lpips_net=args.lpips_net,
        use_pyiqa=args.pyiqa,
        device=args.device,
    )
    summary = summarize_records(records)
    md_table = format_markdown_summary(args.model_name, summary, len(records))
    print(md_table)

    if args.csv_out is not None:
        write_csv(records, summary, args.csv_out)
        LOGGER.info("Saved CSV metrics to %s", args.csv_out)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_table, encoding="utf-8")
        LOGGER.info("Saved Markdown table to %s", args.md_out)


if __name__ == "__main__":
    main()
