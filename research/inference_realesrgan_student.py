"""Inference CLI for Knowledge-Distilled Real-ESRGAN Student & Teacher models."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_ROOT = REPO_ROOT / "research"
BASICSR_ROOT = RESEARCH_ROOT / "BasicSR"
REALESRGAN_ROOT = RESEARCH_ROOT / "Real-ESRGAN"

for _dep_path in (BASICSR_ROOT, REALESRGAN_ROOT):
    if _dep_path.exists() and str(_dep_path) not in sys.path:
        sys.path.insert(0, str(_dep_path))

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
)


@dataclass(frozen=True, slots=True)
class ModelArchSpec:
    """Architecture specification for a Student or Teacher RRDBNet variant."""

    name: str
    num_feat: int
    num_block: int
    num_grow_ch: int
    netscale: int
    default_weight_relpath: str


MODEL_ARCHS: dict[str, ModelArchSpec] = {
    "RealESRGAN_x4plus_student": ModelArchSpec(
        name="RealESRGAN_x4plus_student",
        num_feat=48,
        num_block=16,
        num_grow_ch=24,
        netscale=4,
        default_weight_relpath="realesrgan_x4plus_student/v1/net_g_ema.pth",
    ),
    "RealESRGAN_x2plus_student": ModelArchSpec(
        name="RealESRGAN_x2plus_student",
        num_feat=48,
        num_block=16,
        num_grow_ch=24,
        netscale=2,
        default_weight_relpath="realesrgan_x2plus_student/v1/net_g_ema.pth",
    ),
    "RealESRGAN_x4plus_teacher": ModelArchSpec(
        name="RealESRGAN_x4plus_teacher",
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        netscale=4,
        default_weight_relpath="realesrgan_x4plus_teacher/v1/net_g_ema.pth",
    ),
    "RealESRGAN_x4plus": ModelArchSpec(
        name="RealESRGAN_x4plus",
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        netscale=4,
        default_weight_relpath="realesrgan_x4plus_original/v1/RealESRGAN_x4plus.pth",
    ),
    "RealESRGAN_x2plus": ModelArchSpec(
        name="RealESRGAN_x2plus",
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        netscale=2,
        default_weight_relpath="realesrgan_x2plus_original/v1/RealESRGAN_x2plus.pth",
    ),
}


def resolve_dni_inputs(
    model_path: str,
    psnr_model_path: str | None,
    dni_alpha: float,
) -> tuple[str | list[str], list[float] | None]:
    """Build model_path and dni_weight inputs for RealESRGANer DNI blending."""
    if not 0.0 <= dni_alpha <= 1.0:
        raise ValueError(f"--dni_alpha must be in [0.0, 1.0], got {dni_alpha}.")
    if psnr_model_path is None or dni_alpha == 1.0:
        return model_path, None
    return [model_path, psnr_model_path], [dni_alpha, 1.0 - dni_alpha]


def build_upsampler(args: argparse.Namespace):
    """Instantiate RRDBNet and RealESRGANer from parsed CLI arguments."""
    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    model_key = args.model_name.split(".")[0]
    if model_key not in MODEL_ARCHS:
        raise ValueError(f"Unsupported model_name '{args.model_name}'. Available: {list(MODEL_ARCHS)}")

    spec = MODEL_ARCHS[model_key]
    models_root = Path(os.getenv("MODELS_DIR", str(RESEARCH_ROOT / "models")))
    primary_path = args.model_path or str(models_root / spec.default_weight_relpath)
    if not Path(primary_path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {primary_path}")

    if args.psnr_model_path and not Path(args.psnr_model_path).is_file():
        raise FileNotFoundError(f"PSNR checkpoint not found: {args.psnr_model_path}")

    resolved_path, dni_weight = resolve_dni_inputs(
        primary_path,
        args.psnr_model_path,
        args.dni_alpha,
    )

    net = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=spec.num_feat,
        num_block=spec.num_block,
        num_grow_ch=spec.num_grow_ch,
        scale=spec.netscale,
    )
    use_half = (not args.fp32) and torch.cuda.is_available()
    upsampler = RealESRGANer(
        scale=spec.netscale,
        model_path=resolved_path,
        dni_weight=dni_weight,
        model=net,
        tile=args.tile,
        tile_pad=args.tile_pad,
        pre_pad=args.pre_pad,
        half=use_half,
        gpu_id=args.gpu_id,
    )
    return upsampler, spec


def _collect_input_paths(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Student/Teacher Real-ESRGAN inference."""
    parser = argparse.ArgumentParser(
        description="Inference CLI for Real-ESRGAN KD Student and Teacher models."
    )
    parser.add_argument("-i", "--input", type=str, default="inputs", help="Input image or folder.")
    parser.add_argument(
        "-n",
        "--model_name",
        type=str,
        default="RealESRGAN_x4plus_student",
        choices=tuple(MODEL_ARCHS.keys()),
        help="Model architecture preset.",
    )
    parser.add_argument("-o", "--output", type=str, default="results", help="Output folder.")
    parser.add_argument(
        "-s",
        "--outscale",
        type=float,
        default=None,
        help="Final output scale factor (defaults to the model's native scale).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to primary (.pth) checkpoint (defaults to research/models/<preset>/v1/net_g_ema.pth).",
    )
    parser.add_argument(
        "--psnr_model_path",
        type=str,
        default=None,
        help="Optional PSNR Stage-1 checkpoint path for Deep Network Interpolation (DNI).",
    )
    parser.add_argument(
        "--dni_alpha",
        type=float,
        default=0.7,
        help="DNI weight for primary checkpoint when --psnr_model_path is provided (0.0..1.0).",
    )
    parser.add_argument("--suffix", type=str, default="out", help="Filename suffix for saved outputs.")
    parser.add_argument("-t", "--tile", type=int, default=0, help="Tile size (0 disables tiling).")
    parser.add_argument("--tile_pad", type=int, default=16, help="Tile overlap padding size.")
    parser.add_argument("--pre_pad", type=int, default=0, help="Border pre-padding size.")
    parser.add_argument("--fp32", action="store_true", help="Use FP32 precision instead of FP16 on CUDA.")
    parser.add_argument(
        "--alpha_upsampler",
        type=str,
        default="bicubic",
        choices=("bicubic", "realesrgan"),
        help="Alpha channel upsampler for RGBA images.",
    )
    parser.add_argument(
        "--ext",
        type=str,
        default="auto",
        choices=("auto", "jpg", "png"),
        help="Output image extension.",
    )
    parser.add_argument("-g", "--gpu-id", type=int, default=None, help="CUDA GPU index.")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run batch or single-image inference using Student/Teacher checkpoints."""
    import cv2

    args = build_arg_parser().parse_args(argv)
    upsampler, spec = build_upsampler(args)
    outscale = float(spec.netscale) if args.outscale is None else float(args.outscale)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = _collect_input_paths(Path(args.input))

    for idx, img_path in enumerate(paths):
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Skipping unreadable image: {img_path}")
            continue

        is_rgba = img.ndim == 3 and img.shape[2] == 4
        print(f"[{idx + 1}/{len(paths)}] Testing {img_path.stem}")

        try:
            output, _ = upsampler.enhance(
                img,
                outscale=outscale,
                alpha_upsampler=args.alpha_upsampler,
            )
        except RuntimeError as exc:
            print(f"Error processing {img_path.name}: {exc}")
            print("Tip: reduce --tile (e.g. --tile 256 or 128) if encountering CUDA OOM.")
            continue

        ext = img_path.suffix.lstrip(".") if args.ext == "auto" else args.ext
        if is_rgba:
            ext = "png"
        stem = img_path.stem if not args.suffix else f"{img_path.stem}_{args.suffix}"
        save_path = output_dir / f"{stem}.{ext}"
        cv2.imwrite(str(save_path), output)


if __name__ == "__main__":
    main()
