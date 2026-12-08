"""Export RealESRGAN RRDBNet checkpoints (Student or Teacher) to dynamic-shape ONNX."""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.onnx

REPO_ROOT = Path(__file__).resolve().parents[3]
BASICSR_ROOT = REPO_ROOT / "research" / "BasicSR"
if BASICSR_ROOT.exists() and str(BASICSR_ROOT) not in sys.path:
    sys.path.insert(0, str(BASICSR_ROOT))

from basicsr.archs.rrdbnet_arch import RRDBNet  # noqa: E402

DEFAULT_VERIFY_SHAPES: tuple[tuple[int, int, int, int], ...] = (
    (1, 3, 32, 32),
    (2, 3, 48, 64),
)
PARITY_ATOL: float = 1e-4


def extract_state_dict(
    checkpoint: dict[str, Any],
    param_key: str = "auto",
) -> tuple[dict[str, torch.Tensor], str]:
    """Select parameter state dict from a checkpoint, preferring `params_ema` in auto mode."""
    if param_key not in ("auto", "params_ema", "params"):
        raise ValueError(f"Unsupported param_key '{param_key}'. Expected auto|params_ema|params.")

    if param_key == "auto":
        if "params_ema" in checkpoint:
            return checkpoint["params_ema"], "params_ema"
        if "params" in checkpoint:
            return checkpoint["params"], "params"
        if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return checkpoint, "raw"
        raise KeyError("Checkpoint does not contain 'params_ema' or 'params'.")

    if param_key not in checkpoint:
        raise KeyError(f"Checkpoint missing requested key '{param_key}'.")
    return checkpoint[param_key], param_key


def blend_state_dicts(
    primary_state: dict[str, torch.Tensor],
    psnr_state: dict[str, torch.Tensor],
    dni_alpha: float,
) -> dict[str, torch.Tensor]:
    """Perform Deep Network Interpolation: `alpha * primary + (1 - alpha) * psnr`."""
    if not 0.0 <= dni_alpha <= 1.0:
        raise ValueError(f"dni_alpha must be in [0.0, 1.0], got {dni_alpha}.")

    missing = set(primary_state.keys()) ^ set(psnr_state.keys())
    if missing:
        raise KeyError(f"Checkpoint parameter mismatch for DNI: {sorted(missing)[:5]}")

    beta = 1.0 - dni_alpha
    return {
        key: (dni_alpha * val.float() + beta * psnr_state[key].float()).to(dtype=val.dtype)
        for key, val in primary_state.items()
    }


def load_rrdbnet_for_export(
    input_path: str | Path,
    *,
    num_feat: int = 48,
    num_block: int = 16,
    num_grow_ch: int = 24,
    scale: int = 4,
    param_key: str = "auto",
    psnr_input_path: str | Path | None = None,
    dni_alpha: float = 0.7,
) -> tuple[RRDBNet, str]:
    """Instantiate RRDBNet and load weights (with optional fused DNI) on CPU in eval mode."""
    ckpt = torch.load(str(input_path), map_location="cpu")
    state_dict, resolved_key = extract_state_dict(ckpt, param_key=param_key)

    if psnr_input_path is not None:
        psnr_ckpt = torch.load(str(psnr_input_path), map_location="cpu")
        psnr_state, _ = extract_state_dict(psnr_ckpt, param_key=param_key)
        state_dict = blend_state_dicts(state_dict, psnr_state, dni_alpha=dni_alpha)

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        scale=scale,
        num_feat=num_feat,
        num_block=num_block,
        num_grow_ch=num_grow_ch,
    )
    model.load_state_dict(state_dict, strict=True)
    model.cpu().eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, resolved_key


def verify_onnx_parity(
    model: torch.nn.Module,
    onnx_path: str | Path,
    shapes: tuple[tuple[int, int, int, int], ...] = DEFAULT_VERIFY_SHAPES,
    atol: float = PARITY_ATOL,
) -> list[float]:
    """Verify ONNX Runtime numerical parity against PyTorch across dynamic shapes."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    rng = np.random.default_rng(seed=42)
    max_diffs: list[float] = []

    model.eval()
    with torch.no_grad():
        for shape in shapes:
            sample = rng.random(shape, dtype=np.float32)
            torch_out = model(torch.from_numpy(sample)).cpu().numpy()
            ort_out = session.run([output_name], {input_name: sample})[0]
            max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
            max_diffs.append(max_abs_diff)
            if max_abs_diff > atol:
                raise AssertionError(
                    f"ONNX parity check failed for shape {shape}: "
                    f"max_abs_diff={max_abs_diff:.6e} > {atol:.1e}"
                )
    return max_diffs


def export_to_onnx(
    *,
    input_path: str | Path,
    output_path: str | Path,
    num_feat: int = 48,
    num_block: int = 16,
    num_grow_ch: int = 24,
    scale: int = 4,
    param_key: str = "auto",
    psnr_input_path: str | Path | None = None,
    dni_alpha: float = 0.7,
    opset: int = 17,
    verify: bool = False,
) -> dict[str, Any]:
    """Export an RRDBNet checkpoint to ONNX with dynamic batch/height/width axes."""
    model, resolved_key = load_rrdbnet_for_export(
        input_path=input_path,
        num_feat=num_feat,
        num_block=num_block,
        num_grow_ch=num_grow_ch,
        scale=scale,
        param_key=param_key,
        psnr_input_path=psnr_input_path,
        dni_alpha=dni_alpha,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.rand(1, 3, 64, 64, dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "opset_version": opset,
        "export_params": True,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height", 3: "width"},
        },
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(model, dummy_input, str(out_path), **export_kwargs)

    max_diffs: list[float] = []
    if verify:
        max_diffs = verify_onnx_parity(model, out_path)

    return {
        "output": str(out_path),
        "param_key": resolved_key,
        "opset": opset,
        "max_abs_diffs": max_diffs,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ONNX export."""
    parser = argparse.ArgumentParser(description="Export Real-ESRGAN RRDBNet checkpoint to ONNX.")
    parser.add_argument(
        "--input",
        type=str,
        default="research/models/realesrgan_x4plus_student/v1/net_g_ema.pth",
        help="Input PyTorch checkpoint path.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="realesrgan-x4-student.onnx",
        help="Output ONNX file path.",
    )
    parser.add_argument("--num_feat", type=int, default=48, help="RRDBNet num_feat (48=Student, 64=Teacher).")
    parser.add_argument("--num_block", type=int, default=16, help="RRDBNet num_block (16=Student, 23=Teacher).")
    parser.add_argument("--num_grow_ch", type=int, default=24, help="RRDBNet num_grow_ch (24=Student, 32=Teacher).")
    parser.add_argument("--scale", type=int, default=4, choices=(1, 2, 4), help="Model upscaling factor.")
    parser.add_argument(
        "--param_key",
        type=str,
        default="auto",
        choices=("auto", "params_ema", "params"),
        help="Checkpoint state dict key to load.",
    )
    parser.add_argument(
        "--psnr_input",
        type=str,
        default=None,
        help="Optional PSNR checkpoint path for fused Deep Network Interpolation (DNI).",
    )
    parser.add_argument(
        "--dni_alpha",
        type=float,
        default=0.7,
        help="DNI weight for primary --input model in [0.0, 1.0] (used when --psnr_input is set).",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify ONNX Runtime parity against PyTorch across dynamic shapes (atol=1e-4).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for RRDBNet ONNX export."""
    args = build_arg_parser().parse_args(argv)
    result = export_to_onnx(
        input_path=args.input,
        output_path=args.output,
        num_feat=args.num_feat,
        num_block=args.num_block,
        num_grow_ch=args.num_grow_ch,
        scale=args.scale,
        param_key=args.param_key,
        psnr_input_path=args.psnr_input,
        dni_alpha=args.dni_alpha,
        opset=args.opset,
        verify=args.verify,
    )
    print(f"Exported ONNX model to {result['output']} (key={result['param_key']}, opset={result['opset']})")
    if result["max_abs_diffs"]:
        formatted = ", ".join(f"{d:.2e}" for d in result["max_abs_diffs"])
        print(f"ONNX Runtime parity verified (max_abs_diff <= {PARITY_ATOL:.1e}): [{formatted}]")


if __name__ == "__main__":
    main()
