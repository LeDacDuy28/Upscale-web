"""Shared inference engine wrapping RealESRGANer and ONNX Runtime (Work item A14).

Supports:
- RealESRGAN_x4plus Student (KD: RRDBNet 48/16/24, netscale=4)
- RealESRGAN_x2plus Student (KD: RRDBNet 48/16/24, netscale=2)
- RealESRGAN_x4plus Teacher (Fine-tuned: RRDBNet 64/23/32, netscale=4)
- RealESRGAN_x4plus Original (Baseline: RRDBNet 64/23/32, netscale=4)
- Grayscale, RGB, RGBA (fast bicubic alpha default), and 16-bit images
- Bounded LRU model cache, feathered 2D overlap tile blending, DNI, TTA, and ONNX routing
- Deterministic mock fallback when USE_MOCK_ENGINE=1 or weights are not yet downloaded
"""

from __future__ import annotations

import logging
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_ROOT = REPO_ROOT / "research"
BASICSR_ROOT = RESEARCH_ROOT / "BasicSR"
REALESRGAN_ROOT = RESEARCH_ROOT / "Real-ESRGAN"
MODELS_ROOT = Path(os.getenv("MODELS_DIR", str(RESEARCH_ROOT / "models")))

DEFAULT_TILE_SIZE: int = int(os.getenv("DEFAULT_TILE_SIZE", "512"))
DEFAULT_TILE_PAD: int = 16
MODEL_CACHE_MAXSIZE: int = 2

DNI_PRESETS: dict[str, float] = {
    "natural": 0.3,
    "balanced": 0.7,
    "sharp": 1.0,
}

ONNX_PROVIDER_PRIORITY: tuple[str, ...] = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "OpenVINOExecutionProvider",
    "CPUExecutionProvider",
)

SUPPORTED_BACKENDS: tuple[str, ...] = ("auto", "pytorch", "onnx")

for _dep_path in (str(BASICSR_ROOT), str(REALESRGAN_ROOT)):
    if _dep_path not in sys.path and Path(_dep_path).exists():
        sys.path.insert(0, _dep_path)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Metadata and architecture definition for a registered upscaling model."""

    id: str
    name: str
    description: str
    scales: tuple[int, ...]
    num_feat: int
    num_block: int
    num_grow_ch: int
    netscale: int
    weight_relpath: str
    default_tile: int = DEFAULT_TILE_SIZE
    psnr_weight_relpath: Optional[str] = None
    onnx_relpath: Optional[str] = None


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "realesrgan_x4plus_student": ModelSpec(
        id="realesrgan_x4plus_student",
        name="Real-ESRGAN x4+ Student (KD)",
        description="Model nhẹ được chưng cất tri thức (RRDBNet 48/16/24) từ teacher, tối ưu tốc độ.",
        scales=(2, 4),
        num_feat=48,
        num_block=16,
        num_grow_ch=24,
        netscale=4,
        weight_relpath="realesrgan_x4plus_student/v1/net_g_ema.pth",
        default_tile=DEFAULT_TILE_SIZE,
        psnr_weight_relpath="realesrgan_x4plus_student/v1/net_g_psnr_ema.pth",
        onnx_relpath="realesrgan_x4plus_student/v1/model.onnx",
    ),
    "realesrgan_x2plus_student": ModelSpec(
        id="realesrgan_x2plus_student",
        name="Real-ESRGAN x2+ Student (KD)",
        description="Model nhẹ native x2 được chưng cất tri thức (RRDBNet 48/16/24), tối ưu phóng to 2x.",
        scales=(2,),
        num_feat=48,
        num_block=16,
        num_grow_ch=24,
        netscale=2,
        weight_relpath="realesrgan_x2plus_student/v1/net_g_ema.pth",
        default_tile=DEFAULT_TILE_SIZE,
        psnr_weight_relpath="realesrgan_x2plus_student/v1/net_g_psnr_ema.pth",
        onnx_relpath="realesrgan_x2plus_student/v1/model.onnx",
    ),
    "realesrgan_x4plus_teacher": ModelSpec(
        id="realesrgan_x4plus_teacher",
        name="Real-ESRGAN x4+ Teacher (Degradation)",
        description="Model teacher fine-tune với degradation nâng cao (RRDBNet 64/23/32).",
        scales=(2, 4),
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        netscale=4,
        weight_relpath="realesrgan_x4plus_teacher/v1/net_g_ema.pth",
        default_tile=DEFAULT_TILE_SIZE,
        onnx_relpath="realesrgan_x4plus_teacher/v1/model.onnx",
    ),
    "realesrgan_x4plus_original": ModelSpec(
        id="realesrgan_x4plus_original",
        name="Real-ESRGAN x4+ Original (Baseline)",
        description="Model RealESRGAN_x4plus gốc dùng để đối chiếu baseline.",
        scales=(2, 4),
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        netscale=4,
        weight_relpath="realesrgan_x4plus_original/v1/RealESRGAN_x4plus.pth",
        default_tile=DEFAULT_TILE_SIZE,
        onnx_relpath="realesrgan_x4plus_original/v1/model.onnx",
    ),
}

ProgressCallback = Callable[[int, str], None]
CacheKey = tuple[str, Optional[float], str, bool, int, int]

_MODEL_CACHE: OrderedDict[CacheKey, Any] = OrderedDict()
_MODEL_CACHE_LOCK = threading.RLock()
_ENGINE_REALESRGANER_CLS: Optional[type] = None


def clear_model_cache() -> None:
    """Evict all cached PyTorch/ONNX model runners."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()


def _cache_get(key: CacheKey) -> Any | None:
    with _MODEL_CACHE_LOCK:
        if key not in _MODEL_CACHE:
            return None
        _MODEL_CACHE.move_to_end(key)
        return _MODEL_CACHE[key]


def _cache_put(key: CacheKey, value: Any) -> None:
    with _MODEL_CACHE_LOCK:
        if key in _MODEL_CACHE:
            _MODEL_CACHE.move_to_end(key)
            _MODEL_CACHE[key] = value
            return
        while len(_MODEL_CACHE) >= MODEL_CACHE_MAXSIZE:
            _MODEL_CACHE.popitem(last=False)
        _MODEL_CACHE[key] = value


def list_available_models() -> list[dict]:
    """Return metadata for all registered models including local weight availability."""
    models = []
    for spec in MODEL_REGISTRY.values():
        weight_path = MODELS_ROOT / spec.weight_relpath
        onnx_path = MODELS_ROOT / spec.onnx_relpath if spec.onnx_relpath else weight_path.with_suffix(".onnx")
        item = asdict(spec)
        item["scales"] = list(spec.scales)
        item["weights_available"] = weight_path.is_file() or onnx_path.is_file()
        item["weight_path"] = str(weight_path)
        item["onnx_available"] = onnx_path.is_file()
        models.append(item)
    return models


def resolve_dni_alpha(
    dni_preset: Optional[str] = None,
    dni_alpha: Optional[float] = None,
) -> Optional[float]:
    """Resolve DNI alpha from explicit float or named preset (`natural`/`balanced`/`sharp`)."""
    if dni_alpha is not None:
        alpha = float(dni_alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"dni_alpha must be in [0.0, 1.0], got {dni_alpha}.")
        return alpha
    if dni_preset is not None:
        preset_key = dni_preset.lower()
        if preset_key not in DNI_PRESETS:
            raise ValueError(
                f"Unknown dni_preset '{dni_preset}'. Expected one of {list(DNI_PRESETS)}."
            )
        return DNI_PRESETS[preset_key]
    return None


def select_onnx_providers(available_providers: Optional[list[str]] = None) -> list[str]:
    """Select ONNX Runtime execution providers in strict hardware priority order."""
    if available_providers is None:
        import onnxruntime as ort

        available_providers = ort.get_available_providers()
    available_set = set(available_providers)
    selected = [provider for provider in ONNX_PROVIDER_PRIORITY if provider in available_set]
    return selected or ["CPUExecutionProvider"]


def _is_onnxruntime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401

        return True
    except ImportError:
        return False


def _resolve_psnr_weight_path(spec: ModelSpec, weight_path: Path) -> Optional[Path]:
    candidates: list[Path] = []
    if spec.psnr_weight_relpath:
        candidates.append(MODELS_ROOT / spec.psnr_weight_relpath)
    candidates.extend(
        [
            weight_path.parent / "net_g_psnr_ema.pth",
            weight_path.parent / "student_psnr_net_g_ema.pth",
            weight_path.parent / "net_g_psnr.pth",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _resolve_onnx_path(
    spec: ModelSpec,
    weight_path: Path,
    dni_preset: Optional[str] = None,
) -> Path:
    candidates: list[Path] = []
    if dni_preset:
        preset_key = dni_preset.lower()
        candidates.extend(
            [
                weight_path.parent / f"model_{preset_key}.onnx",
                weight_path.parent / f"{weight_path.stem}_{preset_key}.onnx",
            ]
        )
    if spec.onnx_relpath:
        candidates.append(MODELS_ROOT / spec.onnx_relpath)
    candidates.extend(
        [
            weight_path.with_suffix(".onnx"),
            weight_path.parent / "model.onnx",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _raised_cosine_1d_ramp(
    length: int,
    pad_px: int,
    has_prev: bool,
    has_next: bool,
) -> np.ndarray:
    """Build a 1D raised-cosine feathering window strictly positive in (0, 1]."""
    import numpy as np

    weights = np.ones(length, dtype=np.float32)
    if pad_px <= 0 or length <= 1:
        return weights

    overlap_px = 2 * pad_px
    left_len = min(overlap_px, length // 2 if has_next else length) if has_prev else 0
    right_len = min(overlap_px, length // 2 if has_prev else length) if has_next else 0

    if left_len > 0:
        t_left = (np.arange(left_len, dtype=np.float32) + 0.5) / float(left_len)
        weights[:left_len] = 0.5 * (1.0 - np.cos(math.pi * t_left))
    if right_len > 0:
        t_right = (np.arange(right_len, dtype=np.float32) + 0.5) / float(right_len)
        weights[length - right_len:] = 0.5 * (1.0 + np.cos(math.pi * t_right))
    return weights


def compute_feathered_tile_weight(
    tile_height: int,
    tile_width: int,
    pad_out_px: int,
    has_top: bool,
    has_bottom: bool,
    has_left: bool,
    has_right: bool,
) -> np.ndarray:
    """Compute 2D raised-cosine blending weights for an overlapping output tile."""
    import numpy as np

    wy = _raised_cosine_1d_ramp(tile_height, pad_out_px, has_prev=has_top, has_next=has_bottom)
    wx = _raised_cosine_1d_ramp(tile_width, pad_out_px, has_prev=has_left, has_next=has_right)
    return np.outer(wy, wx).astype(np.float32)


def _iter_tile_slices(
    height: int,
    width: int,
    tile_size: int,
    tile_pad: int,
) -> list[tuple[int, int, int, int, bool, bool, bool, bool]]:
    """Generate padded tile bounding boxes and neighbor flags across an image."""
    tiles_x = math.ceil(width / tile_size)
    tiles_y = math.ceil(height / tile_size)
    slices: list[tuple[int, int, int, int, bool, bool, bool, bool]] = []
    for y in range(tiles_y):
        for x in range(tiles_x):
            start_x = x * tile_size
            end_x = min(start_x + tile_size, width)
            start_y = y * tile_size
            end_y = min(start_y + tile_size, height)

            pad_x0 = max(start_x - tile_pad, 0)
            pad_x1 = min(end_x + tile_pad, width)
            pad_y0 = max(start_y - tile_pad, 0)
            pad_y1 = min(end_y + tile_pad, height)
            slices.append(
                (pad_y0, pad_y1, pad_x0, pad_x1, y > 0, y < tiles_y - 1, x > 0, x < tiles_x - 1)
            )
    return slices


def _get_engine_realesrganer_class() -> type:
    """Lazily construct `_EngineRealESRGANer(RealESRGANer)` to keep module import dependency-free."""
    global _ENGINE_REALESRGANER_CLS
    if _ENGINE_REALESRGANER_CLS is not None:
        return _ENGINE_REALESRGANER_CLS

    import cv2
    import numpy as np
    import torch
    from realesrgan import RealESRGANer

    class _EngineRealESRGANer(RealESRGANer):
        """RealESRGANer subclass with CPU feathered stitching, tile progress, and OOM propagation."""

        def tile_process(self, progress_callback: Optional[ProgressCallback] = None) -> None:
            batch, channel, height, width = self.img.shape
            output_height = height * self.scale
            output_width = width * self.scale

            # Stitch on CPU in float32 to avoid full-resolution GPU VRAM bloat and tile seams.
            output_acc = torch.zeros(
                (batch, channel, output_height, output_width),
                dtype=torch.float32,
                device="cpu",
            )
            weight_acc = torch.zeros(
                (1, 1, output_height, output_width),
                dtype=torch.float32,
                device="cpu",
            )

            tile_slices = _iter_tile_slices(height, width, self.tile_size, self.tile_pad)
            total = len(tile_slices)
            pad_out_px = self.tile_pad * self.scale

            for idx, (y0, y1, x0, x1, has_top, has_bottom, has_left, has_right) in enumerate(
                tile_slices, start=1
            ):
                input_tile = self.img[:, :, y0:y1, x0:x1]
                try:
                    with torch.no_grad():
                        output_tile = self.model(input_tile)
                except RuntimeError:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise

                out_y0, out_y1 = y0 * self.scale, y1 * self.scale
                out_x0, out_x1 = x0 * self.scale, x1 * self.scale

                weight_2d = compute_feathered_tile_weight(
                    tile_height=out_y1 - out_y0,
                    tile_width=out_x1 - out_x0,
                    pad_out_px=pad_out_px,
                    has_top=has_top,
                    has_bottom=has_bottom,
                    has_left=has_left,
                    has_right=has_right,
                )
                weight_tensor = torch.from_numpy(weight_2d)[None, None, :, :]
                tile_cpu = output_tile.detach().float().cpu()

                output_acc[:, :, out_y0:out_y1, out_x0:out_x1] += tile_cpu * weight_tensor
                weight_acc[:, :, out_y0:out_y1, out_x0:out_x1] += weight_tensor

                if progress_callback is not None:
                    pct = min(95, 15 + int((idx / total) * 80))
                    progress_callback(pct, f"Tile {idx}/{total}")

            self.output = output_acc / weight_acc.clamp_min(1e-6)

        @torch.no_grad()
        def enhance(
            self,
            img: np.ndarray,
            outscale: Optional[float] = None,
            alpha_upsampler: str = "bicubic",
            progress_callback: Optional[ProgressCallback] = None,
        ) -> tuple[np.ndarray, str]:
            h_input, w_input = img.shape[:2]
            is_uint16 = img.dtype == np.uint16
            max_range = 65535 if is_uint16 else 255
            img_norm = img.astype(np.float32) / max_range

            if img_norm.ndim == 2:
                img_mode = "L"
                img_rgb = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2RGB)
            elif img_norm.shape[2] == 4:
                img_mode = "RGBA"
                alpha = img_norm[:, :, 3]
                img_rgb = cv2.cvtColor(img_norm[:, :, :3], cv2.COLOR_BGR2RGB)
                if alpha_upsampler == "realesrgan":
                    alpha = cv2.cvtColor(alpha, cv2.COLOR_GRAY2RGB)
            else:
                img_mode = "RGB"
                img_rgb = cv2.cvtColor(img_norm, cv2.COLOR_BGR2RGB)

            self.pre_process(img_rgb)
            if self.tile_size > 0:
                self.tile_process(progress_callback=progress_callback)
            else:
                self.process()
                if progress_callback is not None:
                    progress_callback(95, "Tile 1/1")

            output_tensor = self.post_process()
            output_np = output_tensor.data.squeeze().float().cpu().clamp_(0, 1).numpy()
            output_bgr = np.transpose(output_np[[2, 1, 0], :, :], (1, 2, 0))
            if img_mode == "L":
                output_bgr = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2GRAY)

            if img_mode == "RGBA":
                if alpha_upsampler == "realesrgan":
                    self.pre_process(alpha)
                    if self.tile_size > 0:
                        self.tile_process(progress_callback=None)
                    else:
                        self.process()
                    alpha_tensor = self.post_process()
                    alpha_np = alpha_tensor.data.squeeze().float().cpu().clamp_(0, 1).numpy()
                    alpha_bgr = np.transpose(alpha_np[[2, 1, 0], :, :], (1, 2, 0))
                    output_alpha = cv2.cvtColor(alpha_bgr, cv2.COLOR_BGR2GRAY)
                else:
                    h_a, w_a = alpha.shape[:2]
                    interp = cv2.INTER_CUBIC if alpha_upsampler == "bicubic" else cv2.INTER_LINEAR
                    output_alpha = cv2.resize(
                        alpha, (w_a * self.scale, h_a * self.scale), interpolation=interp
                    )

                output_bgr = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2BGRA)
                output_bgr[:, :, 3] = output_alpha

            if is_uint16:
                output = (output_bgr * 65535.0).round().astype(np.uint16)
            else:
                output = (output_bgr * 255.0).round().astype(np.uint8)

            if outscale is not None and float(outscale) != float(self.scale):
                output = cv2.resize(
                    output,
                    (int(w_input * outscale), int(h_input * outscale)),
                    interpolation=cv2.INTER_LANCZOS4,
                )
            return output, img_mode

    _ENGINE_REALESRGANER_CLS = _EngineRealESRGANer
    return _ENGINE_REALESRGANER_CLS


class _OnnxUpscaler:
    """ONNX Runtime tiled upscaler matching RealESRGANer preprocessing & feathered stitching."""

    def __init__(
        self,
        onnx_path: Path,
        scale: int,
        tile: int = DEFAULT_TILE_SIZE,
        tile_pad: int = DEFAULT_TILE_PAD,
        pre_pad: int = 0,
    ) -> None:
        import onnxruntime as ort

        self.scale = scale
        self.tile_size = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.providers = select_onnx_providers()
        self.session = ort.InferenceSession(str(onnx_path), providers=self.providers)
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        self.output_name = self.session.get_outputs()[0].name
        self.input_is_fp16 = "float16" in str(input_meta.type).lower()

    def _run_batch(self, x_nchw: np.ndarray) -> np.ndarray:
        import numpy as np

        feed = x_nchw.astype(np.float16 if self.input_is_fp16 else np.float32, copy=False)
        out = self.session.run([self.output_name], {self.input_name: feed})[0]
        return out.astype(np.float32, copy=False)

    def _pre_pad_and_mod_pad(self, img_rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
        import numpy as np

        x = np.transpose(img_rgb, (2, 0, 1))[None, ...].astype(np.float32)
        if self.pre_pad > 0:
            x = np.pad(x, ((0, 0), (0, 0), (0, self.pre_pad), (0, self.pre_pad)), mode="reflect")

        mod_scale = 2 if self.scale == 2 else (4 if self.scale == 1 else None)
        mod_pad_h, mod_pad_w = 0, 0
        if mod_scale is not None:
            _, _, h, w = x.shape
            if h % mod_scale != 0:
                mod_pad_h = mod_scale - (h % mod_scale)
            if w % mod_scale != 0:
                mod_pad_w = mod_scale - (w % mod_scale)
            if mod_pad_h > 0 or mod_pad_w > 0:
                x = np.pad(x, ((0, 0), (0, 0), (0, mod_pad_h), (0, mod_pad_w)), mode="reflect")
        return x, mod_pad_h, mod_pad_w

    def _run_tiled(
        self,
        x_nchw: np.ndarray,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> np.ndarray:
        import numpy as np

        if self.tile_size <= 0:
            out = self._run_batch(x_nchw)
            if progress_callback is not None:
                progress_callback(95, "Tile 1/1")
            return out

        batch, channel, height, width = x_nchw.shape
        out_h, out_w = height * self.scale, width * self.scale
        output_acc = np.zeros((batch, channel, out_h, out_w), dtype=np.float32)
        weight_acc = np.zeros((1, 1, out_h, out_w), dtype=np.float32)

        tile_slices = _iter_tile_slices(height, width, self.tile_size, self.tile_pad)
        total = len(tile_slices)
        pad_out_px = self.tile_pad * self.scale

        for idx, (y0, y1, x0, x1, has_top, has_bottom, has_left, has_right) in enumerate(
            tile_slices, start=1
        ):
            out_tile = self._run_batch(x_nchw[:, :, y0:y1, x0:x1])
            oy0, oy1 = y0 * self.scale, y1 * self.scale
            ox0, ox1 = x0 * self.scale, x1 * self.scale
            w2d = compute_feathered_tile_weight(
                tile_height=oy1 - oy0,
                tile_width=ox1 - ox0,
                pad_out_px=pad_out_px,
                has_top=has_top,
                has_bottom=has_bottom,
                has_left=has_left,
                has_right=has_right,
            )[None, None, :, :]
            output_acc[:, :, oy0:oy1, ox0:ox1] += out_tile * w2d
            weight_acc[:, :, oy0:oy1, ox0:ox1] += w2d
            if progress_callback is not None:
                pct = min(95, 15 + int((idx / total) * 80))
                progress_callback(pct, f"Tile {idx}/{total}")

        return output_acc / np.maximum(weight_acc, 1e-6)

    def _infer_rgb_float(
        self,
        img_rgb: np.ndarray,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> np.ndarray:
        import numpy as np

        x_nchw, mod_pad_h, mod_pad_w = self._pre_pad_and_mod_pad(img_rgb)
        out = self._run_tiled(x_nchw, progress_callback=progress_callback)
        if mod_pad_h > 0 or mod_pad_w > 0:
            _, _, h_out, w_out = out.shape
            out = out[:, :, : h_out - mod_pad_h * self.scale, : w_out - mod_pad_w * self.scale]
        if self.pre_pad > 0:
            _, _, h_out, w_out = out.shape
            out = out[:, :, : h_out - self.pre_pad * self.scale, : w_out - self.pre_pad * self.scale]
        out_chw = np.clip(out[0], 0.0, 1.0)
        return np.transpose(out_chw[[2, 1, 0], :, :], (1, 2, 0))

    def enhance(
        self,
        img: np.ndarray,
        outscale: Optional[float] = None,
        alpha_upsampler: str = "bicubic",
        progress_callback: Optional[ProgressCallback] = None,
    ) -> tuple[np.ndarray, str]:
        import cv2
        import numpy as np

        h_input, w_input = img.shape[:2]
        is_uint16 = img.dtype == np.uint16
        max_range = 65535 if is_uint16 else 255
        img_norm = img.astype(np.float32) / max_range

        if img_norm.ndim == 2:
            img_mode = "L"
            img_rgb = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2RGB)
        elif img_norm.shape[2] == 4:
            img_mode = "RGBA"
            alpha = img_norm[:, :, 3]
            img_rgb = cv2.cvtColor(img_norm[:, :, :3], cv2.COLOR_BGR2RGB)
        else:
            img_mode = "RGB"
            img_rgb = cv2.cvtColor(img_norm, cv2.COLOR_BGR2RGB)

        output_bgr = self._infer_rgb_float(img_rgb, progress_callback=progress_callback)
        if img_mode == "L":
            output_bgr = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2GRAY)
        elif img_mode == "RGBA":
            if alpha_upsampler == "realesrgan":
                alpha_rgb = cv2.cvtColor(alpha, cv2.COLOR_GRAY2RGB)
                output_alpha = cv2.cvtColor(
                    self._infer_rgb_float(alpha_rgb), cv2.COLOR_BGR2GRAY
                )
            else:
                h_a, w_a = alpha.shape[:2]
                interp = cv2.INTER_CUBIC if alpha_upsampler == "bicubic" else cv2.INTER_LINEAR
                output_alpha = cv2.resize(
                    alpha, (w_a * self.scale, h_a * self.scale), interpolation=interp
                )
            output_bgr = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2BGRA)
            output_bgr[:, :, 3] = output_alpha

        if is_uint16:
            output = (output_bgr * 65535.0).round().astype(np.uint16)
        else:
            output = (output_bgr * 255.0).round().astype(np.uint8)

        if outscale is not None and float(outscale) != float(self.scale):
            output = cv2.resize(
                output,
                (int(w_input * outscale), int(h_input * outscale)),
                interpolation=cv2.INTER_LANCZOS4,
            )
        return output, img_mode


def _build_pytorch_upsampler(
    spec: ModelSpec,
    weight_path: Path,
    tile: int,
    tile_pad: int,
    fp16: bool,
    gpu_id: Optional[int],
    dni_alpha: Optional[float],
):
    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet

    net = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=spec.num_feat,
        num_block=spec.num_block,
        num_grow_ch=spec.num_grow_ch,
        scale=spec.netscale,
    )

    model_input: str | list[str] = str(weight_path)
    dni_weight: list[float] | None = None
    if dni_alpha is not None and dni_alpha < 1.0:
        psnr_path = _resolve_psnr_weight_path(spec, weight_path)
        if psnr_path is not None:
            model_input = [str(weight_path), str(psnr_path)]
            dni_weight = [dni_alpha, 1.0 - dni_alpha]
        else:
            logger.warning(
                "DNI requested (alpha=%.2f) for '%s' but PSNR checkpoint not found; using primary weights.",
                dni_alpha,
                spec.id,
            )

    use_half = fp16 and torch.cuda.is_available()
    upsampler_cls = _get_engine_realesrganer_class()
    return upsampler_cls(
        scale=spec.netscale,
        model_path=model_input,
        dni_weight=dni_weight,
        model=net,
        tile=tile,
        tile_pad=tile_pad,
        pre_pad=0,
        half=use_half,
        gpu_id=gpu_id,
    )


def _mock_upscale(
    img: np.ndarray,
    scale: float,
    tile: int,
    progress_callback: Optional[ProgressCallback] = None,
) -> np.ndarray:
    """Fast deterministic fallback upscaler for local dev / CI without GPU weights."""
    import cv2

    h, w = img.shape[:2]
    target_w = max(1, int(round(w * scale)))
    target_h = max(1, int(round(h * scale)))

    steps = max(2, math.ceil(max(h, w) / max(tile, 256)))
    for idx in range(steps):
        if progress_callback:
            pct = min(90, int(((idx + 1) / steps) * 85) + 5)
            progress_callback(pct, f"Mock tile {idx + 1}/{steps}")
        time.sleep(0.05)

    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_CUBIC)


def _run_with_tta(
    infer_fn: Callable[[np.ndarray], np.ndarray],
    img: np.ndarray,
) -> np.ndarray:
    """Apply 8x D4 symmetry Test-Time Augmentation (4 rotations x optional horizontal flip)."""
    import numpy as np

    is_uint16 = img.dtype == np.uint16
    acc: Optional[np.ndarray] = None
    count = 0

    for rot_k in range(4):
        for do_flip in (False, True):
            aug = np.rot90(img, rot_k)
            if do_flip:
                aug = np.fliplr(aug)
            out_aug = infer_fn(np.ascontiguousarray(aug)).astype(np.float32)
            if do_flip:
                out_aug = np.fliplr(out_aug)
            out_restored = np.rot90(out_aug, -rot_k)
            acc = out_restored if acc is None else (acc + out_restored)
            count += 1

    assert acc is not None
    averaged = acc / float(count)
    if is_uint16:
        return np.clip(np.rint(averaged), 0, 65535).astype(np.uint16)
    return np.clip(np.rint(averaged), 0, 255).astype(np.uint8)


def _read_image(image: Union[str, Path, np.ndarray]) -> np.ndarray:
    import cv2
    import numpy as np

    if isinstance(image, np.ndarray):
        return image
    path = str(image)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image from path: {path}")
    return img


def _select_backend_and_runner(
    spec: ModelSpec,
    *,
    backend: str,
    dni_preset: Optional[str],
    dni_alpha: Optional[float],
    fp16: bool,
    tile: int,
    tile_pad: int,
    gpu_id: Optional[int],
    progress_callback: Optional[ProgressCallback],
) -> tuple[str, Any]:
    weight_path = MODELS_ROOT / spec.weight_relpath
    onnx_path = _resolve_onnx_path(spec, weight_path, dni_preset=dni_preset)
    ort_ready = _is_onnxruntime_available()

    use_onnx = False
    use_pytorch = False
    if backend == "onnx":
        use_onnx = onnx_path.is_file() and ort_ready
    elif backend == "pytorch":
        use_pytorch = weight_path.is_file()
    else:  # auto
        dni_compatible_onnx = (
            dni_alpha is None
            or dni_alpha == 1.0
            or (dni_preset is not None and dni_preset.lower() in onnx_path.stem.lower())
        )
        if onnx_path.is_file() and ort_ready and dni_compatible_onnx:
            use_onnx = True
        elif weight_path.is_file():
            use_pytorch = True

    if not use_onnx and not use_pytorch:
        return "mock", None

    resolved_backend = "onnx" if use_onnx else "pytorch"
    cache_key: CacheKey = (spec.id, dni_alpha, resolved_backend, fp16, tile, tile_pad)
    cached = _cache_get(cache_key)
    if cached is not None:
        return resolved_backend, cached

    if progress_callback:
        progress_callback(15, f"Loading model {spec.name} ({resolved_backend})")

    if use_onnx:
        runner: Any = _OnnxUpscaler(
            onnx_path=onnx_path,
            scale=spec.netscale,
            tile=tile,
            tile_pad=tile_pad,
            pre_pad=0,
        )
    else:
        runner = _build_pytorch_upsampler(
            spec=spec,
            weight_path=weight_path,
            tile=tile,
            tile_pad=tile_pad,
            fp16=fp16,
            gpu_id=gpu_id,
            dni_alpha=dni_alpha,
        )

    _cache_put(cache_key, runner)
    return resolved_backend, runner


def upscale(
    image: Union[str, Path, np.ndarray],
    output_path: Optional[Union[str, Path]] = None,
    model_name: str = "realesrgan_x4plus_student",
    scale: float = 4.0,
    tile: Optional[int] = None,
    fp16: bool = True,
    gpu_id: Optional[int] = None,
    progress_callback: Optional[ProgressCallback] = None,
    tile_pad: int = DEFAULT_TILE_PAD,
    dni_preset: Optional[str] = None,
    dni_alpha: Optional[float] = None,
    alpha_upsampler: str = "bicubic",
    tta: bool = False,
    backend: str = "auto",
) -> tuple[np.ndarray, dict]:
    """Upscale an image using the selected model.

    Handles grayscale, RGB, RGBA (fast bicubic alpha default), and 16-bit images.
    Returns `(output_array, metadata_dict)`.
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list(MODEL_REGISTRY.keys())}"
        )
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unknown backend '{backend}'. Expected one of {list(SUPPORTED_BACKENDS)}."
        )

    spec = MODEL_REGISTRY[model_name]
    if float(scale) not in {float(s) for s in spec.scales}:
        raise ValueError(f"Scale {scale} not supported by {model_name}. Supported: {spec.scales}")

    resolved_alpha = resolve_dni_alpha(dni_preset=dni_preset, dni_alpha=dni_alpha)
    effective_tile = spec.default_tile if tile is None else int(tile)

    if progress_callback:
        progress_callback(5, "Loading image")

    img = _read_image(image)
    h_in, w_in = img.shape[:2]
    force_mock = os.getenv("USE_MOCK_ENGINE", "0").lower() in ("1", "true", "yes")

    t0 = time.perf_counter()
    if force_mock:
        backend_used = "mock"
        runner = None
    else:
        backend_used, runner = _select_backend_and_runner(
            spec,
            backend=backend,
            dni_preset=dni_preset,
            dni_alpha=resolved_alpha,
            fp16=fp16,
            tile=effective_tile,
            tile_pad=tile_pad,
            gpu_id=gpu_id,
            progress_callback=progress_callback,
        )

    used_mock = backend_used == "mock"
    if used_mock:
        if not force_mock:
            logger.warning(
                "Weights for '%s' not found under '%s'; falling back to mock bicubic upscale.",
                model_name,
                MODELS_ROOT,
            )
        def _infer(arr: np.ndarray) -> np.ndarray:
            return _mock_upscale(arr, scale=scale, tile=effective_tile, progress_callback=progress_callback)
    else:
        def _infer(arr: np.ndarray) -> np.ndarray:
            out_arr, _ = runner.enhance(
                arr,
                outscale=scale,
                alpha_upsampler=alpha_upsampler,
                progress_callback=progress_callback,
            )
            return out_arr

    output = _run_with_tta(_infer, img) if tta else _infer(img)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    if output_path is not None:
        import cv2

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_p), output):
            raise IOError(f"Failed to write output image to {out_p}")

    if progress_callback:
        progress_callback(100, "Done")

    h_out, w_out = output.shape[:2]
    meta = {
        "model": model_name,
        "scale": scale,
        "tile": effective_tile,
        "tile_pad": tile_pad,
        "mock": used_mock,
        "backend": backend_used,
        "dni_alpha": resolved_alpha,
        "tta": tta,
        "alpha_upsampler": alpha_upsampler,
        "input_size": [w_in, h_in],
        "output_size": [w_out, h_out],
        "processing_time_ms": elapsed_ms,
    }
    return output, meta


def __getattr__(name: str) -> Any:
    if name == "_EngineRealESRGANer":
        return _get_engine_realesrganer_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
