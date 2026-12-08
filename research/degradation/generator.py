"""Single Source of Truth (SSOT) realistic degradation generator.

Consolidates ``RealisticDegradationGenerator_RealESRGAN.py`` (v1) and ``v2`` presets
into a deterministic, mathematically sound, float32 ``[0, 1]`` pipeline (``v3_fixed``)
while preserving a ``legacy_v1`` profile for backward-compatibility ablations.

Pure-Python helpers (:func:`normalize_blur_probs`, :func:`compute_image_seed`,
:func:`build_random_steps`, :meth:`DegradationConfig.from_yaml`) avoid top-level
``cv2`` / ``scipy`` / ``numpy`` imports so lightweight unit tests run cleanly.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
try:
    from enum import StrEnum
except ImportError:  # Python 3.10 compatibility
    from enum import Enum

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)
import hashlib
import json
import logging
import math
from multiprocessing import Pool, cpu_count
import os
from pathlib import Path
import random
import shutil
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import numpy as np


LOGGER = logging.getLogger(__name__)

IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
DEFAULT_BLUR_TYPES: tuple[str, ...] = (
    "gaussian",
    "aniso",
    "generalized",
    "motion",
    "defocus",
    "sinc",
)
DEFAULT_RESIZE_METHODS: tuple[str, ...] = ("area", "bilinear", "bicubic")
DEFAULT_NOISE_TYPES: tuple[str, ...] = ("shot_read", "gaussian", "poisson", "sp", "mixed")


class OrderMode(StrEnum):
    """Execution domain for Pass 1 blur relative to downsampling."""

    BLUR_FIRST = "blur_first"
    LR_DOMAIN = "lr_domain"


class BlurType(StrEnum):
    """Supported PSF blur kernel families."""

    GAUSSIAN = "gaussian"
    ANISO = "aniso"
    GENERALIZED = "generalized"
    MOTION = "motion"
    DEFOCUS = "defocus"
    SINC = "sinc"


class NoiseType(StrEnum):
    """Supported continuous/discrete sensor noise families."""

    SHOT_READ = "shot_read"
    GAUSSIAN = "gaussian"
    POISSON = "poisson"
    SALT_PEPPER = "sp"
    MIXED = "mixed"


def normalize_blur_probs(
    blur_probs: Sequence[float],
    expected_len: int | None = None,
) -> tuple[float, ...]:
    """Validate and normalize blur sampling probabilities to sum to 1.0 (B13).

    Args:
        blur_probs: Non-negative finite sampling weights.
        expected_len: Optional required length matching ``blur_types``.

    Returns:
        Normalized tuple whose elements sum to ``1.0``.

    Raises:
        ValueError: If empty, wrong length, negative, non-finite, or total <= 0.
    """
    probs = [float(p) for p in blur_probs]
    if not probs:
        raise ValueError("blur_probs must not be empty.")
    if expected_len is not None and len(probs) != expected_len:
        raise ValueError(
            f"blur_probs length ({len(probs)}) does not match expected_len ({expected_len})."
        )
    if any((not math.isfinite(p) or p < 0.0) for p in probs):
        raise ValueError(f"blur_probs must be finite and non-negative, got {probs!r}.")
    total = math.fsum(probs)
    if total <= 0.0:
        raise ValueError(f"blur_probs must sum to a positive value, got {total}.")

    normalized = [p / total for p in probs]
    # Correct floating-point ULP drift on the largest entry so sum == 1.0 tightly.
    drift = 1.0 - math.fsum(normalized)
    if drift != 0.0:
        max_idx = max(range(len(normalized)), key=normalized.__getitem__)
        normalized[max_idx] += drift
    return tuple(normalized)


def compute_image_seed(global_seed: int, rel_posix: str) -> int:
    """Derive a deterministic 64-bit per-image seed immune to worker ordering (B12).

    Uses SHA-256 over ``f"{global_seed}:{rel_posix}"`` with POSIX forward slashes so
    Windows and Linux produce identical seeds regardless of ``fork()`` or pool scheduling.
    """
    normalized_rel = rel_posix.replace("\\", "/")
    digest = hashlib.sha256(f"{global_seed}:{normalized_rel}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _parse_scalar_yaml_value(raw: str) -> Any:
    """Parse a minimal YAML scalar or inline list when PyYAML is unavailable."""
    value = raw.strip()
    if not value or value in {"~", "null", "None"}:
        return None
    low = value.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar_yaml_value(part) for part in inner.split(",")]
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Load a flat/shallow YAML config mapping using PyYAML or a stdlib fallback."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        loaded = yaml.safe_load(text) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}.")
        return loaded
    except ModuleNotFoundError:
        data: dict[str, Any] = {}
        current_list_key: str | None = None
        for raw_line in text.splitlines():
            stripped = raw_line.split("#", 1)[0].strip()
            if not stripped:
                continue
            if stripped.startswith("- ") and current_list_key is not None:
                data[current_list_key].append(_parse_scalar_yaml_value(stripped[2:]))
                continue
            if ":" not in stripped:
                raise ValueError(f"Cannot parse YAML line without PyYAML: {raw_line!r}")
            key, rest = stripped.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            if not rest:
                data[key] = []
                current_list_key = key
            else:
                data[key] = _parse_scalar_yaml_value(rest)
                current_list_key = None
        return data


def _as_float_pair(values: Sequence[float], name: str) -> tuple[float, float]:
    if len(values) != 2:
        raise ValueError(f"{name} must have 2 elements, got {values!r}.")
    lo, hi = float(values[0]), float(values[1])
    if lo > hi:
        raise ValueError(f"{name} lower bound {lo} exceeds upper bound {hi}.")
    return (lo, hi)


def _as_int_pair(values: Sequence[int], name: str) -> tuple[int, int]:
    if len(values) != 2:
        raise ValueError(f"{name} must have 2 elements, got {values!r}.")
    lo, hi = int(values[0]), int(values[1])
    if lo > hi:
        raise ValueError(f"{name} lower bound {lo} exceeds upper bound {hi}.")
    return (lo, hi)


@dataclass(frozen=True, slots=True)
class DegradationConfig:
    """Immutable configuration for realistic SR degradation synthesis."""

    name: str = "v3_fixed_x4"
    scale: int = 4
    order_mode: OrderMode = OrderMode.BLUR_FIRST
    enable_second_pass: bool = True

    # Pass 1 probabilities
    resize_prob: float = 1.0
    blur_prob: float = 0.85
    noise_prob: float = 0.90
    camera_noise_prob: float = 0.70
    compression_prob: float = 0.90

    # Pass 2 probabilities
    blur_prob2: float = 0.65
    noise_prob2: float = 0.75
    camera_noise_prob2: float = 0.45
    compression_prob2: float = 0.85

    # Blur settings
    blur_kernel_size: int = 21
    blur_types: tuple[str, ...] = DEFAULT_BLUR_TYPES
    blur_probs: tuple[float, ...] = (0.30, 0.15, 0.10, 0.15, 0.15, 0.15)
    gaussian_sigma_range: tuple[float, float] = (0.2, 3.0)
    gaussian_sigma_range2: tuple[float, float] = (0.2, 1.5)
    generalized_beta_range: tuple[float, float] = (0.5, 4.0)
    motion_degree_range: tuple[int, int] = (5, 25)
    defocus_radius_range: tuple[int, int] = (1, 7)
    sinc_kernel_range: tuple[int, int] = (7, 21)
    sinc_cutoff_range: tuple[float, float] = (math.pi / 3.0, math.pi)

    # Resize settings (INTER_NEAREST intentionally excluded)
    resize_methods: tuple[str, ...] = DEFAULT_RESIZE_METHODS

    # Noise settings (applied in continuous float32 [0, 1])
    noise_types: tuple[str, ...] = DEFAULT_NOISE_TYPES
    noise_type_probs: tuple[float, ...] = (0.35, 0.30, 0.15, 0.05, 0.15)
    noise_sigma_range: tuple[float, float] = (1.0, 25.0)
    noise_sigma_range2: tuple[float, float] = (1.0, 15.0)
    gray_noise_prob: float = 0.40
    poisson_scale_range: tuple[float, float] = (0.05, 2.5)
    poisson_scale_range2: tuple[float, float] = (0.05, 2.0)
    shot_sigma_range: tuple[float, float] = (0.005, 0.04)
    read_sigma_range: tuple[float, float] = (0.002, 0.025)
    sp_prob_range: tuple[float, float] = (0.0005, 0.004)

    # Camera chromatic aberration + pattern read noise
    chromatic_shift_prob: float = 0.35
    chromatic_shift_range: tuple[int, int] = (1, 2)
    sensor_pattern_prob: float = 0.30
    sensor_pattern_sigma_range: tuple[float, float] = (0.5, 2.5)

    # Compression settings (JPEG + WebP)
    webp_prob: float = 0.30
    jpeg_quality_range: tuple[int, int] = (45, 95)
    jpeg_quality_range2: tuple[int, int] = (40, 90)
    webp_quality_range: tuple[int, float] | tuple[int, int] = (40, 95)
    webp_quality_range2: tuple[int, int] = (35, 90)

    def __post_init__(self) -> None:
        if self.scale < 1:
            raise ValueError(f"scale must be >= 1, got {self.scale}.")
        if self.blur_kernel_size < 3 or self.blur_kernel_size % 2 == 0:
            raise ValueError(f"blur_kernel_size must be odd >= 3, got {self.blur_kernel_size}.")
        if not 0.0 <= self.webp_prob <= 1.0:
            raise ValueError(f"webp_prob must be in [0, 1], got {self.webp_prob}.")
        if not 0.0 <= self.gray_noise_prob <= 1.0:
            raise ValueError(f"gray_noise_prob must be in [0, 1], got {self.gray_noise_prob}.")
        if not self.resize_methods:
            raise ValueError("resize_methods must not be empty.")

        object.__setattr__(self, "order_mode", OrderMode(self.order_mode))
        object.__setattr__(self, "blur_types", tuple(str(t) for t in self.blur_types))
        object.__setattr__(
            self,
            "blur_probs",
            normalize_blur_probs(self.blur_probs, expected_len=len(self.blur_types)),
        )
        object.__setattr__(self, "resize_methods", tuple(str(m) for m in self.resize_methods))
        object.__setattr__(self, "noise_types", tuple(str(t) for t in self.noise_types))
        object.__setattr__(
            self,
            "noise_type_probs",
            normalize_blur_probs(self.noise_type_probs, expected_len=len(self.noise_types)),
        )
        object.__setattr__(
            self, "gaussian_sigma_range", _as_float_pair(self.gaussian_sigma_range, "gaussian_sigma_range")
        )
        object.__setattr__(
            self, "gaussian_sigma_range2", _as_float_pair(self.gaussian_sigma_range2, "gaussian_sigma_range2")
        )
        object.__setattr__(
            self, "generalized_beta_range", _as_float_pair(self.generalized_beta_range, "generalized_beta_range")
        )
        object.__setattr__(
            self, "motion_degree_range", _as_int_pair(self.motion_degree_range, "motion_degree_range")
        )
        object.__setattr__(
            self, "defocus_radius_range", _as_int_pair(self.defocus_radius_range, "defocus_radius_range")
        )
        object.__setattr__(
            self, "sinc_kernel_range", _as_int_pair(self.sinc_kernel_range, "sinc_kernel_range")
        )
        object.__setattr__(
            self, "sinc_cutoff_range", _as_float_pair(self.sinc_cutoff_range, "sinc_cutoff_range")
        )
        object.__setattr__(
            self, "noise_sigma_range", _as_float_pair(self.noise_sigma_range, "noise_sigma_range")
        )
        object.__setattr__(
            self, "noise_sigma_range2", _as_float_pair(self.noise_sigma_range2, "noise_sigma_range2")
        )
        object.__setattr__(
            self, "poisson_scale_range", _as_float_pair(self.poisson_scale_range, "poisson_scale_range")
        )
        object.__setattr__(
            self, "poisson_scale_range2", _as_float_pair(self.poisson_scale_range2, "poisson_scale_range2")
        )
        object.__setattr__(
            self, "shot_sigma_range", _as_float_pair(self.shot_sigma_range, "shot_sigma_range")
        )
        object.__setattr__(
            self, "read_sigma_range", _as_float_pair(self.read_sigma_range, "read_sigma_range")
        )
        object.__setattr__(self, "sp_prob_range", _as_float_pair(self.sp_prob_range, "sp_prob_range"))
        object.__setattr__(
            self, "chromatic_shift_range", _as_int_pair(self.chromatic_shift_range, "chromatic_shift_range")
        )
        object.__setattr__(
            self,
            "sensor_pattern_sigma_range",
            _as_float_pair(self.sensor_pattern_sigma_range, "sensor_pattern_sigma_range"),
        )
        object.__setattr__(
            self, "jpeg_quality_range", _as_int_pair(self.jpeg_quality_range, "jpeg_quality_range")
        )
        object.__setattr__(
            self, "jpeg_quality_range2", _as_int_pair(self.jpeg_quality_range2, "jpeg_quality_range2")
        )
        object.__setattr__(
            self, "webp_quality_range", _as_int_pair(self.webp_quality_range, "webp_quality_range")
        )
        object.__setattr__(
            self, "webp_quality_range2", _as_int_pair(self.webp_quality_range2, "webp_quality_range2")
        )

    @property
    def scale_factor(self) -> float:
        """Inverse downscale factor (e.g., ``0.25`` for ``scale=4``)."""
        return 1.0 / float(self.scale)

    def config_sha256(self) -> str:
        """Return deterministic SHA-256 hash of the normalized configuration."""
        payload = json.dumps(asdict(self), sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_yaml(cls, path: str | Path) -> DegradationConfig:
        """Load and validate a :class:`DegradationConfig` from a YAML file."""
        yaml_path = Path(path)
        raw = _load_yaml_mapping(yaml_path)
        # Support legacy key alias 'jpeg_prob' -> 'compression_prob'
        if "jpeg_prob" in raw and "compression_prob" not in raw:
            raw["compression_prob"] = raw.pop("jpeg_prob")
        if "jpeg_prob2" in raw and "compression_prob2" not in raw:
            raw["compression_prob2"] = raw.pop("jpeg_prob2")
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_preset(cls, name: str) -> DegradationConfig:
        """Load a built-in preset from ``research/degradation/configs/<name>.yaml``."""
        preset_map = {
            "v3_fixed_x4": "v3_fixed_x4.yaml",
            "v3_fixed_x2": "v3_fixed_x2.yaml",
            "legacy_v1_x4": "legacy_v1_x4.yaml",
            "legacy_v1": "legacy_v1_x4.yaml",
        }
        if name not in preset_map:
            raise ValueError(f"Unknown preset {name!r}. Choose from {sorted(preset_map)}.")
        config_path = Path(__file__).resolve().parent / "configs" / preset_map[name]
        if config_path.exists():
            return cls.from_yaml(config_path)
        if name == "v3_fixed_x2":
            return cls(name="v3_fixed_x2", scale=2, blur_kernel_size=15)
        if name in {"legacy_v1_x4", "legacy_v1"}:
            return cls(
                name="legacy_v1_x4",
                scale=4,
                order_mode=OrderMode.LR_DOMAIN,
                webp_prob=0.0,
                noise_types=("gaussian", "poisson", "sp", "mixed"),
                noise_type_probs=(0.25, 0.25, 0.25, 0.25),
                blur_probs=(0.30, 0.15, 0.10, 0.20, 0.15, 0.20),
            )
        return cls()


def build_random_steps(
    config: DegradationConfig,
    py_rng: random.Random,
    *,
    is_second_pass: bool = False,
) -> list[str]:
    """Sample and shuffle degradation pipeline steps (fixes B1).

    In Pass 1:
    - ``blur_first`` places optional ``'blur'`` before ``'resize'`` (HR optical PSF),
      then shuffles post-resize steps (``noise``, ``camera_noise``, ``compression``).
    - ``lr_domain`` places ``'resize'`` first, then shuffles a concrete copy of
      all remaining steps in-place (fixing v1/v2's discarded slice shuffle bug).

    In Pass 2:
    - ``'resize'`` is omitted and all sampled steps are shuffled in-place.
    """
    blur_p = config.blur_prob2 if is_second_pass else config.blur_prob
    noise_p = config.noise_prob2 if is_second_pass else config.noise_prob
    cam_p = config.camera_noise_prob2 if is_second_pass else config.camera_noise_prob
    comp_p = config.compression_prob2 if is_second_pass else config.compression_prob

    sampled: list[str] = []
    if py_rng.random() < blur_p:
        sampled.append("blur")
    if py_rng.random() < noise_p:
        sampled.append("noise")
    if py_rng.random() < cam_p:
        sampled.append("camera_noise")
    if py_rng.random() < comp_p:
        sampled.append("compression")

    if is_second_pass:
        steps = list(sampled)
        py_rng.shuffle(steps)
        return steps

    if config.order_mode == OrderMode.BLUR_FIRST:
        prefix = ["blur"] if "blur" in sampled else []
        tail = [step for step in sampled if step != "blur"]
        py_rng.shuffle(tail)
        return [*prefix, "resize", *tail]

    tail = list(sampled)
    py_rng.shuffle(tail)
    return ["resize", *tail]


# ---------------------------------------------------------------------------
# Mathematical Kernel & DSP Implementations (Lazy-importing NumPy / SciPy / cv2)
# ---------------------------------------------------------------------------


def _bessel_j1(z: "np.ndarray") -> "np.ndarray":
    """Compute Bessel J1(z) via scipy.special.j1 with accurate NumPy fallback."""
    import numpy as np

    try:
        from scipy import special

        return special.j1(z)
    except ModuleNotFoundError:
        z_arr = np.asarray(z, dtype=np.float64)
        out = np.empty_like(z_arr, dtype=np.float64)
        small = np.abs(z_arr) <= 8.0

        # Power series for |z| <= 8 (converges past machine epsilon by m=24)
        zs = z_arr[small]
        half_z = 0.5 * zs
        term = half_z.copy()
        acc = term.copy()
        half_z_sq = half_z * half_z
        for m in range(1, 26):
            term = -term * half_z_sq / (m * (m + 1))
            acc = acc + term
        out[small] = acc

        # Hankel asymptotic expansion for |z| > 8 (error < 1e-9)
        zl = np.abs(z_arr[~small])
        if zl.size:
            theta = zl - 0.75 * np.pi
            mu = 4.0
            inv8z = 1.0 / (8.0 * zl)
            p1 = 1.0 + (mu - 1.0) * (mu - 9.0) * 0.5 * (inv8z**2) * (
                1.0 - (mu - 25.0) * (mu - 49.0) / 12.0 * (inv8z**2)
            )
            q1 = (mu - 1.0) * inv8z * (1.0 - (mu - 9.0) * (mu - 25.0) / 6.0 * (inv8z**2))
            vals = np.sqrt(2.0 / (np.pi * zl)) * (p1 * np.cos(theta) - q1 * np.sin(theta))
            out[~small] = np.where(z_arr[~small] < 0, -vals, vals)
        return out


def make_circular_sinc_kernel(cutoff: float, kernel_size: int) -> "np.ndarray":
    """Construct a 2D circularly symmetric ideal lowpass Bessel J1 kernel (B9).

    Formula: ``h(r) = cutoff * J1(cutoff * r) / (2 * pi * r)``, ``h(0) = cutoff^2 / (4 * pi)``.
    Enforces odd ``kernel_size >= 7`` to avoid identity (k=7 separable bug) and Nyquist aliasing.
    """
    import numpy as np

    if kernel_size < 7 or kernel_size % 2 == 0:
        raise ValueError(f"Sinc kernel_size must be odd >= 7, got {kernel_size}.")
    if not (0.0 < cutoff <= math.pi + 1e-6):
        raise ValueError(f"cutoff must be in (0, pi], got {cutoff}.")

    center = (kernel_size - 1) / 2.0
    ax = np.arange(kernel_size, dtype=np.float64) - center
    xx, yy = np.meshgrid(ax, ax)
    radius = np.sqrt(xx**2 + yy**2)

    kernel = np.empty_like(radius, dtype=np.float64)
    nonzero = radius > 0.0
    r_nz = radius[nonzero]
    kernel[nonzero] = cutoff * _bessel_j1(cutoff * r_nz) / (2.0 * np.pi * r_nz)
    kernel[~nonzero] = (cutoff**2) / (4.0 * np.pi)

    total = float(kernel.sum())
    if total <= 1e-12:
        raise RuntimeError("Degenerate sinc kernel sum <= 1e-12.")
    return (kernel / total).astype(np.float32)


def make_motion_blur_kernel(degree: int, angle_deg: float) -> "np.ndarray":
    """Create a zero-shift odd-sized Hamming motion blur PSF on a padded canvas (B10)."""
    import cv2
    import numpy as np

    odd_deg = int(degree)
    if odd_deg < 3:
        odd_deg = 3
    if odd_deg % 2 == 0:
        odd_deg += 1

    canvas_size = math.ceil(math.sqrt(2.0) * odd_deg)
    if canvas_size % 2 == 0:
        canvas_size += 1

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    pad = (canvas_size - odd_deg) // 2
    line_weights = np.hamming(odd_deg).astype(np.float32)
    canvas[pad : pad + odd_deg, pad : pad + odd_deg] = np.diag(line_weights)

    center = ((canvas_size - 1) / 2.0, (canvas_size - 1) / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    rotated = cv2.warpAffine(
        canvas,
        rot_mat,
        (canvas_size, canvas_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    total = float(rotated.sum())
    if total <= 1e-12:
        fallback = np.zeros((canvas_size, canvas_size), dtype=np.float32)
        fallback[canvas_size // 2, canvas_size // 2] = 1.0
        return fallback
    return (rotated / total).astype(np.float32)


def make_defocus_disk_kernel(radius: int | float) -> "np.ndarray":
    """Create a circular pillbox defocus PSF ``1[x^2 + y^2 <= R^2]`` (B10)."""
    import numpy as np

    r = float(radius)
    if r <= 0.0:
        raise ValueError(f"Defocus radius must be > 0, got {radius}.")
    half = max(1, math.ceil(r))
    ax = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    disk = ((xx**2 + yy**2) <= (r**2)).astype(np.float64)
    total = float(disk.sum())
    if total <= 0.0:
        disk[half, half] = 1.0
        total = 1.0
    return (disk / total).astype(np.float32)


def make_elliptical_gaussian_kernel(
    kernel_size: int,
    sigma_x: float,
    sigma_y: float,
    angle_rad: float,
    beta: float = 1.0,
) -> "np.ndarray":
    """Create continuous 2D elliptical Gaussian / generalized Gaussian kernel (B10).

    Formula: ``exp(-0.5 * (v^T Sigma^-1 v)^beta)``, where ``beta=1.0`` recovers
    the bivariate anisotropic/isotropic Gaussian.
    """
    import numpy as np

    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd >= 3, got {kernel_size}.")
    half = kernel_size // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    grid = np.stack([xx, yy], axis=-1)

    cos_t = math.cos(angle_rad)
    sin_t = math.sin(angle_rad)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    inv_diag = np.array([[1.0 / (sigma_x**2), 0.0], [0.0, 1.0 / (sigma_y**2)]], dtype=np.float64)
    inv_sigma = rot @ inv_diag @ rot.T

    quad = np.einsum("ijk,kl,ijl->ij", grid, inv_sigma, grid)
    kernel = np.exp(-0.5 * np.power(np.maximum(quad, 0.0), float(beta)))
    total = float(kernel.sum())
    if total <= 1e-12:
        fallback = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        fallback[half, half] = 1.0
        return fallback
    return (kernel / total).astype(np.float32)


def _float_to_uint8(img_f32: "np.ndarray") -> "np.ndarray":
    import numpy as np

    return np.rint(np.clip(img_f32, 0.0, 1.0) * 255.0).astype(np.uint8)


def _uint8_to_float(img_u8: "np.ndarray") -> "np.ndarray":
    import numpy as np

    return np.clip(img_u8.astype(np.float32) / 255.0, 0.0, 1.0)


def _pick_odd_in_range(py_rng: random.Random, lo: int, hi: int) -> int:
    odd_lo = lo if lo % 2 == 1 else lo + 1
    odd_hi = hi if hi % 2 == 1 else hi - 1
    if odd_lo > odd_hi:
        return max(3, odd_lo)
    candidates = list(range(odd_lo, odd_hi + 1, 2))
    return py_rng.choice(candidates)


class RealisticDegradationGenerator:
    """Deterministic SSOT image degradation pipeline (``v3_fixed`` & ``legacy_v1``)."""

    def __init__(self, config: DegradationConfig | str | Path | None = None) -> None:
        if config is None:
            self.config = DegradationConfig()
        elif isinstance(config, DegradationConfig):
            self.config = config
        elif isinstance(config, Path) or (isinstance(config, str) and config.endswith((".yaml", ".yml"))):
            self.config = DegradationConfig.from_yaml(config)
        else:
            self.config = DegradationConfig.from_preset(str(config))

    def _random_resize(
        self,
        img_f32: "np.ndarray",
        target_w: int,
        target_h: int,
        py_rng: random.Random,
    ) -> "np.ndarray":
        import cv2
        import numpy as np

        interp_map = {
            "area": cv2.INTER_AREA,
            "bilinear": cv2.INTER_LINEAR,
            "bicubic": cv2.INTER_CUBIC,
        }
        method_name = py_rng.choice(self.config.resize_methods)
        method = interp_map.get(method_name, cv2.INTER_BICUBIC)
        resized = cv2.resize(img_f32, (target_w, target_h), interpolation=method)
        return np.clip(resized, 0.0, 1.0).astype(np.float32)

    def _add_blur(
        self,
        img_f32: "np.ndarray",
        py_rng: random.Random,
        *,
        is_second: bool = False,
    ) -> "np.ndarray":
        import cv2
        import numpy as np

        cfg = self.config
        blur_type = py_rng.choices(cfg.blur_types, weights=cfg.blur_probs, k=1)[0]
        sigma_range = cfg.gaussian_sigma_range2 if is_second else cfg.gaussian_sigma_range
        ksize = _pick_odd_in_range(py_rng, 7, cfg.blur_kernel_size)

        if blur_type == BlurType.GAUSSIAN:
            sigma = py_rng.uniform(*sigma_range)
            kernel = make_elliptical_gaussian_kernel(ksize, sigma, sigma, 0.0, beta=1.0)
        elif blur_type == BlurType.ANISO:
            sigma_x = py_rng.uniform(*sigma_range)
            sigma_y = py_rng.uniform(*sigma_range)
            angle = py_rng.uniform(-math.pi, math.pi)
            kernel = make_elliptical_gaussian_kernel(ksize, sigma_x, sigma_y, angle, beta=1.0)
        elif blur_type == BlurType.GENERALIZED:
            sigma_x = py_rng.uniform(*sigma_range)
            sigma_y = py_rng.uniform(*sigma_range)
            angle = py_rng.uniform(-math.pi, math.pi)
            if py_rng.random() < 0.5:
                beta = py_rng.uniform(cfg.generalized_beta_range[0], 1.0)
            else:
                beta = py_rng.uniform(1.0, cfg.generalized_beta_range[1])
            kernel = make_elliptical_gaussian_kernel(ksize, sigma_x, sigma_y, angle, beta=beta)
        elif blur_type == BlurType.MOTION:
            degree = _pick_odd_in_range(py_rng, *cfg.motion_degree_range)
            angle_deg = py_rng.uniform(0.0, 360.0)
            kernel = make_motion_blur_kernel(degree, angle_deg)
        elif blur_type == BlurType.DEFOCUS:
            radius = py_rng.randint(*cfg.defocus_radius_range)
            kernel = make_defocus_disk_kernel(radius)
        else:  # sinc
            sinc_k = _pick_odd_in_range(py_rng, *cfg.sinc_kernel_range)
            omega_c = py_rng.uniform(*cfg.sinc_cutoff_range)
            kernel = make_circular_sinc_kernel(omega_c, sinc_k)

        blurred = cv2.filter2D(img_f32, ddepth=-1, kernel=kernel, borderType=cv2.BORDER_REFLECT_101)
        return np.clip(blurred, 0.0, 1.0).astype(np.float32)

    def _apply_single_noise(
        self,
        img_f32: "np.ndarray",
        noise_type: str,
        py_rng: random.Random,
        np_rng: "np.random.Generator",
        *,
        is_second: bool = False,
    ) -> "np.ndarray":
        import numpy as np

        cfg = self.config
        if noise_type == NoiseType.SHOT_READ:
            sigma_s = py_rng.uniform(*cfg.shot_sigma_range)
            sigma_r = py_rng.uniform(*cfg.read_sigma_range)
            if is_second:
                sigma_s *= 0.7
                sigma_r *= 0.7
            variance = (sigma_s**2) * np.clip(img_f32, 0.0, 1.0) + (sigma_r**2)
            std = np.sqrt(variance).astype(np.float32)
            noise = np_rng.normal(0.0, 1.0, size=img_f32.shape).astype(np.float32) * std
            return np.clip(img_f32 + noise, 0.0, 1.0).astype(np.float32)

        if noise_type == NoiseType.GAUSSIAN:
            s_range = cfg.noise_sigma_range2 if is_second else cfg.noise_sigma_range
            sigma = py_rng.uniform(*s_range) / 255.0
            if img_f32.ndim == 3 and py_rng.random() < cfg.gray_noise_prob:
                gray = np_rng.normal(0.0, sigma, size=(*img_f32.shape[:2], 1)).astype(np.float32)
                noise = np.broadcast_to(gray, img_f32.shape)
            else:
                noise = np_rng.normal(0.0, sigma, size=img_f32.shape).astype(np.float32)
            return np.clip(img_f32 + noise, 0.0, 1.0).astype(np.float32)

        if noise_type == NoiseType.POISSON:
            p_range = cfg.poisson_scale_range2 if is_second else cfg.poisson_scale_range
            scale = py_rng.uniform(*p_range)
            # Quantized 8-bit photon levels in [0, 1] matching BasicSR Poisson variance
            vals = 256.0
            clipped = np.clip(img_f32, 0.0, 1.0)
            if img_f32.ndim == 3 and py_rng.random() < cfg.gray_noise_prob:
                luma = 0.299 * clipped[..., 2] + 0.587 * clipped[..., 1] + 0.114 * clipped[..., 0]
                lam = np.maximum(luma * vals, 0.0)
                delta = (np_rng.poisson(lam) / vals - luma)[..., None] * scale
                return np.clip(clipped + delta.astype(np.float32), 0.0, 1.0).astype(np.float32)
            lam = np.maximum(clipped * vals, 0.0)
            delta = (np_rng.poisson(lam) / vals - clipped) * scale
            return np.clip(clipped + delta.astype(np.float32), 0.0, 1.0).astype(np.float32)

        # Salt & Pepper with disjoint probability partition
        prob = py_rng.uniform(*cfg.sp_prob_range)
        out = img_f32.copy()
        u = np_rng.random(img_f32.shape[:2])
        out[u < (prob * 0.5)] = 1.0
        out[(u >= (prob * 0.5)) & (u < prob)] = 0.0
        return out

    def _add_noise(
        self,
        img_f32: "np.ndarray",
        py_rng: random.Random,
        np_rng: "np.random.Generator",
        *,
        is_second: bool = False,
    ) -> "np.ndarray":
        cfg = self.config
        noise_type = py_rng.choices(cfg.noise_types, weights=cfg.noise_type_probs, k=1)[0]
        if noise_type != NoiseType.MIXED:
            return self._apply_single_noise(
                img_f32, noise_type, py_rng, np_rng, is_second=is_second
            )
        # Bounded 2-stage composition prevents unbounded recursion.
        non_mixed = [t for t in cfg.noise_types if t != NoiseType.MIXED]
        if not non_mixed:
            return img_f32
        first = py_rng.choice(non_mixed)
        second = py_rng.choice(non_mixed)
        temp = self._apply_single_noise(img_f32, first, py_rng, np_rng, is_second=is_second)
        return self._apply_single_noise(temp, second, py_rng, np_rng, is_second=True)

    def _add_camera_noise(
        self,
        img_f32: "np.ndarray",
        py_rng: random.Random,
        np_rng: "np.random.Generator",
    ) -> "np.ndarray":
        import numpy as np

        cfg = self.config
        out = img_f32
        if out.ndim == 3 and out.shape[2] >= 3 and py_rng.random() < cfg.chromatic_shift_prob:
            shift = py_rng.randint(*cfg.chromatic_shift_range)
            h, w = out.shape[:2]
            if shift < min(h, w):
                b, g, r = out[..., 0], out[..., 1], out[..., 2]
                if py_rng.random() < 0.5:
                    r_shifted = np.pad(r, ((0, 0), (shift, 0)), mode="edge")[:, :-shift]
                    b_shifted = np.pad(b, ((0, 0), (0, shift)), mode="edge")[:, shift:]
                else:
                    r_shifted = np.pad(r, ((shift, 0), (0, 0)), mode="edge")[:-shift, :]
                    b_shifted = np.pad(b, ((0, shift), (0, 0)), mode="edge")[shift:, :]
                out = np.stack([b_shifted, g, r_shifted], axis=-1).astype(np.float32)

        if py_rng.random() < cfg.sensor_pattern_prob:
            sigma = py_rng.uniform(*cfg.sensor_pattern_sigma_range) / 255.0
            pattern = np_rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
            out = np.clip(out + pattern, 0.0, 1.0).astype(np.float32)
        return out

    def _compress(
        self,
        img_f32: "np.ndarray",
        py_rng: random.Random,
        *,
        is_second: bool = False,
    ) -> "np.ndarray":
        import cv2

        cfg = self.config
        img_u8 = _float_to_uint8(img_f32)
        use_webp = cfg.webp_prob > 0.0 and py_rng.random() < cfg.webp_prob
        if use_webp:
            q_range = cfg.webp_quality_range2 if is_second else cfg.webp_quality_range
            quality = py_rng.randint(*q_range)
            ok, enc = cv2.imencode(".webp", img_u8, [int(cv2.IMWRITE_WEBP_QUALITY), quality])
        else:
            q_range = cfg.jpeg_quality_range2 if is_second else cfg.jpeg_quality_range
            quality = py_rng.randint(*q_range)
            ok, enc = cv2.imencode(".jpg", img_u8, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            LOGGER.warning("Image compression encode failed; skipping compression step.")
            return img_f32
        decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if decoded is None:
            return img_f32
        return _uint8_to_float(decoded)

    def _apply_steps(
        self,
        img_f32: "np.ndarray",
        steps: Sequence[str],
        target_w: int,
        target_h: int,
        py_rng: random.Random,
        np_rng: "np.random.Generator",
        *,
        is_second: bool,
    ) -> "np.ndarray":
        current = img_f32
        for step in steps:
            if step == "resize":
                current = self._random_resize(current, target_w, target_h, py_rng)
            elif step == "blur":
                current = self._add_blur(current, py_rng, is_second=is_second)
            elif step == "noise":
                current = self._add_noise(current, py_rng, np_rng, is_second=is_second)
            elif step == "camera_noise":
                current = self._add_camera_noise(current, py_rng, np_rng)
            elif step in {"compression", "jpeg"}:
                current = self._compress(current, py_rng, is_second=is_second)
        return current

    def apply_degradation(
        self,
        img: "np.ndarray",
        scale_factor: float | None = None,
        *,
        seed: int | None = None,
    ) -> "np.ndarray":
        """Apply deterministic 1-pass or 2-pass degradation to a BGR uint8 image."""
        import cv2
        import numpy as np

        if img is None or img.size == 0:
            raise ValueError("Input image is empty or None.")
        effective_scale = self.config.scale_factor if scale_factor is None else float(scale_factor)
        h, w = img.shape[:2]
        target_h = max(1, int(round(h * effective_scale)))
        target_w = max(1, int(round(w * effective_scale)))

        local_seed = 0 if seed is None else int(seed)
        py_rng = random.Random(local_seed)
        np_rng = np.random.default_rng(local_seed)

        work = _uint8_to_float(img) if img.dtype == np.uint8 else np.clip(img.astype(np.float32), 0.0, 1.0)
        steps_p1 = build_random_steps(self.config, py_rng, is_second_pass=False)
        work = self._apply_steps(work, steps_p1, target_w, target_h, py_rng, np_rng, is_second=False)

        if self.config.enable_second_pass:
            steps_p2 = build_random_steps(self.config, py_rng, is_second_pass=True)
            work = self._apply_steps(work, steps_p2, target_w, target_h, py_rng, np_rng, is_second=True)

        if work.shape[0] != target_h or work.shape[1] != target_w:
            work = cv2.resize(work, (target_w, target_h), interpolation=cv2.INTER_AREA)

        return _float_to_uint8(work)


_WORKER_GENERATOR: RealisticDegradationGenerator | None = None
_WORKER_GLOBAL_SEED: int = 42
_WORKER_OVERWRITE: bool = False


def _init_worker(config_dict: dict[str, Any], global_seed: int, overwrite: bool) -> None:
    global _WORKER_GENERATOR, _WORKER_GLOBAL_SEED, _WORKER_OVERWRITE
    cfg = DegradationConfig(**config_dict)
    _WORKER_GENERATOR = RealisticDegradationGenerator(cfg)
    _WORKER_GLOBAL_SEED = global_seed
    _WORKER_OVERWRITE = overwrite


def _process_single_image(task: tuple[str, str, str]) -> str:
    import cv2

    src_hr_path, dst_lr_path, rel_posix = task
    assert _WORKER_GENERATOR is not None
    if os.path.exists(dst_lr_path) and not _WORKER_OVERWRITE:
        return "skipped"

    img = cv2.imread(src_hr_path, cv2.IMREAD_COLOR)
    if img is None:
        LOGGER.error("Failed to read HR image: %s", src_hr_path)
        return "failed"

    cfg = _WORKER_GENERATOR.config
    h, w = img.shape[:2]
    if h < cfg.scale or w < cfg.scale:
        LOGGER.warning("Skipping undersized image %s (%dx%d).", src_hr_path, w, h)
        return "skipped"

    seed = compute_image_seed(_WORKER_GLOBAL_SEED, rel_posix)
    degraded = _WORKER_GENERATOR.apply_degradation(img, cfg.scale_factor, seed=seed)
    os.makedirs(os.path.dirname(dst_lr_path), exist_ok=True)
    cv2.imwrite(dst_lr_path, degraded)
    return "processed"


def _collect_image_files(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _discover_split_jobs(input_dir: Path, output_dir: Path, scale: int) -> dict[str, tuple[Path, Path, Path]]:
    """Discover HR source folders across split/dataset layouts without moving files."""
    jobs: dict[str, tuple[Path, Path, Path]] = {}
    lr_folder_name = f"LR_x{scale}"

    for split in ("train", "val", "test"):
        split_dir = input_dir / split
        if not split_dir.is_dir():
            continue
        direct_hr = split_dir / "HR"
        if direct_hr.is_dir():
            jobs[split] = (
                direct_hr,
                output_dir / split / "HR",
                output_dir / split / lr_folder_name,
            )
            continue
        for sub in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            cand_named = sub / f"{sub.name}_HR"
            cand_plain = sub / "HR"
            hr_src = cand_named if cand_named.is_dir() else cand_plain
            if hr_src.is_dir():
                jobs[f"{split}/{sub.name}"] = (
                    hr_src,
                    output_dir / split / sub.name / "HR",
                    output_dir / split / sub.name / lr_folder_name,
                )

    if not jobs:
        jobs["default"] = (input_dir, output_dir / "HR", output_dir / lr_folder_name)
    return jobs


def process_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    config: DegradationConfig,
    *,
    global_seed: int = 42,
    n_workers: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate paired HR/LR datasets deterministically and emit ``dataset_manifest.json``."""
    in_path = Path(input_dir).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    workers = max(1, (cpu_count() - 1) if n_workers is None else int(n_workers))

    jobs = _discover_split_jobs(in_path, out_path, config.scale)
    split_counts: dict[str, dict[str, int]] = {}
    total_images = 0
    total_processed = 0
    total_skipped = 0

    for label, (hr_src, hr_dst, lr_dst) in jobs.items():
        files = _collect_image_files(hr_src)
        if not files:
            LOGGER.warning("No images found in %s, skipping.", hr_src)
            continue

        tasks: list[tuple[str, str, str]] = []
        for img_path in files:
            rel = img_path.relative_to(hr_src)
            rel_posix = f"{label}/{rel.as_posix()}"
            hr_target = hr_dst / rel
            if hr_src != hr_dst:
                hr_target.parent.mkdir(parents=True, exist_ok=True)
                if not hr_target.exists() or overwrite:
                    shutil.copy2(img_path, hr_target)
            lr_target = (lr_dst / rel).with_suffix(".png")
            tasks.append((str(img_path), str(lr_target), rel_posix))

        if workers == 1:
            _init_worker(asdict(config), global_seed, overwrite)
            statuses = [_process_single_image(t) for t in tasks]
        else:
            with Pool(
                processes=workers,
                initializer=_init_worker,
                initargs=(asdict(config), global_seed, overwrite),
            ) as pool:
                statuses = list(pool.imap(_process_single_image, tasks))

        proc_n = sum(1 for s in statuses if s == "processed")
        skip_n = sum(1 for s in statuses if s == "skipped")
        fail_n = sum(1 for s in statuses if s == "failed")
        split_counts[label] = {
            "total": len(tasks),
            "processed": proc_n,
            "skipped": skip_n,
            "failed": fail_n,
        }
        total_images += len(tasks)
        total_processed += proc_n
        total_skipped += skip_n

    manifest = {
        "global_seed": global_seed,
        "config_name": config.name,
        "config_sha256": config.config_sha256(),
        "scale": config.scale,
        "order_mode": str(config.order_mode),
        "enable_second_pass": config.enable_second_pass,
        "total_images": total_images,
        "processed_images": total_processed,
        "skipped_images": total_skipped,
        "splits": split_counts,
    }
    manifest_path = out_path / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Wrote dataset manifest to %s", manifest_path)
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    parser = argparse.ArgumentParser(description="Deterministic SSOT Realistic Degradation Generator")
    parser.add_argument(
        "--input",
        type=Path,
        default=data_root / "raw_hr",
        help="Input directory containing HR images (default: ${DATA_ROOT}/raw_hr)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=data_root / "degraded",
        help="Output directory for paired HR and LR images (default: ${DATA_ROOT}/degraded)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="v3_fixed_x4",
        help="Preset name (v3_fixed_x4, v3_fixed_x2, legacy_v1_x4) or path to YAML config",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global deterministic seed (default: 42)")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output images")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)
    cfg = (
        DegradationConfig.from_yaml(args.config)
        if args.config.endswith((".yaml", ".yml")) or Path(args.config).exists()
        else DegradationConfig.from_preset(args.config)
    )
    process_dataset(
        args.input,
        args.output,
        cfg,
        global_seed=args.seed,
        n_workers=args.workers,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
