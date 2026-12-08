# Realistic Degradation Pipeline — Single Source of Truth (`generator.py`)

`research/degradation/generator.py` consolidates `RealisticDegradationGenerator_RealESRGAN.py` (`v1`) and `RealisticDegradationGenerator_RealESRGAN_v2.py` (`v2`) into a single deterministic, mathematically validated `float32 [0, 1]` degradation engine.

## Profiles

| Config | Scale | `order_mode` | Second Pass | Sensor / Compression | Purpose |
| :--- | :---: | :--- | :---: | :--- | :--- |
| `configs/v3_fixed_x4.yaml` | 4 | `blur_first` | `true` | Shot+Read + Poisson + Gaussian (40% gray) + S&P, JPEG (0.7) / WebP (0.3) | Primary Teacher & Student x4 training |
| `configs/v3_fixed_x2.yaml` | 2 | `blur_first` | `true` | Lighter blur/noise/JPEG+WebP tuned for 2× | Native x2 Student training (A9) |
| `configs/legacy_v1_x4.yaml` | 4 | `lr_domain` | `true` | JPEG-only (`[50, 95]`), legacy noise mix | Ablation anchor for `legacy_v1` baseline |

## Mathematical & Engineering Fixes (`v3_fixed`)

- **B1 (Step Shuffling):** `build_random_steps` shuffles a concrete copy of non-resize steps in-place (`tail = list(...); py_rng.shuffle(tail)`) instead of shuffling a discarded slice.
- **B2 (Non-Destructive HR Copy):** Copies HR images using `shutil.copy2`, never `shutil.move`.
- **B3 (Explicit Second-Pass Gate):** Controlled via explicit `enable_second_pass: bool` instead of `jpeg_quality_range[0] <= 85`.
- **B7 & Heteroscedastic Camera Sensor Noise:** All continuous degradations execute in `float32 [0, 1]` with `np.rint()` before `uint8` conversion. Implements physical heteroscedastic Shot+Read noise $y = \operatorname{clip}(x + \mathcal{N}(0, \sigma_s^2 x + \sigma_r^2), 0, 1)$, properly normalized `[0, 1]` Poisson shot noise, and 40%-gray Gaussian noise.
- **B9 (2D Circular Bessel $J_1$ Sinc):** Replaces separable `np.sinc(linspace(-3, 3, k))` (which had identity at $k=7$ and $6.12\times$ Nyquist aliasing at $k=5$) with $h(r) = \frac{\omega_c J_1(\omega_c r)}{2\pi r}$ ($h(0)=\frac{\omega_c^2}{4\pi}$), odd $k \in [7, 21]$, $\omega_c \in [\pi/3, \pi]$.
- **B10 (Zero-Shift Kernels):**
  - Motion blur enforces odd `degree`, pads onto an odd canvas $M \ge \lceil\sqrt{2}\,d\rceil$, rotates around exact pixel center $((M-1)/2, (M-1)/2)$, and guards against near-zero sums.
  - Defocus blur uses a circular disk/pillbox PSF $\mathbb{1}[x^2 + y^2 \le R^2]$.
  - Generalized Gaussian uses continuous 2D elliptical $\exp\!\left(-\frac{1}{2}(\mathbf{v}^T \Sigma^{-1}\mathbf{v})^\beta\right)$.
- **B12 (Per-Image Deterministic Seeding):** Every image derives `seed = int.from_bytes(sha256(f"{global_seed}:{rel_posix}".encode()).digest()[:8], "little")` with local `random.Random(seed)` and `np.random.default_rng(seed)`, making outputs invariant to worker count and Linux `fork()`. Emits `dataset_manifest.json` (`global_seed`, `config_sha256`, `scale`, `total_images`).
- **B13 (Normalized Kernel Probabilities):** `normalize_blur_probs` validates non-negative finite weights and normalizes their sum to `1.0`.
- **Resize & Compression:** Drops `INTER_NEAREST` (`['area', 'bilinear', 'bicubic']` only) and supports WebP (`cv2.IMWRITE_WEBP_QUALITY`, `p=0.3`, `[40, 95]`) alongside JPEG (`p=0.7`, `[45, 95]`).

## CLI Usage

```bash
export DATA_ROOT=./data
python research/degradation/generator.py \
  --config research/degradation/configs/v3_fixed_x4.yaml \
  --input "${DATA_ROOT}/clean_hr" \
  --output "${DATA_ROOT}/prepared_x4" \
  --seed 42 \
  --workers 8
```

Output directory layout per split (`train`, `val`, `test`):
```text
<output>/
  dataset_manifest.json
  train/
    HR/
    LR_x4/   # or LR_x2/
  val/
    HR/
    LR_x4/
  test/
    HR/
    LR_x4/
```
