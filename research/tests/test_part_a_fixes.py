"""Unit and integration tests for Part A logic fixes, KD, degradation, serving, and ONNX export.

Runnable via both:
    python -m unittest research/tests/test_part_a_fixes.py -v
    pytest research/tests/test_part_a_fixes.py -v
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_ROOT = REPO_ROOT / "research"
BASICSR_ROOT = RESEARCH_ROOT / "BasicSR"
REALESRGAN_ROOT = RESEARCH_ROOT / "Real-ESRGAN"

for _path in (REPO_ROOT, BASICSR_ROOT, REALESRGAN_ROOT):
    if _path.exists() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


HAS_NUMPY = _has_module("numpy")
HAS_TORCH = _has_module("torch")
HAS_CV2 = _has_module("cv2")
HAS_YAML = _has_module("yaml")
HAS_ONNX = _has_module("onnx")
HAS_ONNXRUNTIME = _has_module("onnxruntime")


def _load_module_from_path(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _extract_pure_python_symbols(
    file_path: Path,
    symbol_names: set[str],
    extra_globals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile and execute selected pure-Python AST definitions without 3rd-party imports."""
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))

    allowed_stdlib = {"os", "os.path", "re", "collections", "typing"}
    kept_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            if all(alias.name in allowed_stdlib for alias in node.names):
                kept_nodes.append(node)
        elif isinstance(node, ast.ImportFrom):
            if node.module in allowed_stdlib:
                kept_nodes.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(name in symbol_names or name.startswith("_") for name in targets):
                kept_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in symbol_names:
            kept_nodes.append(node)

    namespace: dict[str, Any] = {"__name__": file_path.stem}
    if extra_globals:
        namespace.update(extra_globals)
    sub_module = ast.Module(body=kept_nodes, type_ignores=[])
    ast.fix_missing_locations(sub_module)
    exec(compile(sub_module, str(file_path), "exec"), namespace)
    return namespace


class TestServingAndOnnxPurePython(unittest.TestCase):
    """Pure-Python checks for `serve/engine.py`, `inference_realesrgan_student.py`, and `utils.py`."""

    def test_serve_imports_without_cv2_or_torch(self) -> None:
        import serve
        from serve import engine

        # Verify importing serve/engine did not force cv2 or torch if absent.
        if not HAS_CV2:
            self.assertNotIn("cv2", sys.modules)
        if not HAS_TORCH:
            self.assertNotIn("torch", sys.modules)

        models = {item["id"]: item for item in serve.list_available_models()}
        self.assertIn("realesrgan_x4plus_student", models)
        self.assertIn("realesrgan_x2plus_student", models)
        self.assertIn("realesrgan_x4plus_teacher", models)
        self.assertIn("realesrgan_x4plus_original", models)

        x2_spec = models["realesrgan_x2plus_student"]
        self.assertEqual(x2_spec["scales"], [2])
        self.assertEqual(x2_spec["netscale"], 2)
        self.assertEqual(x2_spec["num_feat"], 48)
        self.assertEqual(x2_spec["num_block"], 16)
        self.assertEqual(x2_spec["num_grow_ch"], 24)
        self.assertTrue(hasattr(engine, "upscale"))

    def test_fractional_scale_and_model_scale_validation(self) -> None:
        from serve import engine

        dummy_payload = object()  # fails scale check before _read_image touches cv2/numpy
        with self.assertRaises(ValueError):
            engine.upscale(dummy_payload, model_name="realesrgan_x4plus_student", scale=2.7)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            engine.upscale(dummy_payload, model_name="realesrgan_x2plus_student", scale=4.0)  # type: ignore[arg-type]

    def test_lru_cache_eviction_and_dni_providers(self) -> None:
        from serve import engine

        engine.clear_model_cache()
        try:
            k1 = ("realesrgan_x4plus_student", 0.7, "pytorch", True, 512, 16)
            k2 = ("realesrgan_x2plus_student", 0.7, "pytorch", True, 512, 16)
            k3 = ("realesrgan_x4plus_teacher", None, "onnx", False, 256, 16)

            engine._cache_put(k1, "runner-1")
            engine._cache_put(k2, "runner-2")
            self.assertEqual(engine._cache_get(k1), "runner-1")  # k1 promoted to MRU
            engine._cache_put(k3, "runner-3")  # evicts LRU (k2)

            self.assertIsNone(engine._cache_get(k2))
            self.assertEqual(engine._cache_get(k1), "runner-1")
            self.assertEqual(engine._cache_get(k3), "runner-3")
        finally:
            engine.clear_model_cache()

        self.assertAlmostEqual(engine.resolve_dni_alpha(dni_preset="natural"), 0.3)
        self.assertAlmostEqual(engine.resolve_dni_alpha(dni_preset="balanced"), 0.7)
        self.assertAlmostEqual(engine.resolve_dni_alpha(dni_preset="sharp"), 1.0)
        self.assertAlmostEqual(engine.resolve_dni_alpha(dni_preset="natural", dni_alpha=0.45), 0.45)
        with self.assertRaises(ValueError):
            engine.resolve_dni_alpha(dni_alpha=1.5)
        with self.assertRaises(ValueError):
            engine.resolve_dni_alpha(dni_preset="invalid")

        providers = engine.select_onnx_providers(
            ["CPUExecutionProvider", "CUDAExecutionProvider", "OpenVINOExecutionProvider"]
        )
        self.assertEqual(
            providers,
            ["CUDAExecutionProvider", "OpenVINOExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(
            engine.select_onnx_providers(["TensorrtExecutionProvider", "CPUExecutionProvider"]),
            ["TensorrtExecutionProvider", "CPUExecutionProvider"],
        )

    def test_student_inference_cli_defaults_and_presets(self) -> None:
        inf_mod = _load_module_from_path(
            "test_inference_realesrgan_student",
            RESEARCH_ROOT / "inference_realesrgan_student.py",
        )
        args = inf_mod.build_arg_parser().parse_args([])
        self.assertEqual(args.model_name, "RealESRGAN_x4plus_student")
        self.assertEqual(args.tile_pad, 16)
        self.assertEqual(args.alpha_upsampler, "bicubic")
        self.assertAlmostEqual(args.dni_alpha, 0.7)
        self.assertIsNone(args.psnr_model_path)

        self.assertEqual(inf_mod.MODEL_ARCHS["RealESRGAN_x4plus_student"].num_feat, 48)
        self.assertEqual(inf_mod.MODEL_ARCHS["RealESRGAN_x4plus_student"].num_block, 16)
        self.assertEqual(inf_mod.MODEL_ARCHS["RealESRGAN_x4plus_student"].netscale, 4)
        self.assertEqual(inf_mod.MODEL_ARCHS["RealESRGAN_x2plus_student"].netscale, 2)
        self.assertEqual(inf_mod.MODEL_ARCHS["RealESRGAN_x4plus_teacher"].num_feat, 64)
        self.assertEqual(inf_mod.MODEL_ARCHS["RealESRGAN_x4plus_teacher"].num_block, 23)

        path_or_list, weights = inf_mod.resolve_dni_inputs("gan.pth", "psnr.pth", 0.3)
        self.assertEqual(path_or_list, ["gan.pth", "psnr.pth"])
        self.assertAlmostEqual(weights[0], 0.3)
        self.assertAlmostEqual(weights[1], 0.7)

    def test_utils_and_pytorch2onnx_ast_invariants(self) -> None:
        utils_src = (REALESRGAN_ROOT / "realesrgan" / "utils.py").read_text(encoding="utf-8")
        self.assertIn("img.dtype == np.uint16", utils_src)
        self.assertNotIn("np.max(img) > 256", utils_src)
        self.assertIn("torch.cuda.empty_cache()", utils_src)
        self.assertIn("'params_ema'", utils_src)

        onnx_src = (REALESRGAN_ROOT / "scripts" / "pytorch2onnx.py").read_text(encoding="utf-8")
        tree = ast.parse(onnx_src)
        fn_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue({"extract_state_dict", "blend_state_dicts", "export_to_onnx", "verify_onnx_parity"} <= fn_names)


class TestDegradationPurePython(unittest.TestCase):
    """Pure-Python checks for `research/degradation/generator.py`."""

    def test_deterministic_sha256_per_image_seed(self) -> None:
        from research.degradation.generator import compute_image_seed

        seed_win = compute_image_seed(42, r"sub\img_001.png")
        seed_posix = compute_image_seed(42, "sub/img_001.png")
        seed_other = compute_image_seed(42, "sub/img_002.png")
        seed_diff_global = compute_image_seed(99, "sub/img_001.png")

        self.assertEqual(seed_win, seed_posix)
        self.assertNotEqual(seed_posix, seed_other)
        self.assertNotEqual(seed_posix, seed_diff_global)

    def test_steps_shuffle_diversity(self) -> None:
        import random
        from research.degradation.generator import DegradationConfig, OrderMode, build_random_steps

        cfg_lr = DegradationConfig(
            order_mode=OrderMode.LR_DOMAIN,
            blur_prob=1.0,
            noise_prob=1.0,
            camera_noise_prob=1.0,
            compression_prob=1.0,
        )
        observed_lr = {
            tuple(build_random_steps(cfg_lr, random.Random(s)))
            for s in range(64)
        }
        self.assertGreater(len(observed_lr), 1)
        for steps in observed_lr:
            self.assertEqual(steps[0], "resize")
            self.assertEqual(set(steps[1:]), {"blur", "noise", "camera_noise", "compression"})

        cfg_bf = DegradationConfig(
            order_mode=OrderMode.BLUR_FIRST,
            blur_prob=1.0,
            noise_prob=1.0,
            camera_noise_prob=1.0,
            compression_prob=1.0,
        )
        observed_bf = {
            tuple(build_random_steps(cfg_bf, random.Random(s)))
            for s in range(64)
        }
        self.assertGreater(len(observed_bf), 1)
        for steps in observed_bf:
            self.assertEqual(steps[:2], ("blur", "resize"))

    def test_blur_probs_normalization_and_presets(self) -> None:
        from research.degradation.generator import DegradationConfig, normalize_blur_probs

        norm = normalize_blur_probs([3.0, 1.5, 1.0, 2.0, 1.5, 1.0], expected_len=6)
        self.assertAlmostEqual(sum(norm), 1.0, places=12)
        self.assertAlmostEqual(norm[0], 0.3, places=12)

        with self.assertRaises(ValueError):
            normalize_blur_probs([0.5, -0.1, 0.6])
        with self.assertRaises(ValueError):
            normalize_blur_probs([0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            normalize_blur_probs([0.5, 0.5], expected_len=6)

        cfg_x4 = DegradationConfig.from_preset("v3_fixed_x4")
        cfg_x2 = DegradationConfig.from_preset("v3_fixed_x2")
        self.assertEqual(cfg_x4.scale, 4)
        self.assertEqual(cfg_x2.scale, 2)
        self.assertTrue(cfg_x4.enable_second_pass)


class TestBasicSRAndConfigsPurePython(unittest.TestCase):
    """Pure-Python checks for BasicSR fixes, YAML configs, and `.cuda()` removal."""

    def test_options_env_var_expansion(self) -> None:
        options_path = BASICSR_ROOT / "basicsr" / "utils" / "options.py"
        ns = _extract_pure_python_symbols(
            options_path,
            {"_ENV_VAR_PATTERN", "_expand_env_in_string", "_expand_env_vars"},
        )
        expand_fn = ns["_expand_env_vars"]

        old_data = os.environ.get("TEST_PART_A_DATA_ROOT")
        old_exp = os.environ.get("TEST_PART_A_EXP_ROOT")
        try:
            os.environ.pop("TEST_PART_A_DATA_ROOT", None)
            os.environ["TEST_PART_A_EXP_ROOT"] = "/custom/exp"

            sample = OrderedDict(
                [
                    ("dataroot_gt", "${TEST_PART_A_DATA_ROOT:-./data}/train/HR"),
                    ("experiments_root", "$TEST_PART_A_EXP_ROOT/run1"),
                    ("nested", ["${TEST_PART_A_EXP_ROOT}/a", 123, True]),
                ]
            )
            expanded = expand_fn(sample)
            self.assertEqual(expanded["dataroot_gt"], "./data/train/HR")
            self.assertEqual(expanded["experiments_root"], "/custom/exp/run1")
            self.assertEqual(expanded["nested"], ["/custom/exp/a", 123, True])
        finally:
            if old_data is None:
                os.environ.pop("TEST_PART_A_DATA_ROOT", None)
            else:
                os.environ["TEST_PART_A_DATA_ROOT"] = old_data
            if old_exp is None:
                os.environ.pop("TEST_PART_A_EXP_ROOT", None)
            else:
                os.environ["TEST_PART_A_EXP_ROOT"] = old_exp

    def test_check_resume_preserves_teacher(self) -> None:
        misc_path = BASICSR_ROOT / "basicsr" / "utils" / "misc.py"
        ns = _extract_pure_python_symbols(misc_path, {"check_resume"})
        check_resume = ns["check_resume"]

        opt = {
            "network_g": {"type": "RRDBNet", "num_feat": 48},
            "network_teacher": {"type": "RRDBNet", "num_feat": 64},
            "path": {
                "models": "/tmp/models",
                "resume_state": "/tmp/state/1000.state",
                "pretrain_network_g": "/tmp/old_g.pth",
                "param_key_g": "params_ema",
                "pretrain_network_teacher": "/tmp/teacher_ema.pth",
                "param_key_teacher": "params_ema",
            },
        }
        check_resume(opt, 1000)
        self.assertEqual(opt["path"]["pretrain_network_teacher"], "/tmp/teacher_ema.pth")
        self.assertEqual(opt["path"]["param_key_teacher"], "params_ema")
        self.assertTrue(opt["path"]["pretrain_network_g"].endswith("net_g_1000.pth"))
        self.assertEqual(opt["path"]["param_key_g"], "params")

    def test_arch_util_zero_distutils_and_parse_version(self) -> None:
        arch_util_path = BASICSR_ROOT / "basicsr" / "archs" / "arch_util.py"
        source = arch_util_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(arch_util_path))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("distutils"), f"Forbidden import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith("distutils"), f"Forbidden import: {node.module}")

        ns = _extract_pure_python_symbols(arch_util_path, {"_parse_version"})
        parse_version = ns["_parse_version"]
        self.assertGreaterEqual(parse_version("0.9.0"), parse_version("0.9.0"))
        self.assertGreater(parse_version("0.18.0+cu121"), parse_version("0.9.0"))
        self.assertLess(parse_version("0.8.2"), parse_version("0.9.0"))

    def test_configs_zero_hardcoded_machine_paths(self) -> None:
        forbidden_patterns = (
            re.compile(r"/storage/student12", re.IGNORECASE),
            re.compile(r"[A-Za-z]:\\"),
            re.compile(r"EnhanceVideo_ImageDLM", re.IGNORECASE),
            re.compile(r"/content/"),
        )
        yaml_files = list((REALESRGAN_ROOT / "options" / "v3_fixed").glob("*.yml")) + list(
            (RESEARCH_ROOT / "degradation" / "configs").glob("*.yaml")
        )
        self.assertGreaterEqual(len(yaml_files), 8)

        for yml_path in yaml_files:
            content = yml_path.read_text(encoding="utf-8")
            for pattern in forbidden_patterns:
                self.assertIsNone(
                    pattern.search(content),
                    f"Forbidden hardcoded path pattern {pattern.pattern!r} found in {yml_path}",
                )

    def test_models_zero_hardcoded_cuda_calls(self) -> None:
        model_files = [
            BASICSR_ROOT / "basicsr" / "models" / "realesrgan_model.py",
            REALESRGAN_ROOT / "realesrgan" / "models" / "realesrgan_model.py",
            BASICSR_ROOT / "basicsr" / "models" / "realesrnet_model.py",
            REALESRGAN_ROOT / "realesrgan" / "models" / "realesrnet_model.py",
        ]
        for model_path in model_files:
            source = model_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(model_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(
                        node.func.attr,
                        "cuda",
                        f"Found hardcoded .cuda() call in {model_path}:{node.lineno}",
                    )


@unittest.skipUnless(HAS_NUMPY, "numpy required for feathered tile & Bessel sinc tests")
class TestNumpyNumericalFixes(unittest.TestCase):
    """Numerical tests that require only NumPy."""

    def test_feathered_tile_blending_reconstruction(self) -> None:
        import numpy as np
        from serve import engine

        height, width = 100, 120
        img = np.linspace(0.0, 1.0, height * width, dtype=np.float32).reshape(height, width)
        acc = np.zeros_like(img)
        w_acc = np.zeros_like(img)

        for y0, y1, x0, x1, ht, hb, hl, hr in engine._iter_tile_slices(height, width, tile_size=64, tile_pad=16):
            w2d = engine.compute_feathered_tile_weight(y1 - y0, x1 - x0, 16, ht, hb, hl, hr)
            self.assertTrue(np.all(w2d > 0.0))
            acc[y0:y1, x0:x1] += img[y0:y1, x0:x1] * w2d
            w_acc[y0:y1, x0:x1] += w2d

        reconstructed = acc / w_acc
        self.assertLess(float(np.max(np.abs(reconstructed - img))), 1e-5)

    def test_bessel_j1_circular_sinc_kernel(self) -> None:
        import numpy as np
        from research.degradation.generator import make_circular_sinc_kernel

        kernel_7 = make_circular_sinc_kernel(math.pi / 2.0, 7)
        self.assertEqual(kernel_7.shape, (7, 7))
        self.assertAlmostEqual(float(kernel_7.sum()), 1.0, places=5)
        # Must NOT collapse to an identity impulse at k=7 (fixes v1/v2 B9 bug).
        self.assertLess(float(kernel_7[3, 3]), 0.9)
        self.assertTrue(np.allclose(kernel_7, kernel_7.T, atol=1e-6))

        with self.assertRaises(ValueError):
            make_circular_sinc_kernel(math.pi / 2.0, 8)  # even kernel rejected


@unittest.skipUnless(HAS_NUMPY and HAS_CV2, "numpy and opencv-python required for degradation integration tests")
class TestDegradationIntegration(unittest.TestCase):
    """OpenCV-backed tests for `v3_fixed` kernels, Shot+Read noise, WebP, and Pool determinism."""

    def test_motion_blur_zero_shift_and_disk_kernel(self) -> None:
        import numpy as np
        from research.degradation.generator import make_defocus_disk_kernel, make_motion_blur_kernel

        for angle in (0.0, 33.0, 90.0, 137.0):
            kernel = make_motion_blur_kernel(13, angle)
            m = kernel.shape[0]
            self.assertEqual(kernel.shape[0], kernel.shape[1])
            self.assertEqual(m % 2, 1)
            self.assertAlmostEqual(float(kernel.sum()), 1.0, places=5)

            coords = np.arange(m, dtype=np.float64)
            yy, xx = np.meshgrid(coords, coords, indexing="ij")
            cy = float((kernel * yy).sum())
            cx = float((kernel * xx).sum())
            expected = (m - 1) / 2.0
            self.assertAlmostEqual(cy, expected, places=4)
            self.assertAlmostEqual(cx, expected, places=4)

        disk = make_defocus_disk_kernel(4)
        self.assertEqual(disk.shape, (9, 9))
        self.assertAlmostEqual(float(disk.sum()), 1.0, places=5)

    def test_shot_read_noise_webp_and_pool_determinism(self) -> None:
        import cv2
        import numpy as np
        from research.degradation.generator import (
            DegradationConfig,
            RealisticDegradationGenerator,
            process_dataset,
        )

        cfg = DegradationConfig(
            scale=4,
            enable_second_pass=True,
            webp_prob=1.0,
            noise_types=("shot_read",),
            noise_type_probs=(1.0,),
            noise_prob=1.0,
            blur_prob=1.0,
            compression_prob=1.0,
        )
        gen = RealisticDegradationGenerator(cfg)

        # Shot+Read variance must be strictly larger in bright regions than dark regions.
        dark = np.full((64, 64, 3), 0.05, dtype=np.float32)
        bright = np.full((64, 64, 3), 0.90, dtype=np.float32)
        import random
        dark_noisy = gen._apply_single_noise(dark, "shot_read", random.Random(1), np.random.default_rng(1))
        bright_noisy = gen._apply_single_noise(bright, "shot_read", random.Random(1), np.random.default_rng(1))
        self.assertGreater(float(np.var(bright_noisy - bright)), float(np.var(dark_noisy - dark)))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            hr_dir = tmp / "hr"
            hr_dir.mkdir()
            for idx in range(3):
                img = np.full((64, 64, 3), 40 * (idx + 1), dtype=np.uint8)
                img[16:48, 16:48] = 200
                cv2.imwrite(str(hr_dir / f"sample_{idx}.png"), img)

            out_a = tmp / "run_a"
            out_b = tmp / "run_b"
            process_dataset(hr_dir, out_a, cfg, global_seed=42, n_workers=2)
            process_dataset(hr_dir, out_b, cfg, global_seed=42, n_workers=2)

            manifest = json.loads((out_a / "dataset_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["global_seed"], 42)
            self.assertEqual(manifest["total_images"], 3)

            lr_subdir = f"LR_x{cfg.scale}"
            for idx in range(3):
                lr_a = cv2.imread(str(out_a / lr_subdir / f"sample_{idx}.png"), cv2.IMREAD_UNCHANGED)
                lr_b = cv2.imread(str(out_b / lr_subdir / f"sample_{idx}.png"), cv2.IMREAD_UNCHANGED)
                self.assertIsNotNone(lr_a)
                self.assertTrue(np.array_equal(lr_a, lr_b))


@unittest.skipUnless(HAS_TORCH and HAS_CV2 and HAS_YAML, "torch, cv2, and pyyaml required for KD & engine tests")
class TestKDAndServingTorch(unittest.TestCase):
    """PyTorch CPU integration tests for KD training, `_EngineRealESRGANer`, and DNI."""

    def test_two_step_cpu_kd_student_teacher(self) -> None:
        import torch
        import torch.nn.functional as F
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from basicsr.models.realesrnet_model import RealESRNetModel

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            teacher_net = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32)
            teacher_ckpt = tmp / "teacher.pth"
            torch.save({"params_ema": teacher_net.state_dict()}, teacher_ckpt)

            opt = {
                "name": "unit_test_kd_cpu",
                "model_type": "RealESRNetModel",
                "scale": 4,
                "num_gpu": 0,
                "is_train": True,
                "dist": False,
                "manual_seed": 42,
                "use_amp": False,
                "use_distillation": True,
                "high_order_degradation": False,
                "gt_usm": False,
                "l1_gt_usm": False,
                "percep_gt_usm": False,
                "network_g": {
                    "type": "RRDBNet",
                    "num_in_ch": 3,
                    "num_out_ch": 3,
                    "scale": 4,
                    "num_feat": 48,
                    "num_block": 16,
                    "num_grow_ch": 24,
                },
                "network_teacher": {
                    "type": "RRDBNet",
                    "num_in_ch": 3,
                    "num_out_ch": 3,
                    "scale": 4,
                    "num_feat": 64,
                    "num_block": 23,
                    "num_grow_ch": 32,
                },
                "path": {
                    "pretrain_network_g": None,
                    "pretrain_network_teacher": str(teacher_ckpt),
                    "param_key_teacher": "params_ema",
                    "strict_load_g": True,
                },
                "train": {
                    "ema_decay": 0.0,
                    "optim_g": {"type": "Adam", "lr": 1e-3, "betas": [0.9, 0.99]},
                    "scheduler": {"type": "MultiStepLR", "milestones": [10], "gamma": 0.5},
                    "pixel_opt": {"type": "L1Loss", "loss_weight": 1.0, "reduction": "mean"},
                    "distillation_opt": {"type": "L1Loss", "loss_weight": 0.7, "reduction": "mean", "target": "teacher_output"},
                    "feature_distillation_opt": {
                        "type": "L1Loss",
                        "student_layers": [3, 7, 11, 15],
                        "teacher_layers": [5, 11, 17, 22],
                        "layer_weights": [0.25, 0.25, 0.25, 0.25],
                        "loss_weight": 0.5,
                        "reduction": "mean",
                    },
                },
            }

            model = RealESRNetModel(opt)
            self.assertIsNotNone(model.teacher_net)
            self.assertIsNotNone(model.feat_adapters)
            for param in model.teacher_net.parameters():
                self.assertFalse(param.requires_grad)

            teacher_before = {k: v.clone() for k, v in model.teacher_net.state_dict().items()}
            adapter_before = {k: v.clone() for k, v in model.feat_adapters.state_dict().items()}

            lq = torch.rand(2, 3, 16, 16)
            gt = torch.rand(2, 3, 64, 64)
            model.feed_data({"lq": lq, "gt": gt})

            model.optimize_parameters(1)
            # Check exact loss weight (no 1.5x inflation).
            with torch.no_grad():
                s_out = model.output.detach()
                t_out = model.teacher_net(lq)
                expected_dist = 0.7 * float(F.l1_loss(s_out, t_out).item())
            self.assertAlmostEqual(float(model.log_dict["l_g_dist"]), expected_dist, places=4)

            model.optimize_parameters(2)
            for k, v in model.teacher_net.state_dict().items():
                self.assertTrue(torch.equal(v, teacher_before[k]), f"Teacher parameter {k} mutated!")
            changed_adapters = any(
                not torch.equal(v, adapter_before[k]) for k, v in model.feat_adapters.state_dict().items()
            )
            self.assertTrue(changed_adapters, "Feature adapters did not receive gradients/updates.")

    def test_engine_feathered_tile_dni_params_ema_and_uint16(self) -> None:
        import numpy as np
        import torch
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from serve import engine

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_dir = tmp / "realesrgan_x4plus_student" / "v1"
            model_dir.mkdir(parents=True)

            net_a = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=48, num_block=16, num_grow_ch=24)
            net_b = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=48, num_block=16, num_grow_ch=24)
            with torch.no_grad():
                for p in net_a.parameters():
                    p.fill_(0.01)
                for p in net_b.parameters():
                    p.fill_(0.05)

            gan_path = model_dir / "net_g_ema.pth"
            psnr_path = model_dir / "net_g_psnr_ema.pth"
            torch.save({"params_ema": net_a.state_dict()}, gan_path)
            torch.save({"params_ema": net_b.state_dict()}, psnr_path)

            old_models_root = engine.MODELS_ROOT
            old_mock_env = os.environ.get("USE_MOCK_ENGINE")
            engine.MODELS_ROOT = tmp
            os.environ["USE_MOCK_ENGINE"] = "0"
            engine.clear_model_cache()
            try:
                events: list[tuple[int, str]] = []
                img = np.full((48, 48, 3), 120, dtype=np.uint8)
                out, meta = engine.upscale(
                    img,
                    model_name="realesrgan_x4plus_student",
                    scale=4.0,
                    tile=24,
                    tile_pad=8,
                    fp16=False,
                    dni_preset="natural",
                    backend="pytorch",
                    progress_callback=lambda pct, msg: events.append((pct, msg)),
                )
                self.assertEqual(out.shape, (192, 192, 3))
                self.assertEqual(meta["backend"], "pytorch")
                self.assertAlmostEqual(meta["dni_alpha"], 0.3)
                self.assertTrue(any(msg.startswith("Tile ") for _, msg in events))

                # Verify dark uint16 image retains uint16 dtype even when max < 256.
                dark_u16 = np.full((24, 24, 3), 120, dtype=np.uint16)
                out_u16, _ = engine.upscale(
                    dark_u16,
                    model_name="realesrgan_x4plus_student",
                    scale=4.0,
                    tile=24,
                    fp16=False,
                    backend="pytorch",
                )
                self.assertEqual(out_u16.dtype, np.uint16)
            finally:
                engine.clear_model_cache()
                engine.MODELS_ROOT = old_models_root
                if old_mock_env is None:
                    os.environ.pop("USE_MOCK_ENGINE", None)
                else:
                    os.environ["USE_MOCK_ENGINE"] = old_mock_env


@unittest.skipUnless(
    HAS_TORCH and HAS_ONNX and HAS_ONNXRUNTIME and HAS_CV2,
    "torch, onnx, onnxruntime, and cv2 required for ONNX dynamic export parity test",
)
class TestOnnxExportParity(unittest.TestCase):
    """Dynamic-axis ONNX export and ONNX Runtime serving parity tests."""

    def test_pytorch2onnx_dynamic_export_and_serve_onnx(self) -> None:
        import numpy as np
        import torch
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from serve import engine

        pt2onnx = _load_module_from_path(
            "test_pytorch2onnx",
            REALESRGAN_ROOT / "scripts" / "pytorch2onnx.py",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_dir = tmp / "realesrgan_x4plus_student" / "v1"
            model_dir.mkdir(parents=True)
            ckpt_path = model_dir / "net_g_ema.pth"
            onnx_path = model_dir / "model.onnx"

            net = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=48, num_block=16, num_grow_ch=24)
            torch.save({"params_ema": net.state_dict()}, ckpt_path)

            res = pt2onnx.export_to_onnx(
                input_path=ckpt_path,
                output_path=onnx_path,
                num_feat=48,
                num_block=16,
                num_grow_ch=24,
                scale=4,
                param_key="auto",
                opset=17,
                verify=True,
            )
            self.assertEqual(res["param_key"], "params_ema")
            self.assertEqual(len(res["max_abs_diffs"]), 2)
            for diff in res["max_abs_diffs"]:
                self.assertLessEqual(diff, 1e-4)

            old_models_root = engine.MODELS_ROOT
            old_mock_env = os.environ.get("USE_MOCK_ENGINE")
            engine.MODELS_ROOT = tmp
            os.environ["USE_MOCK_ENGINE"] = "0"
            engine.clear_model_cache()
            try:
                img = np.full((32, 32, 3), 128, dtype=np.uint8)
                out, meta = engine.upscale(
                    img,
                    model_name="realesrgan_x4plus_student",
                    scale=4.0,
                    tile=16,
                    tile_pad=8,
                    backend="onnx",
                )
                self.assertEqual(out.shape, (128, 128, 3))
                self.assertEqual(meta["backend"], "onnx")
            finally:
                engine.clear_model_cache()
                engine.MODELS_ROOT = old_models_root
                if old_mock_env is None:
                    os.environ.pop("USE_MOCK_ENGINE", None)
                else:
                    os.environ["USE_MOCK_ENGINE"] = old_mock_env


if __name__ == "__main__":
    unittest.main()
