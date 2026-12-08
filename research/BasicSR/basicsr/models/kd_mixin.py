import contextlib
from copy import deepcopy
from typing import Any

import torch
from torch import nn

from basicsr.archs import build_network
from basicsr.losses import build_loss

_DEFAULT_STUDENT_KD_LAYERS: tuple[int, ...] = (3, 7, 11, 15)
_DEFAULT_TEACHER_KD_LAYERS: tuple[int, ...] = (5, 11, 17, 22)
_NON_LOSS_FEAT_KEYS = frozenset({'student_layers', 'teacher_layers', 'layer_weights'})


class KnowledgeDistillationMixin:
    """Shared Knowledge Distillation and optional CUDA AMP mixin for RealESRGAN and RealESRNet."""

    def __init__(self, opt: dict[str, Any]) -> None:
        self.teacher_net: nn.Module | None = None
        self.cri_dist: nn.Module | None = None
        self.cri_feat_dist: nn.Module | None = None
        self.feat_adapters: nn.ModuleDict | None = None
        self._student_kd_layers: tuple[int, ...] = ()
        self._teacher_kd_layers: tuple[int, ...] = ()
        self._kd_layer_pairs: list[tuple[str, str, str, float]] = []
        self.use_amp: bool = False
        self._amp_dtype: torch.dtype = torch.float16
        self.scaler_g: Any = None
        self.scaler_d: Any = None
        super().__init__(opt)

    def init_training_settings(self) -> None:
        """Initialize KD teacher, adapters, and AMP before base optimizer setup."""
        self._init_kd_settings()
        self._init_amp_settings()
        super().init_training_settings()

    def _init_amp_settings(self) -> None:
        """Initialize mixed-precision state safely, disabling AMP on CPU."""
        train_opt = self.opt.get('train', {})
        amp_requested = bool(self.opt.get('use_amp', train_opt.get('use_amp', False)))
        self.use_amp = amp_requested and self.device.type == 'cuda'

        amp_dtype_name = str(self.opt.get('amp_dtype', train_opt.get('amp_dtype', 'float16'))).lower()
        if self.use_amp and amp_dtype_name in ('bf16', 'bfloat16') and torch.cuda.is_bf16_supported():
            self._amp_dtype = torch.bfloat16
        else:
            self._amp_dtype = torch.float16

        use_scaler = self.use_amp and self._amp_dtype == torch.float16
        self.scaler_g = self._create_grad_scaler(enabled=use_scaler)
        self.scaler_d = self._create_grad_scaler(enabled=use_scaler)

    @staticmethod
    def _create_grad_scaler(enabled: bool) -> Any:
        if not enabled:
            return None
        if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
            return torch.amp.GradScaler('cuda', enabled=True)
        return torch.cuda.amp.GradScaler(enabled=True)

    def _autocast_ctx(self) -> Any:
        if not self.use_amp:
            return contextlib.nullcontext()
        if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
            return torch.amp.autocast('cuda', dtype=self._amp_dtype, enabled=True)
        return torch.cuda.amp.autocast(dtype=self._amp_dtype, enabled=True)

    @staticmethod
    def _scale_backward(loss: torch.Tensor, scaler: Any) -> None:
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

    @staticmethod
    def _step_optimizer(optimizer: torch.optim.Optimizer, scaler: Any) -> None:
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

    def _init_kd_settings(self) -> None:
        """Initialize frozen teacher network, KD losses, and 1x1 channel adapters."""
        self.teacher_net = None
        self.cri_dist = None
        self.cri_feat_dist = None
        self.feat_adapters = None
        self._student_kd_layers = ()
        self._teacher_kd_layers = ()
        self._kd_layer_pairs = []

        if not self.opt.get('use_distillation', False):
            return

        teacher_opt = self.opt.get('network_teacher') or self.opt.get('teacher_network')
        if not teacher_opt:
            raise ValueError("use_distillation is True, but 'network_teacher' is missing in options.")

        path_opt = self.opt.get('path', {})
        teacher_path = path_opt.get('pretrain_network_teacher')
        if not teacher_path:
            raise ValueError("use_distillation is True, but 'path.pretrain_network_teacher' is missing in options.")

        param_key_teacher = path_opt.get('param_key_teacher', 'params_ema')
        self.teacher_net = build_network(teacher_opt).to(self.device)
        self.load_network(self.teacher_net, teacher_path, strict=True, param_key=param_key_teacher)
        self.teacher_net.eval()
        self.teacher_net.requires_grad_(False)

        train_opt = self.opt.get('train', {})
        if train_opt.get('distillation_opt'):
            dist_opt = deepcopy(train_opt['distillation_opt'])
            dist_opt.pop('target', None)
            self.cri_dist = build_loss(dist_opt).to(self.device)

        if train_opt.get('feature_distillation_opt'):
            feat_cfg = deepcopy(train_opt['feature_distillation_opt'])
            student_layers, teacher_layers, weights = self._parse_kd_layer_config(feat_cfg)
            feat_loss_opt = {k: v for k, v in feat_cfg.items() if k not in _NON_LOSS_FEAT_KEYS}
            self.cri_feat_dist = build_loss(feat_loss_opt).to(self.device)
            self._build_feat_adapters(student_layers, teacher_layers, weights, teacher_opt)

    @staticmethod
    def _parse_kd_layer_config(feat_cfg: dict[str, Any]) -> tuple[list[int], list[int], list[float]]:
        """Parse student/teacher RRDB layer pairs and per-layer weights."""
        has_explicit_layers = 'student_layers' in feat_cfg or 'teacher_layers' in feat_cfg
        raw_weights = feat_cfg.get('layer_weights')

        if not has_explicit_layers and isinstance(raw_weights, dict):
            student_layers = [int(str(k).removeprefix('block_')) for k in raw_weights]
            teacher_layers = list(student_layers)
            weights = [float(w) for w in raw_weights.values()]
            return student_layers, teacher_layers, weights

        student_layers = [int(i) for i in feat_cfg.get('student_layers', _DEFAULT_STUDENT_KD_LAYERS)]
        teacher_layers = [int(i) for i in feat_cfg.get('teacher_layers', _DEFAULT_TEACHER_KD_LAYERS)]
        if len(student_layers) != len(teacher_layers):
            raise ValueError(
                f'student_layers ({len(student_layers)}) and teacher_layers ({len(teacher_layers)}) must match.'
            )
        if not student_layers:
            raise ValueError('student_layers and teacher_layers must not be empty.')

        if isinstance(raw_weights, dict):
            default_weight = 1.0 / len(student_layers)
            weights = [
                float(raw_weights.get(f'block_{s_idx}', raw_weights.get(s_idx, default_weight)))
                for s_idx in student_layers
            ]
        elif isinstance(raw_weights, (list, tuple)):
            if len(raw_weights) != len(student_layers):
                raise ValueError(
                    f'layer_weights ({len(raw_weights)}) must match student_layers ({len(student_layers)}).'
                )
            weights = [float(w) for w in raw_weights]
        elif raw_weights is None:
            weights = [1.0 / len(student_layers)] * len(student_layers)
        else:
            raise TypeError(f'Unsupported layer_weights type: {type(raw_weights).__name__}')

        return student_layers, teacher_layers, weights

    def _build_feat_adapters(
        self,
        student_layers: list[int],
        teacher_layers: list[int],
        weights: list[float],
        teacher_opt: dict[str, Any],
    ) -> None:
        """Create 1x1 conv channel adapters (or Identity) on self.device for each matched layer pair."""
        student_ch = int(self.opt['network_g'].get('num_feat', 64))
        teacher_ch = int(teacher_opt.get('num_feat', 64))

        adapters: dict[str, nn.Module] = {}
        layer_pairs: list[tuple[str, str, str, float]] = []
        for s_idx, t_idx, weight in zip(student_layers, teacher_layers, weights):
            s_key = f'block_{s_idx}'
            t_key = f'block_{t_idx}'
            adapter_key = f'{s_key}_to_{t_key}'
            if adapter_key not in adapters:
                adapters[adapter_key] = (
                    nn.Conv2d(student_ch, teacher_ch, kernel_size=1)
                    if student_ch != teacher_ch
                    else nn.Identity()
                )
            layer_pairs.append((s_key, t_key, adapter_key, weight))

        self.feat_adapters = nn.ModuleDict(adapters).to(self.device)
        self._student_kd_layers = tuple(student_layers)
        self._teacher_kd_layers = tuple(teacher_layers)
        self._kd_layer_pairs = layer_pairs

    def _is_kd_enabled(self) -> bool:
        return bool(self.opt.get('use_distillation', False) and self.teacher_net is not None)

    def _get_kd_optim_params(self) -> list[nn.Parameter]:
        """Return trainable parameters of feature distillation adapters."""
        if self.feat_adapters is None:
            return []
        return [param for param in self.feat_adapters.parameters() if param.requires_grad]

    def _forward_with_kd(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        """Run single-pass forward with features for student and frozen teacher."""
        if self.teacher_net is None:
            raise RuntimeError('Knowledge distillation requested, but teacher_net is not initialized.')
        student_out, student_feats = self.get_bare_model(self.net_g).forward_with_features(
            x, self._student_kd_layers
        )
        with torch.no_grad():
            teacher_out, teacher_feats = self.teacher_net.forward_with_features(x, self._teacher_kd_layers)
        return student_out, student_feats, teacher_out, teacher_feats

    def _compute_kd_losses(
        self,
        student_out: torch.Tensor,
        student_feats: dict[str, torch.Tensor],
        teacher_out: torch.Tensor,
        teacher_feats: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute exact output and feature KD losses without reusing cri_pix."""
        l_g_dist: torch.Tensor | None = None
        if self.cri_dist is not None:
            l_g_dist = self.cri_dist(student_out, teacher_out.detach())

        l_g_feat_dist: torch.Tensor | None = None
        if self.cri_feat_dist is not None and self.feat_adapters is not None and self._kd_layer_pairs:
            l_g_feat_dist = student_out.new_zeros(())
            for s_key, t_key, adapter_key, weight in self._kd_layer_pairs:
                adapted_feat = self.feat_adapters[adapter_key](student_feats[s_key])
                l_g_feat_dist = l_g_feat_dist + weight * self.cri_feat_dist(
                    adapted_feat, teacher_feats[t_key].detach()
                )

        return l_g_dist, l_g_feat_dist
