"""Rank-128 <ACTOR> Bilinear Pointer Head, SafeGround uncertainty, and 2-stage ZoomClick.

Provides both:
  - `NumpyBilinearPointerHead`: zero-PyTorch FP32 runtime for lightweight local desktop inference.
  - `BilinearPointerHead`: PyTorch `nn.Module` (when PyTorch is available) for Kaggle 2xT4 training
    and post-quantization calibration.

Exact parameter count at d_model=2560, rank=128, use_rmsnorm=True, bias=False:
  2 * (2560 + 2560 * 128) + 1 = 660,481 params.
"""

from __future__ import annotations

import math
from pathlib import Path
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


class EngineMode(str, Enum):
    FAST_POINTER = "FAST_POINTER"
    REFLECT_COT = "REFLECT_COT"


@dataclass(frozen=True)
class SafeGroundConfig:
    sigma_factor: float = 4.0
    lambda_1: float = 1.0
    lambda_2: float = 0.5
    tau_act: float = 0.05
    alpha: float = 0.05
    delta: float = 0.05
    max_axial_entropy: float = 1.15


@dataclass(frozen=True)
class ZoomClickConfig:
    stage1_size: Tuple[int, int] = (960, 512)
    stage1_grid: Tuple[int, int] = (30, 16)
    stage2_size: Tuple[int, int] = (512, 512)
    stage2_grid: Tuple[int, int] = (16, 16)
    crop_fraction: float = 0.35
    min_crop_px: int = 256


@dataclass(frozen=True)
class PointerResult:
    x_norm1000: float
    y_norm1000: float
    stage: int
    mode: EngineMode
    axial_entropy: float
    u_ta: float
    u_ie: float
    u_cd: float
    u_total: float
    abstain: bool
    crop_box: Optional[Tuple[int, int, int, int]] = None


def _np_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x_f32 = np.asarray(x, dtype=np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x_f32 * x_f32, axis=-1, keepdims=True) + np.float32(eps))
    return (x_f32 * inv_rms) * weight.astype(np.float32, copy=False)


class NumpyBilinearPointerHead:
    """Zero-PyTorch FP32 rank-128 bilinear pointer head (exact parity with BilinearPointerHead)."""

    def __init__(
        self,
        d_model: int = 2560,
        rank: int = 128,
        use_rmsnorm: bool = True,
        eps: float = 1e-6,
        seed: int = 0,
    ) -> None:
        self.d_model = d_model
        self.rank = rank
        self.use_rmsnorm = use_rmsnorm
        self.eps = eps
        rng = np.random.default_rng(seed)
        bound = 1.0 / math.sqrt(float(d_model))
        self.q_norm_weight = np.ones((d_model,), dtype=np.float32) if use_rmsnorm else None
        self.k_norm_weight = np.ones((d_model,), dtype=np.float32) if use_rmsnorm else None
        self.q_proj_weight = rng.uniform(-bound, bound, size=(rank, d_model)).astype(np.float32)
        self.k_proj_weight = rng.uniform(-bound, bound, size=(rank, d_model)).astype(np.float32)
        self.log_scale = np.array(math.log(1.0 / math.sqrt(float(rank))), dtype=np.float32)

    def param_count(self) -> int:
        total = self.q_proj_weight.size + self.k_proj_weight.size + self.log_scale.size
        if self.q_norm_weight is not None:
            total += self.q_norm_weight.size
        if self.k_norm_weight is not None:
            total += self.k_norm_weight.size
        return int(total)

    def state_dict_numpy(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {
            "q_proj.weight": self.q_proj_weight,
            "k_proj.weight": self.k_proj_weight,
            "log_scale": self.log_scale,
        }
        if self.q_norm_weight is not None:
            out["q_norm.weight"] = self.q_norm_weight
        if self.k_norm_weight is not None:
            out["k_norm.weight"] = self.k_norm_weight
        return out

    def load_state_dict_numpy(self, weights: Dict[str, np.ndarray]) -> None:
        self.q_proj_weight = np.asarray(weights["q_proj.weight"], dtype=np.float32).copy()
        self.k_proj_weight = np.asarray(weights["k_proj.weight"], dtype=np.float32).copy()
        self.log_scale = np.asarray(weights["log_scale"], dtype=np.float32).reshape(())
        if self.use_rmsnorm:
            if "q_norm.weight" in weights:
                self.q_norm_weight = np.asarray(weights["q_norm.weight"], dtype=np.float32).copy()
            if "k_norm.weight" in weights:
                self.k_norm_weight = np.asarray(weights["k_norm.weight"], dtype=np.float32).copy()

    @classmethod
    def from_npz(cls, path: str | Path, eps: float = 1e-6) -> "NumpyBilinearPointerHead":
        """Load trained pointer head weights from a .npz archive (supports underscore and dotted keys)."""
        alias = {
            "q_proj_weight": "q_proj.weight",
            "k_proj_weight": "k_proj.weight",
            "q_norm_weight": "q_norm.weight",
            "k_norm_weight": "k_norm.weight",
            "log_scale": "log_scale",
        }
        with np.load(path, allow_pickle=False) as z:
            raw = {alias.get(k, k): np.asarray(z[k], dtype=np.float32) for k in z.files}
        for req_k in ("q_proj.weight", "k_proj.weight", "log_scale"):
            if req_k not in raw:
                raise KeyError(f"Missing required pointer key: {req_k}")
        for k, arr in raw.items():
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in pointer tensor: {k}")
        rank, d_model = raw["q_proj.weight"].shape
        if raw["k_proj.weight"].shape != (rank, d_model):
            raise ValueError(f"k_proj shape {raw['k_proj.weight'].shape} != {(rank, d_model)}")
        if raw["log_scale"].size != 1:
            raise ValueError(f"log_scale must be scalar, got shape {raw['log_scale'].shape}")
        has_qn, has_kn = "q_norm.weight" in raw, "k_norm.weight" in raw
        if has_qn != has_kn:
            raise ValueError("Both q_norm.weight and k_norm.weight are required when using RMSNorm")
        use_rmsnorm = has_qn and has_kn
        if use_rmsnorm:
            for nk in ("q_norm.weight", "k_norm.weight"):
                if raw[nk].shape != (d_model,):
                    raise ValueError(f"{nk} shape {raw[nk].shape} != {(d_model,)}")
        head = cls(d_model=int(d_model), rank=int(rank), use_rmsnorm=use_rmsnorm, eps=eps)
        head.load_state_dict_numpy(raw)
        return head

    def forward(
        self,
        actor_hidden: np.ndarray,
        visual_hidden: np.ndarray,
        visual_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        q_in = np.asarray(actor_hidden, dtype=np.float32)
        k_in = np.asarray(visual_hidden, dtype=np.float32)
        squeeze_batch = False
        if q_in.ndim == 1:
            q_in = q_in[None, :]
            squeeze_batch = True
        if k_in.ndim == 2:
            k_in = k_in[None, :, :]
        if self.q_norm_weight is not None:
            q_in = _np_rmsnorm(q_in, self.q_norm_weight, eps=self.eps)
        if self.k_norm_weight is not None:
            k_in = _np_rmsnorm(k_in, self.k_norm_weight, eps=self.eps)
        q = q_in @ self.q_proj_weight.T
        k = k_in @ self.k_proj_weight.T
        scale = float(np.exp(np.clip(float(self.log_scale), -4.0, 4.0)))
        logits = np.einsum("br,bnr->bn", q, k) * np.float32(scale)
        if visual_mask is not None:
            mask = np.asarray(visual_mask, dtype=bool)
            if mask.ndim == 1:
                mask = mask[None, :]
            logits = np.where(mask, logits, np.float32(-1e4))
        return logits[0] if squeeze_batch else logits

    __call__ = forward


if HAS_TORCH:

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x_f32 = x.float()
            norm = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (x_f32 * norm) * self.weight


    class BilinearPointerHead(nn.Module):
        def __init__(
            self,
            d_model: int = 2560,
            rank: int = 128,
            use_rmsnorm: bool = True,
            bias: bool = False,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.rank = rank
            self.use_rmsnorm = use_rmsnorm
            self.q_norm = RMSNorm(d_model) if use_rmsnorm else nn.Identity()
            self.k_norm = RMSNorm(d_model) if use_rmsnorm else nn.Identity()
            self.q_proj = nn.Linear(d_model, rank, bias=bias, dtype=torch.float32)
            self.k_proj = nn.Linear(d_model, rank, bias=bias, dtype=torch.float32)
            self.log_scale = nn.Parameter(
                torch.tensor(math.log(1.0 / math.sqrt(float(rank))), dtype=torch.float32)
            )
            self.float()

        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def to_numpy_head(self) -> NumpyBilinearPointerHead:
            np_head = NumpyBilinearPointerHead(
                d_model=self.d_model, rank=self.rank, use_rmsnorm=self.use_rmsnorm
            )
            sd = {k: v.detach().cpu().float().numpy() for k, v in self.state_dict().items()}
            np_head.load_state_dict_numpy(sd)
            return np_head

        def forward(
            self,
            actor_hidden: torch.Tensor,
            visual_hidden: torch.Tensor,
            visual_mask: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            device = self.q_proj.weight.device
            q_in = actor_hidden.to(device=device, dtype=torch.float32)
            k_in = visual_hidden.to(device=device, dtype=torch.float32)
            q = self.q_proj(self.q_norm(q_in)).unsqueeze(1)
            k = self.k_proj(self.k_norm(k_in))
            scale = self.log_scale.clamp(min=-4.0, max=4.0).exp()
            logits = torch.bmm(q, k.transpose(1, 2)).squeeze(1) * scale
            if visual_mask is not None:
                mask = visual_mask.to(device=device, dtype=torch.bool)
                logits = logits.masked_fill(~mask, -1e4)
            return logits
else:
    BilinearPointerHead = NumpyBilinearPointerHead  # type: ignore[misc,assignment]


def softmax_1d(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def normalized_axial_entropy(
    probs_2d: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[float, float, float]:
    p = np.asarray(probs_2d, dtype=np.float64)
    p = np.clip(p, 0.0, None)
    s = p.sum()
    if s <= eps:
        return 1.0, 1.0, 2.0
    p /= s
    h_p, w_p = p.shape
    px = p.sum(axis=0)
    py = p.sum(axis=1)
    hx = -float(np.sum(px * np.log(np.clip(px, eps, None))))
    hy = -float(np.sum(py * np.log(np.clip(py, eps, None))))
    hx_n = hx / math.log(max(w_p, 2))
    hy_n = hy / math.log(max(h_p, 2))
    return hx_n, hy_n, hx_n + hy_n


def safeground_uncertainty(
    probs_2d: np.ndarray,
    cfg: SafeGroundConfig = SafeGroundConfig(),
    coords_history: Optional[np.ndarray] = None,
    eps: float = 1e-12,
) -> Tuple[float, float, float, float]:
    p = np.asarray(probs_2d, dtype=np.float64)
    p = np.clip(p, 0.0, None)
    p /= max(p.sum(), eps)
    h_p, w_p = p.shape
    ys, xs = np.meshgrid(
        (np.arange(h_p) + 0.5) / h_p,
        (np.arange(w_p) + 0.5) / w_p,
        indexing="ij",
    )
    mu_x = float(np.sum(p * xs))
    mu_y = float(np.sum(p * ys))
    var_x = float(np.sum(p * (xs - mu_x) ** 2))
    var_y = float(np.sum(p * (ys - mu_y) ** 2))
    u_ta = min(1.0, cfg.sigma_factor * math.sqrt(max(0.0, var_x + var_y)))
    _, _, h_axial = normalized_axial_entropy(p, eps=eps)
    u_ie = h_axial / 2.0
    if coords_history is not None and len(coords_history) >= 2:
        pts = np.asarray(coords_history, dtype=np.float64)
        mean = pts.mean(axis=0, keepdims=True)
        u_cd = float(np.mean(np.linalg.norm(pts - mean, axis=-1)))
    else:
        u_cd = 0.0
    u_total = u_ta + cfg.lambda_1 * u_ie + cfg.lambda_2 * u_cd
    return u_ta, u_ie, u_cd, u_total


def soft_argmax_2d(probs_2d: np.ndarray, eps: float = 1e-12) -> Tuple[float, float]:
    p = np.asarray(probs_2d, dtype=np.float64)
    p = np.clip(p, 0.0, None)
    p /= max(p.sum(), eps)
    h_p, w_p = p.shape
    ys, xs = np.meshgrid(
        (np.arange(h_p) + 0.5) / h_p,
        (np.arange(w_p) + 0.5) / w_p,
        indexing="ij",
    )
    return float(np.sum(p * xs)), float(np.sum(p * ys))


def stage2_crop_box(
    img_size: Tuple[int, int],
    center_norm: Tuple[float, float],
    cfg: ZoomClickConfig = ZoomClickConfig(),
) -> Tuple[int, int, int, int]:
    w, h = img_size
    side = max(cfg.min_crop_px, int(round(min(w, h) * cfg.crop_fraction)))
    side = min(side, w, h)
    cx = int(round(center_norm[0] * (w - 1)))
    cy = int(round(center_norm[1] * (h - 1)))
    left = max(0, min(w - side, cx - side // 2))
    top = max(0, min(h - side, cy - side // 2))
    return left, top, left + side, top + side


def prepare_zoomclick_stage(
    image: Image.Image,
    stage: int = 1,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    cfg: ZoomClickConfig = ZoomClickConfig(),
) -> Tuple[Image.Image, Tuple[int, int]]:
    if stage == 1:
        return image.resize(cfg.stage1_size, Image.Resampling.BILINEAR), cfg.stage1_grid
    if stage == 2:
        if crop_box is None:
            raise ValueError("stage=2 requires crop_box")
        crop = image.crop(crop_box)
        return crop.resize(cfg.stage2_size, Image.Resampling.BILINEAR), cfg.stage2_grid
    raise ValueError(f"Unsupported ZoomClick stage: {stage}")


class ModeController:
    def __init__(self, sg_cfg: SafeGroundConfig = SafeGroundConfig()) -> None:
        self.sg_cfg = sg_cfg

    def decide(
        self,
        probs_2d: np.ndarray,
        coords_history: Optional[np.ndarray] = None,
    ) -> Tuple[EngineMode, float, float, float, float, float, bool]:
        _, _, h_axial = normalized_axial_entropy(probs_2d)
        u_ta, u_ie, u_cd, u_total = safeground_uncertainty(
            probs_2d, cfg=self.sg_cfg, coords_history=coords_history
        )
        effective_tau = max(0.0, self.sg_cfg.tau_act + self.sg_cfg.alpha + self.sg_cfg.delta)
        needs_reflect = (h_axial > self.sg_cfg.max_axial_entropy) or (u_total > effective_tau)
        mode = EngineMode.REFLECT_COT if needs_reflect else EngineMode.FAST_POINTER
        abstain = needs_reflect and (u_total > 2.0 * effective_tau)
        return mode, h_axial, u_ta, u_ie, u_cd, u_total, abstain


def project_crop_point(
    pt_in_crop: Tuple[float, float],
    crop_box: Tuple[int, int, int, int],
    full_size: Tuple[int, int],
) -> Tuple[float, float]:
    left, top, right, bottom = crop_box
    cw, ch = max(1, right - left), max(1, bottom - top)
    fw, fh = max(1, full_size[0]), max(1, full_size[1])
    px = left + pt_in_crop[0] * cw
    py = top + pt_in_crop[1] * ch
    return (
        max(0.0, min(1000.0, (px / fw) * 1000.0)),
        max(0.0, min(1000.0, (py / fh) * 1000.0)),
    )
