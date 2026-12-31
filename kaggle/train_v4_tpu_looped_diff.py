"""GUI-Owl-Local V4 Apex — 12-Hour Kaggle TPU v5e-8 Curriculum (Exact Diff Loss).

Replaces killed GRPO/REINFORCE RL (`[G04]`: 114.8x gradient error, 34.4% zero-std collapse)
with Exact Differentiable Loss on `LoopedPointerHeadV2` (1.60M params, 5.72 ms CPU k=4):
  L_total = L_MIL + 0.08 * L_KL + L_off + L_HN(m=0.4, dilated) + L_wh + L_sink

Static XLA Buckets (TPU v5e-8, 128 GiB BF16):
  - Phase A (Stage-1 Global 960x512, S_pad=768): 4,500 steps (~288K views, ~6.0h)
  - Phase B (Stage-2 Crop 512x512, S_pad=512):   3,000 steps (~192K views, ~4.5h)

Zero-Leakage Open HF Data Mix (64-bit pHash dedup vs ScreenSpot-v1/v2/Pro + OSWorld-G):
  - 60% ServiceNow/GroundCUA (MIT)
  - 30% OS-Copilot/OS-Atlas-data (Apache-2.0)
  - 10% agentsea/wave-ui-25k (verify upstream card license)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class V4TPUCurriculumConfig:
    model_id: str = "mPLUG/GUI-Owl-1.5-4B-Instruct"
    global_batch_size: int = 64
    phase_a_steps: int = 4500
    phase_a_size: Tuple[int, int] = (960, 512)
    phase_a_s_pad: int = 768
    phase_b_steps: int = 3000
    phase_b_size: Tuple[int, int] = (512, 512)
    phase_b_s_pad: int = 512
    # LoRA & unfrozen modules
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lr_lora: float = 1.0e-4
    lr_mm_projector: float = 5.0e-5
    lr_head: float = 3.0e-4
    lr_head_phase_b_warmup: float = 1.5e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    # Loss weights (Wave 2-4 survived exact diff loss)
    w_mil: float = 1.0
    w_kl_tiebreaker: float = 0.08
    w_off: float = 1.0
    w_hn: float = 1.0
    hn_margin: float = 0.4
    w_wh: float = 0.25
    w_sink: float = 0.50
    absent_neg_frac: float = 0.18
    phase_shift_jitter_px: int = 16
    gui_overlay_max_iou: float = 0.15
    # Dataset weights
    mix_groundcua: float = 0.60
    mix_os_atlas: float = 0.30
    mix_wave_ui: float = 0.10


def layout_entropy_weight(num_boxes: int, min_side_px: float, is_icon_only: bool) -> float:
    """Zero-cost Layout-Entropy & tiny/unlabeled native icon oversampling factor."""
    if min_side_px < 18.0 or is_icon_only:
        return 2.0
    if num_boxes >= 40 or min_side_px < 24.0:
        return 1.5
    return 1.0


def build_exact_diff_loss_torch(cfg: V4TPUCurriculumConfig):
    """Return PyTorch Exact Differentiable Loss callable for TPU/XLA training."""
    import torch
    import torch.nn.functional as F

    def loss_fn(
        logits: torch.Tensor,          # (B, N)
        z_sink: torch.Tensor,          # (B,)
        pred_off: torch.Tensor,        # (B, 2) in [-0.55, 0.55]
        pred_log_wh: torch.Tensor,     # (B, 2)
        gt_mask: torch.Tensor,         # (B, N) binary inside GT bbox
        dilated_mask: torch.Tensor,    # (B, N) 1-patch dilated GT mask
        gt_center_dist: torch.Tensor,  # (B, N) Gaussian soft target centered on GT
        gt_off: torch.Tensor,          # (B, 2) target sub-patch offset
        gt_log_wh: torch.Tensor,       # (B, 2) target log(w, h)
        is_absent: torch.Tensor,       # (B,) bool
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        present = ~is_absent
        all_logits = torch.cat([logits, z_sink.unsqueeze(-1)], dim=-1)  # (B, N+1)
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()

        # 1. Pure L_MIL on present samples
        mil_mass = (p * gt_mask).sum(dim=-1).clamp_min(1e-7)
        l_mil = (-torch.log(mil_mass)[present]).mean() if present.any() else logits.sum() * 0.0

        # 2. Small 0.08 * L_KL center tie-breaker (avoids -0.7445 gradient conflict)
        kl_target = gt_center_dist / gt_center_dist.sum(dim=-1, keepdim=True).clamp_min(1e-7)
        l_kl = (-(kl_target * log_p).sum(dim=-1)[present]).mean() if present.any() else logits.sum() * 0.0

        # 3. Local 0.55*tanh sub-patch offset regression
        l_off = F.smooth_l1_loss(pred_off[present], gt_off[present]) if present.any() else logits.sum() * 0.0

        # 4. Dilated-mask hard-negative margin loss (m=0.4)
        neg_logits = logits.masked_fill(dilated_mask > 0.5, -1e4)
        pos_max = logits.masked_fill(gt_mask < 0.5, -1e4).max(dim=-1).values
        neg_max = neg_logits.max(dim=-1).values
        l_hn = F.relu(cfg.hn_margin + neg_max - pos_max)[present].mean() if present.any() else logits.sum() * 0.0

        # 5. Auxiliary log(w, h) box size loss
        l_wh = F.smooth_l1_loss(pred_log_wh[present], gt_log_wh[present]) if present.any() else logits.sum() * 0.0

        # 6. Explicit <ABSENT> z_sink classification loss
        if is_absent.any():
            log_p_all = F.log_softmax(all_logits, dim=-1)
            l_sink = (-log_p_all[is_absent, -1]).mean()
        else:
            l_sink = logits.sum() * 0.0

        total = (
            cfg.w_mil * l_mil
            + cfg.w_kl_tiebreaker * l_kl
            + cfg.w_off * l_off
            + cfg.w_hn * l_hn
            + cfg.w_wh * l_wh
            + cfg.w_sink * l_sink
        )
        metrics = {
            "loss": float(total.detach().item()),
            "l_mil": float(l_mil.detach().item()),
            "l_kl": float(l_kl.detach().item()),
            "l_off": float(l_off.detach().item()),
            "l_hn": float(l_hn.detach().item()),
            "l_wh": float(l_wh.detach().item()),
            "l_sink": float(l_sink.detach().item()),
        }
        return total, metrics

    return loss_fn


def print_dry_run_plan() -> None:
    cfg = V4TPUCurriculumConfig()
    plan = {
        "status": "STAGED_READY_AFTER_NB2",
        "model": cfg.model_id,
        "head": "LoopedPointerHeadV2 (1.60M params, 5.72 ms CPU k=4)",
        "objective": "Exact Diff Loss (L_MIL + 0.08*L_KL + L_off + L_HN(m=0.4) + L_wh + L_sink)",
        "total_steps": cfg.phase_a_steps + cfg.phase_b_steps,
        "approx_views": (cfg.phase_a_steps + cfg.phase_b_steps) * cfg.global_batch_size,
        "static_xla_buckets": [
            {"phase": "A", "size": cfg.phase_a_size, "s_pad": cfg.phase_a_s_pad, "steps": cfg.phase_a_steps},
            {"phase": "B", "size": cfg.phase_b_size, "s_pad": cfg.phase_b_s_pad, "steps": cfg.phase_b_steps},
        ],
        "dataset_mix": {
            "ServiceNow/GroundCUA": cfg.mix_groundcua,
            "OS-Copilot/OS-Atlas-data": cfg.mix_os_atlas,
            "agentsea/wave-ui-25k": cfg.mix_wave_ui,
        },
        "leakage_firewall": "64-bit pHash/dHash Hamming<=6 vs ScreenSpot-v1/v2/Pro + OSWorld-G",
    }
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    print_dry_run_plan()
