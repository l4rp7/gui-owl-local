"""Phase 0 zero-retrain & Phase 3 lean-harness math utilities for GUI-Owl-Local V4 Apex.

Implements:
  - Normalized entropy ratio H_tilde = H / ln(N) in [0, 1] for Stage-2 Skip-Zoom.
  - Jacobian-corrected log-density fusion between Stage-1 and Stage-2 Shift-Inward crops.
  - Patch-stride-scaled soft Gaussian retry mask (scale-invariant across 1080p/1440p/4K).
  - Control-label destructive verb safety gate.
"""

from __future__ import annotations

import math
import re
from typing import Optional, Tuple

import numpy as np


_DESTRUCTIVE_VERBS_RE = re.compile(
    r"\b(delete|remove|erase|destroy|purge|drop|format|wipe|reset|send|submit|"
    r"purchase|buy|pay|checkout|transfer|wire|refund|cancel\s+subscription|"
    r"revoke|unsubscribe|terminate|uninstall)\b",
    re.IGNORECASE,
)


def normalized_entropy_ratio(probs_2d: np.ndarray, eps: float = 1e-12) -> float:
    """Return normalized Shannon entropy H(p) / ln(N) strictly in [0.0, 1.0].

    Fixes the negative `1 - H_1` bug when N > e.
    """
    p = np.asarray(probs_2d, dtype=np.float64).reshape(-1)
    p = np.clip(p, 0.0, None)
    s = float(p.sum())
    if s <= eps or p.size <= 1:
        return 1.0 if p.size > 1 else 0.0
    p = p / s
    h = -float(np.sum(p * np.log(np.clip(p, eps, None))))
    return float(np.clip(h / math.log(float(p.size)), 0.0, 1.0))


def fuse_stage1_stage2_log_density(
    p1: np.ndarray,
    p2: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    full_size: Tuple[int, int],
    w_s2: float = 1.0,
    eps: float = 1e-12,
) -> Tuple[Tuple[float, float], float, float]:
    """Fuse Stage-1 and Stage-2 distributions via Jacobian-corrected screen log-density.

    Converting conditional crop probability p2 (over area fraction a = (cw*ch)/(fw*fh))
    to screen-normalized density divides by dA2_screen = a / N2 (adding -ln(a) = +ln(s_x*s_y)
    relative to crop-normalized density), eliminating the ~1.8326 nat bias on 40% crops.

    Returns:
      (best_xy_norm01, fused_peak_log_dens, s2_minus_s1_peak_delta)
    """
    p1_a = np.asarray(p1, dtype=np.float64)
    p2_a = np.asarray(p2, dtype=np.float64)
    p1_a = np.clip(p1_a, 0.0, None)
    p2_a = np.clip(p2_a, 0.0, None)
    p1_a /= max(float(p1_a.sum()), eps)
    p2_a /= max(float(p2_a.sum()), eps)

    h1, w1 = p1_a.shape
    h2, w2 = p2_a.shape
    fw, fh = max(1.0, float(full_size[0])), max(1.0, float(full_size[1]))
    left, top, right, bottom = crop_box
    x0, y0 = left / fw, top / fh
    x1, y1 = right / fw, bottom / fh
    cw_n = max(x1 - x0, eps)
    ch_n = max(y1 - y0, eps)
    area_frac = max(cw_n * ch_n, eps)

    # Stage-1 patch centers & per-unit-screen-area density
    gx1 = (np.arange(w1) + 0.5) / w1
    gy1 = (np.arange(h1) + 0.5) / h1
    X1, Y1 = np.meshgrid(gx1, gy1)
    dA1 = 1.0 / float(h1 * w1)
    log_dens1 = np.log(np.clip(p1_a, eps, None)) - math.log(dA1)

    in_crop = (X1 >= x0) & (X1 <= x1) & (Y1 >= y0) & (Y1 <= y1)
    p_crop_mass = float(np.clip(p1_a[in_crop].sum(), eps, 1.0))

    # Stage-2 patch centers in normalized screen coordinates
    dA2_screen = area_frac / float(h2 * w2)
    log_dens2 = (
        np.log(np.clip(p2_a, eps, None))
        + math.log(p_crop_mass)
        - math.log(dA2_screen)
    )

    peak1 = float(log_dens1.max())
    peak2 = float(log_dens2.max())

    # Compare weighted Stage-2 crop peak against Stage-1 outside-crop peak
    outside_peak = float(log_dens1[~in_crop].max()) if np.any(~in_crop) else -1e9
    if peak2 * w_s2 >= outside_peak * (2.0 - w_s2 if w_s2 < 1.0 else 1.0):
        idx = int(np.argmax(log_dens2))
        iy, ix = divmod(idx, w2)
        bx = x0 + ((ix + 0.5) / w2) * cw_n
        by = y0 + ((iy + 0.5) / h2) * ch_n
        return (float(bx), float(by)), peak2, float(peak2 - peak1)

    idx = int(np.argmax(log_dens1))
    iy, ix = divmod(idx, w1)
    bx = (ix + 0.5) / w1
    by = (iy + 0.5) / h1
    return (float(bx), float(by)), peak1, float(peak2 - peak1)


def patch_stride_retry_mask(
    probs_2d: np.ndarray,
    bad_xy_norm01: Tuple[float, float],
    sigma_strides: float = 0.75,
    strength: float = 0.99,
) -> np.ndarray:
    """Apply a scale-invariant soft Gaussian retry suppression mask in patch-stride units.

    Fixes the 4K HiDPI failure where a hardcoded 3px mask becomes sub-patch (~0.07 patch)
    and yields ~0.0000 suppression against repeat argmax clicks.
    """
    p = np.asarray(probs_2d, dtype=np.float64)
    h, w = p.shape
    ys, xs = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    bx = bad_xy_norm01[0] * w
    by = bad_xy_norm01[1] * h
    dist_sq = (xs - bx) ** 2 + (ys - by) ** 2
    sigma = max(float(sigma_strides), 1e-3)
    gauss = np.exp(-0.5 * dist_sq / (sigma * sigma))
    masked = p * (1.0 - float(np.clip(strength, 0.0, 1.0)) * gauss)
    s = float(masked.sum())
    return masked / s if s > 1e-12 else p.copy()


def is_destructive_label(label: Optional[str]) -> bool:
    """Phase 3 semantic verb safety gate for target UI control labels."""
    if not label:
        return False
    return bool(_DESTRUCTIVE_VERBS_RE.search(label))
