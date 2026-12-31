"""Unit tests for Phase 0 zero-retrain upgrades, Phase 3 harness math, and LoopedPointerHeadV2."""

from __future__ import annotations

import time

import numpy as np
from PIL import Image

from engine.gui_owl.phase0 import (
    fuse_stage1_stage2_log_density,
    is_destructive_label,
    normalized_entropy_ratio,
    patch_stride_retry_mask,
)
from engine.gui_owl.pointer_head import NumpyBilinearPointerHead, stage2_crop_box
from engine.gui_owl.pointer_head_v2 import LoopedPointerHeadV2
from engine.gui_owl.server import GuiOwlEngine


def test_normalized_entropy_ratio_bounds():
    uniform = np.ones((16, 30), dtype=np.float64) / 480.0
    assert abs(normalized_entropy_ratio(uniform) - 1.0) < 1e-6

    sharp = np.zeros((16, 30), dtype=np.float64)
    sharp[4, 7] = 1.0
    assert normalized_entropy_ratio(sharp) < 1e-6


def test_shift_inward_crop_retains_full_edge_area():
    box = stage2_crop_box((1920, 1080), (0.0, 0.0))
    left, top, right, bottom = box
    assert left == 0 and top == 0
    assert (right - left) == (bottom - top) >= 256


def test_jacobian_log_density_fusion_parity_across_resolutions():
    tx, ty, sigma = 0.35, 0.40, 0.03
    gx1 = (np.arange(30) + 0.5) / 30.0
    gy1 = (np.arange(16) + 0.5) / 16.0
    X1, Y1 = np.meshgrid(gx1, gy1)
    p1 = np.exp(-0.5 * ((X1 - tx) ** 2 + (Y1 - ty) ** 2) / sigma ** 2)
    p1 /= p1.sum()

    for W, H in [(1920, 1080), (2560, 1440), (3840, 2160)]:
        cw, ch = int(0.40 * W), int(0.40 * H)
        x0 = int(np.clip(tx * W - cw / 2, 0, W - cw))
        y0 = int(np.clip(ty * H - ch / 2, 0, H - ch))
        crop = (x0, y0, x0 + cw, y0 + ch)
        gx2 = (x0 + (np.arange(16) + 0.5) / 16.0 * cw) / W
        gy2 = (y0 + (np.arange(16) + 0.5) / 16.0 * ch) / H
        X2, Y2 = np.meshgrid(gx2, gy2)
        p2 = np.exp(-0.5 * ((X2 - tx) ** 2 + (Y2 - ty) ** 2) / sigma ** 2)
        p2 /= p2.sum()

        best_xy, _, delta = fuse_stage1_stage2_log_density(p1, p2, crop, (W, H))
        assert abs(delta) < 0.20, f"Jacobian fusion drift at {W}x{H}: {delta}"
        assert abs(best_xy[0] - tx) < 0.04 and abs(best_xy[1] - ty) < 0.04


def test_patch_stride_retry_mask_scale_invariant():
    p = np.ones((16, 16), dtype=np.float64) / 256.0
    m = patch_stride_retry_mask(p, (0.5, 0.5), sigma_strides=0.75, strength=0.99)
    assert m.shape == p.shape
    assert abs(m.sum() - 1.0) < 1e-6
    assert m[8, 8] < m[0, 0]


def test_destructive_label_safety_gate():
    assert is_destructive_label("Delete Account")
    assert is_destructive_label("Send Email")
    assert is_destructive_label("Confirm Purchase")
    assert not is_destructive_label("Open Settings")
    assert not is_destructive_label("Save Draft")


def test_looped_pointer_head_v2_params_and_latency():
    head = LoopedPointerHeadV2(d_model=2560, d_h=256, k_loops=4, top_m=32, seed=42)
    pc = head.param_count()
    assert 1_550_000 <= pc <= 1_650_000, f"Unexpected param count: {pc}"

    rng = np.random.default_rng(7)
    actor = rng.standard_normal(2560).astype(np.float32)
    vis = rng.standard_normal((480, 2560)).astype(np.float32)

    out = head(actor, vis, grid_hw=(16, 30))
    assert out.logits.shape == (480,)
    assert np.isfinite(out.logits).all()
    assert 0.0 <= out.best_xy_norm01[0] <= 1.0
    assert 0.0 <= out.best_xy_norm01[1] <= 1.0
    assert abs(out.offset_dxdy[0]) <= 0.55 + 1e-6
    assert abs(out.offset_dxdy[1]) <= 0.55 + 1e-6

    t0 = time.perf_counter()
    for _ in range(5):
        head(actor, vis, grid_hw=(16, 30))
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    assert avg_ms < 50.0, f"Unexpectedly slow CPU inference: {avg_ms:.2f} ms"

    # Procrustes warm-start preserves shape & returns finite scale
    h_q = rng.standard_normal((16, 2560)).astype(np.float32)
    h_fp16 = (h_q * 1.15).astype(np.float32)
    s = head.absorb_procrustes_warm_start(h_q, h_fp16)
    assert np.isfinite(s) and s > 0.0


def test_engine_phase0_skip_zoom_skips_stage2():
    head = NumpyBilinearPointerHead(d_model=16, rank=8, seed=1)
    head.q_proj_weight = np.eye(8, 16, dtype=np.float32)
    head.k_proj_weight = np.eye(8, 16, dtype=np.float32)
    head.log_scale = np.array(3.0, dtype=np.float32)
    calls = []

    def peaked_hidden(_img, _prompt, grid):
        calls.append(grid)
        n = grid[0] * grid[1]
        a = np.zeros(16, dtype=np.float32)
        a[0] = 1.0
        v = np.zeros((n, 16), dtype=np.float32)
        v[:, 1] = 1.0
        v[0, 0] = 1.0
        v[0, 1] = 0.0
        return a, v

    engine = GuiOwlEngine(
        "test-phase0",
        head,
        peaked_hidden,
        skip_zoom_entropy_threshold=0.5,
        use_jacobian_fusion=True,
    )
    res = engine.localize(Image.new("RGB", (1920, 1080)), "click button")
    assert res.stage == 1
    assert len(calls) == 1
