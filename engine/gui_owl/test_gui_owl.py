"""Comprehensive unit & integration tests for engine/gui_owl."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from engine.gui_owl.living_manifest import (
    CommitState,
    LivingManifestStore,
    ManifestIntegrityError,
    SafeGroundThresholds,
    SmokeGateError,
    compute_file_sha256,
)
from engine.gui_owl.pointer_head import (
    HAS_TORCH,
    BilinearPointerHead,
    EngineMode,
    ModeController,
    NumpyBilinearPointerHead,
    normalized_axial_entropy,
    prepare_zoomclick_stage,
    project_crop_point,
    stage2_crop_box,
)
from engine.gui_owl.server import GuiOwlEngine


def test_numpy_bilinear_pointer_head_exact_param_count():
    head = NumpyBilinearPointerHead(d_model=2560, rank=128)
    assert head.param_count() == 660_481
    rng = np.random.default_rng(42)
    actor = rng.standard_normal((2, 2560)).astype(np.float32)
    vis = rng.standard_normal((2, 480, 2560)).astype(np.float32)
    logits = head(actor, vis)
    assert logits.shape == (2, 480)
    assert np.isfinite(logits).all()


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch runtime not installed")
def test_torch_and_numpy_pointer_head_exact_parity():
    import torch

    th = BilinearPointerHead(d_model=2560, rank=128)
    assert th.param_count() == 660_481
    nh = th.to_numpy_head()
    assert nh.param_count() == 660_481

    torch.manual_seed(11)
    actor = torch.randn(2, 2560)
    vis = torch.randn(2, 480, 2560)
    t_logits = th(actor, vis).detach().numpy()
    n_logits = nh(actor.numpy(), vis.numpy())
    assert np.max(np.abs(t_logits - n_logits)) < 1e-4


def test_normalized_axial_entropy_bounds():
    uniform_s1 = np.ones((16, 30), dtype=np.float64) / 480.0
    _, _, h_unif = normalized_axial_entropy(uniform_s1)
    assert abs(h_unif - 2.0) < 1e-6

    sharp = np.zeros((16, 30), dtype=np.float64)
    sharp[8, 15] = 1.0
    _, _, h_sharp = normalized_axial_entropy(sharp)
    assert h_sharp < 1e-6


def test_zoomclick_two_stage_and_mode_controller():
    img = Image.new("RGB", (1920, 1080), color=(30, 30, 30))
    s1_img, s1_grid = prepare_zoomclick_stage(img, stage=1)
    assert s1_img.size == (960, 512)
    assert s1_grid == (30, 16)

    crop = stage2_crop_box(img.size, (0.5, 0.5))
    s2_img, s2_grid = prepare_zoomclick_stage(img, stage=2, crop_box=crop)
    assert s2_img.size == (512, 512)
    assert s2_grid == (16, 16)

    nx, ny = project_crop_point((0.5, 0.5), crop, img.size)
    assert 490.0 <= nx <= 510.0 and 490.0 <= ny <= 510.0

    sharp = np.zeros((16, 16), dtype=np.float64)
    sharp[8, 8] = 1.0
    mode, h_ax, _, _, _, _, abstain = ModeController().decide(sharp)
    assert mode == EngineMode.FAST_POINTER and not abstain and h_ax < 1e-6

    uniform = np.ones((16, 16), dtype=np.float64) / 256.0
    mode_u, _, _, _, _, _, abstain_u = ModeController().decide(uniform)
    assert mode_u == EngineMode.REFLECT_COT and abstain_u


def test_gui_owl_engine_localize_end_to_end():
    head = NumpyBilinearPointerHead(d_model=64, rank=16)

    def dummy_hidden(_img, _prompt, grid):
        n_vis = grid[0] * grid[1]
        rng = np.random.default_rng(7)
        return (
            rng.standard_normal(64).astype(np.float32),
            rng.standard_normal((n_vis, 64)).astype(np.float32),
        )

    engine = GuiOwlEngine("gui-owl-1.5-4b-pointer", head, dummy_hidden)
    res = engine.localize(Image.new("RGB", (1920, 1080)), "Click Settings")
    assert res.stage == 2
    assert 0.0 <= res.x_norm1000 <= 1000.0
    assert 0.0 <= res.y_norm1000 <= 1000.0


def test_living_manifest_lifecycle_tamper_and_rollback(tmp_path: Path):
    gguf = tmp_path / "gui-owl-1.5-4b-mixed.gguf"
    gguf.write_bytes(b"GGUF_V3_BASE_MODEL")
    base_hash = compute_file_sha256(gguf)

    store = LivingManifestStore(tmp_path / "store", gguf_path=gguf)
    w_t1 = np.ones((8, 16), dtype=np.float32) * 0.25
    w_v1 = np.ones((8, 16), dtype=np.float32) * 0.50

    c1 = store.quarantine_update(pointer_W_T=w_t1, pointer_W_V=w_v1, tau=1.0, base_gguf_sha256=base_hash)
    assert c1.state == CommitState.QUARANTINED

    with pytest.raises(SmokeGateError):
        store.living_compact(c1.commit_id)

    ok, _ = store.run_smoke_gate(c1.commit_id, lambda m: float(m.tau) == 1.0)
    assert ok
    store.living_compact(c1.commit_id)
    active1 = store.load_active()
    assert active1.commit_id == 1
    assert np.allclose(active1.pointer_W_T, w_t1)

    w_t2 = w_t1 * 2.0
    c2 = store.quarantine_update(
        pointer_W_T=w_t2,
        pointer_W_V=w_v1,
        tau=1.5,
        base_gguf_sha256=base_hash,
        thresholds=SafeGroundThresholds(sigma_factor=3.5),
    )
    ok2, _ = store.run_smoke_gate(c2.commit_id, lambda m: True)
    assert ok2
    store.living_compact(c2.commit_id)
    assert store.load_active().commit_id == 2

    restored = store.checkout(1)
    assert restored.commit_id == 1
    assert restored.thresholds.sigma_factor == 4.0
    assert np.allclose(store.load_active().pointer_W_T, w_t1)

    c1_file = tmp_path / "store" / "commits" / "00000001.lpmanifest"
    raw = bytearray(c1_file.read_bytes())
    raw[-1] ^= 0xFF
    c1_file.write_bytes(bytes(raw))
    with pytest.raises(ManifestIntegrityError):
        store.load_active()


def test_numpy_pointer_head_from_npz_roundtrip(tmp_path: Path):
    src = NumpyBilinearPointerHead(d_model=2560, rank=128, seed=7)
    ckpt = tmp_path / "head.npz"
    np.savez(
        ckpt,
        q_norm_weight=src.q_norm_weight,
        k_norm_weight=src.k_norm_weight,
        q_proj_weight=src.q_proj_weight,
        k_proj_weight=src.k_proj_weight,
        log_scale=src.log_scale.reshape(1),
    )
    loaded = NumpyBilinearPointerHead.from_npz(ckpt)
    assert loaded.param_count() == 660_481
    rng = np.random.default_rng(9)
    a = rng.standard_normal((2, 2560)).astype(np.float32)
    v = rng.standard_normal((2, 480, 2560)).astype(np.float32)
    out = loaded(a, v)
    assert out.shape == (2, 480) and np.isfinite(out).all()
    assert np.allclose(out, src(a, v), atol=1e-6)


def test_repo_trained_pointer_head_npz():
    repo_npz = Path(__file__).resolve().parents[2] / "weights" / "best_pointer_head.npz"
    assert repo_npz.exists(), f"Missing trained weights at {repo_npz}"
    loaded = NumpyBilinearPointerHead.from_npz(repo_npz)
    assert loaded.param_count() == 660_481
    rng = np.random.default_rng(11)
    a = rng.standard_normal((1, 2560)).astype(np.float32)
    v = rng.standard_normal((1, 480, 2560)).astype(np.float32)
    out = loaded(a, v)
    assert out.shape == (1, 480) and np.isfinite(out).all()


def test_pointer_head_from_npz_rejects_bad_norms(tmp_path: Path):
    src = NumpyBilinearPointerHead(d_model=64, rank=8, seed=1)
    bad_partial = tmp_path / "partial.npz"
    np.savez(bad_partial, q_proj_weight=src.q_proj_weight, k_proj_weight=src.k_proj_weight, q_norm_weight=src.q_norm_weight, log_scale=src.log_scale)
    with pytest.raises(ValueError, match="Both q_norm.weight and k_norm.weight"):
        NumpyBilinearPointerHead.from_npz(bad_partial)

    bad_shape = tmp_path / "bad_shape.npz"
    np.savez(bad_shape, q_proj_weight=src.q_proj_weight, k_proj_weight=src.k_proj_weight, q_norm_weight=np.ones((32,), dtype=np.float32), k_norm_weight=np.ones((64,), dtype=np.float32), log_scale=src.log_scale)
    with pytest.raises(ValueError, match="q_norm.weight shape"):
        NumpyBilinearPointerHead.from_npz(bad_shape)


def test_frame_delta_gate_full_skip_roi_prompt_change():
    from engine.gui_owl.frame_delta import FrameDeltaConfig, FrameDeltaGate
    from engine.gui_owl.pointer_head import PointerResult

    gate = FrameDeltaGate(FrameDeltaConfig(tile_sad_threshold=3.0))
    base = Image.fromarray(np.full((720, 1280, 3), 120, dtype=np.uint8))
    d1 = gate.evaluate(base, "click save")
    assert d1.action == "full" and d1.changed_ratio == 1.0
    dummy = PointerResult(
        x_norm1000=500.0, y_norm1000=500.0, stage=2, mode=EngineMode.FAST_POINTER,
        axial_entropy=0.1, u_ta=0.1, u_ie=0.1, u_cd=0.0, u_total=0.1, abstain=False, crop_box=(0, 0, 1280, 720)
    )
    gate.commit(base, "click save", dummy)
    d_skip = gate.evaluate(base.copy(), "click save")
    assert d_skip.action == "skip" and d_skip.cached_result is dummy
    assert gate.evaluate(base.copy(), "click cancel").action == "full"
    arr_roi = np.full((720, 1280, 3), 120, dtype=np.uint8)
    arr_roi[80:160, 80:160] = 240
    d_roi = gate.evaluate(Image.fromarray(arr_roi), "click save")
    assert d_roi.action == "roi" and d_roi.roi_box is not None
    arr_full = np.full((720, 1280, 3), 240, dtype=np.uint8)
    assert gate.evaluate(Image.fromarray(arr_full), "click save").action == "full"
    st = gate.stats()
    assert st["enabled"] is True and st["skip_hits"] == 1 and st["roi_hits"] == 1


def test_engine_localize_delta_gate_backend_call_counts():
    from engine.gui_owl.frame_delta import FrameDeltaConfig, FrameDeltaGate

    head = NumpyBilinearPointerHead(d_model=32, rank=8, seed=3)
    calls = []

    def fake_hidden(img, prompt, grid):
        calls.append((prompt, grid))
        rng = np.random.default_rng(1)
        return rng.standard_normal(32).astype(np.float32), rng.standard_normal((grid[0] * grid[1], 32)).astype(np.float32)

    engine = GuiOwlEngine(
        model_id="test", pointer_head=head, hidden_fn=fake_hidden,
        delta_gate=FrameDeltaGate(FrameDeltaConfig(tile_sad_threshold=3.0)),
    )
    base = Image.fromarray(np.full((720, 1280, 3), 100, dtype=np.uint8))
    r1 = engine.localize(base, "click ok")
    assert len(calls) == 2
    r2 = engine.localize(base.copy(), "click ok")
    assert len(calls) == 2 and r2 is r1


def test_launcher_helpers_and_dry_run():
    from engine.gui_owl import launcher
    assert launcher.main(["--dry-run", "--delta-gate", "3.0"]) == 0
