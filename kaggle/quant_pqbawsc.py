#!/usr/bin/env python3
"""Kaggle PQ-BA-WSC Quantization + Post-Quant BilinearPointerHead Calibration + libliving v1.1.1 Packager."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.gui_owl.living_manifest import (
    LivingManifestStore,
    SafeGroundThresholds,
    compute_file_sha256,
)
from engine.gui_owl.pointer_head import BilinearPointerHead

LOG = logging.getLogger("quant_pqbawsc")

DEFAULT_HF_MERGED_DIR = "/tmp/gui-owl-1.5-4b-merged-f16"
DEFAULT_IN_F16_GGUF = "/tmp/in-f16.gguf"
DEFAULT_OUT_MODEL_GGUF = "/kaggle/working/gui-owl-1.5-4b-mixed.gguf"
DEFAULT_OUT_MMPROJ_GGUF = "/kaggle/working/mmproj-Q8_0.gguf"

SUPER_BLOCK_SIZE = 256
EXPECTED_D_FF = 9728  # 38 * 256
CALIBRATION_MAX_SECONDS = 600.0


def run_cmd(cmd: Sequence[str], dry_run: bool = False) -> None:
    rendered = " ".join(shlex.quote(c) for c in cmd)
    LOG.info("EXEC: %s", rendered)
    if dry_run:
        return
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {rendered}")


def assert_not_quantized_config(config_path: Path, label: str = "checkpoint") -> None:
    """Enforce [G27]: never merge or convert from an NF4 / quantized checkpoint."""
    if not config_path.is_file():
        return
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if raw.get("quantization_config") is not None:
        raise ValueError(f"[G27] Refusing quantized checkpoint for {label}: found quantization_config in {config_path}")


def compute_pqbawsc_permutation(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    act_rms: Optional[torch.Tensor] = None,
    block_size: int = SUPER_BLOCK_SIZE,
) -> torch.Tensor:
    d_ff = w_gate.shape[0]
    if w_up.shape[0] != d_ff or w_down.shape[1] != d_ff or d_ff % block_size != 0:
        raise ValueError(f"Invalid SwiGLU dims: d_ff={d_ff}, block_size={block_size}")
    with torch.no_grad():
        g_norm = w_gate.detach().to(torch.float32).norm(dim=1)
        u_norm = w_up.detach().to(torch.float32).norm(dim=1)
        d_norm = w_down.detach().to(torch.float32).norm(dim=0)
        salience = d_norm * torch.sqrt(g_norm.pow(2) + u_norm.pow(2))
        if act_rms is not None:
            salience = salience * act_rms.detach().to(device=salience.device, dtype=torch.float32).clamp_min(1e-12)
        return torch.argsort(salience, descending=True, stable=True)


def apply_swiglu_permutation_inplace(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    perm: torch.Tensor,
) -> None:
    idx = perm.to(device=w_gate.device, dtype=torch.long)
    with torch.no_grad():
        w_gate.copy_(w_gate.index_select(0, idx))
        w_up.copy_(w_up.index_select(0, idx))
        w_down.copy_(w_down.index_select(1, idx))


def estimate_q4_superblock_mse(w_down: torch.Tensor, block_size: int = SUPER_BLOCK_SIZE, qmax: int = 7) -> float:
    with torch.no_grad():
        w = w_down.detach().to(torch.float32)
        d_model, d_ff = w.shape
        blocks = w.view(d_model, d_ff // block_size, block_size)
        scale = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / float(qmax)
        deq = torch.clamp(torch.round(blocks / scale), -qmax, qmax) * scale
        return float((blocks - deq).pow(2).mean().item())


def build_llamacpp_commands(
    hf_dir: Path,
    in_f16_gguf: Path,
    out_model_gguf: Path,
    out_mmproj_gguf: Path,
    convert_script: str = "convert_hf_to_gguf.py",
    quantize_bin: str = "llama-quantize",
) -> List[List[str]]:
    return [
        [sys.executable, convert_script, "--outtype", "f16", "--outfile", str(in_f16_gguf), str(hf_dir)],
        [
            quantize_bin,
            "--tensor-type",
            "attn_q=q8_0",
            "--tensor-type",
            "attn_k=q8_0",
            str(in_f16_gguf),
            str(out_model_gguf),
            "Q4_K_M",
        ],
        [sys.executable, convert_script, "--mmproj", "--outtype", "q8_0", "--outfile", str(out_mmproj_gguf), str(hf_dir)],
    ]


def calibrate_bilinear_pointer_head(
    head: BilinearPointerHead,
    actor_feats: torch.Tensor,
    vis_feats: torch.Tensor,
    target_indices: torch.Tensor,
    batch_size: int = 32,
    max_epochs: int = 20,
    lr: float = 3e-4,
    max_seconds: float = CALIBRATION_MAX_SECONDS,
) -> Dict[str, Any]:
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    t0 = time.monotonic()
    initial_loss, final_loss, steps = 0.0, 0.0, 0
    n = actor_feats.shape[0]
    head.train()
    for _ in range(max_epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            if (time.monotonic() - t0) >= max_seconds:
                break
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = head(actor_feats[idx], vis_feats[idx])
            loss = F.cross_entropy(logits, target_indices[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            lv = float(loss.item())
            if steps == 0:
                initial_loss = lv
            final_loss = lv
            steps += 1
    return {
        "samples_used": int(n),
        "steps": steps,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
    }


def package_living_manifest(
    head: BilinearPointerHead,
    gguf_path: Path,
    store_dir: Path,
    calibration_report: Dict[str, Any],
) -> Dict[str, Any]:
    base_hash = compute_file_sha256(gguf_path)
    store = LivingManifestStore(store_dir, gguf_path=gguf_path)
    w_t = head.q_proj.weight.detach().cpu().numpy().astype(np.float32)
    w_v = head.k_proj.weight.detach().cpu().numpy().astype(np.float32)
    q_norm_w = head.q_norm.weight.detach().cpu().numpy().astype(np.float32).tolist() if hasattr(head.q_norm, "weight") else None
    k_norm_w = head.k_norm.weight.detach().cpu().numpy().astype(np.float32).tolist() if hasattr(head.k_norm, "weight") else None
    clamped_log_scale = float(head.log_scale.detach().clamp(min=-4.0, max=4.0).item())
    tau = float(math.exp(clamped_log_scale))

    cand = store.quarantine_update(
        pointer_W_T=w_t,
        pointer_W_V=w_v,
        tau=tau,
        base_gguf_sha256=base_hash,
        thresholds=SafeGroundThresholds(),
        delta_state={
            "calibration": calibration_report,
            "pointer_params": head.param_count(),
            "log_scale": clamped_log_scale,
            "q_norm_weight": q_norm_w,
            "k_norm_weight": k_norm_w,
        },
    )
    passed, report = store.run_smoke_gate(
        cand.commit_id,
        lambda m: np.all(np.isfinite(m.pointer_W_T)) and np.all(np.isfinite(m.pointer_W_V)) and m.tau > 0.0,
    )
    if not passed:
        raise RuntimeError(f"libliving smoke gate failed: {report}")
    return store.living_compact(cand.commit_id)


def run_self_test() -> None:
    torch.manual_seed(0)
    d_model, d_ff = 128, EXPECTED_D_FF
    x = torch.randn(4, d_model, dtype=torch.float64)
    w_gate = torch.randn(d_ff, d_model, dtype=torch.float64) * 0.05
    w_up = torch.randn(d_ff, d_model, dtype=torch.float64) * 0.05
    w_down = torch.randn(d_model, d_ff, dtype=torch.float64) * 0.05
    w_down[:, torch.tensor([7, 300, 1025, 4099, 8191, 9500])] *= 25.0

    y_before = (F.silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T
    mse_before = estimate_q4_superblock_mse(w_down)
    perm = compute_pqbawsc_permutation(w_gate, w_up, w_down, block_size=SUPER_BLOCK_SIZE)
    apply_swiglu_permutation_inplace(w_gate, w_up, w_down, perm)
    y_after = (F.silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T
    max_err = float((y_before - y_after).abs().max().item())
    mse_after = estimate_q4_superblock_mse(w_down)
    assert max_err < 1e-6 and mse_after < mse_before

    cmds = build_llamacpp_commands(
        Path(DEFAULT_HF_MERGED_DIR), Path(DEFAULT_IN_F16_GGUF), Path(DEFAULT_OUT_MODEL_GGUF), Path(DEFAULT_OUT_MMPROJ_GGUF)
    )
    assert "attn_q=q8_0" in cmds[1] and "attn_k=q8_0" in cmds[1] and "Q4_K_M" in cmds[1]
    assert "--mmproj" in cmds[2] and "q8_0" in cmds[2]

    head = BilinearPointerHead(d_model=64, rank=16)
    actor_f = torch.randn(64, 64)
    vis_f = torch.randn(64, 16, 64)
    targets = torch.randint(0, 16, (64,))
    for i in range(64):
        vis_f[i, targets[i]] += actor_f[i] * 2.0
    rep = calibrate_bilinear_pointer_head(head, actor_f, vis_f, targets, max_epochs=8, max_seconds=30.0)
    assert rep["final_loss"] < rep["initial_loss"]

    with tempfile.TemporaryDirectory() as tmp:
        fake_gguf = Path(tmp) / "gui-owl-1.5-4b-mixed.gguf"
        fake_gguf.write_bytes(b"GGUF_TEST_PAYLOAD_V3")
        info = package_living_manifest(head, fake_gguf, Path(tmp) / "store", rep)
        loaded = LivingManifestStore(Path(tmp) / "store", gguf_path=fake_gguf).load_active()
        assert loaded.commit_id == info["active_commit_id"]
        assert loaded.delta_state["q_norm_weight"] is not None
    LOG.info("SELF-TEST PASSED: max_err=%.3e | Q4 MSE %.4e -> %.4e | calib %.4f -> %.4f", max_err, mse_before, mse_after, rep["initial_loss"], rep["final_loss"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="GUI-Owl PQ-BA-WSC Quantization & Calibration")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dry-run-cmds", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.dry_run_cmds:
        cfg_path = Path(DEFAULT_HF_MERGED_DIR) / "config.json"
        if cfg_path.exists():
            assert_not_quantized_config(cfg_path, "merged_f16")
        for cmd in build_llamacpp_commands(
            Path(DEFAULT_HF_MERGED_DIR), Path(DEFAULT_IN_F16_GGUF), Path(DEFAULT_OUT_MODEL_GGUF), Path(DEFAULT_OUT_MMPROJ_GGUF)
        ):
            run_cmd(cmd, dry_run=True)
        return
    parser.print_help()


if __name__ == "__main__":
    main()
