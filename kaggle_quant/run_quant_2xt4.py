#!/usr/bin/env python3
"""Kaggle 2xT4 FP16 LoRA+ACTOR merge and PQ-BA-WSC llama.cpp GGUF quantization pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODEL_ID = "mPLUG/GUI-Owl-1.5-4B-Instruct"
ACTOR_ID = 151_669
LORA_SCALE = 2.0  # LORA_ALPHA / LORA_RANK = 16 / 8

TMP_HF = Path("/tmp/merged_fp16")
TMP_LLAMA = Path("/tmp/llama.cpp")
TMP_F16 = Path("/tmp/in-f16.gguf")
TMP_MMP = Path("/tmp/mmproj-f16.gguf")
OUT_DIR = Path("/kaggle/working/gguf_release")
MAX_BYTES = int(4.8 * 1024**3)


def run(cmd: list[str]) -> None:
    print("RUN:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")


def ensure_dependencies() -> None:
    run([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "-U",
        "transformers>=4.57.0",
        "accelerate>=1.2.0",
        "gguf",
        "sentencepiece",
        "protobuf",
    ])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_input_file(name: str, prefer: str = "ckpt_best") -> Path:
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        raise FileNotFoundError(f"Missing {name} under /kaggle/input")
    return next((h for h in hits if prefer in str(h)), hits[0])


def resolve_handles(model):
    cfg = model.config
    tc = getattr(cfg, "text_config", cfg)
    tie = bool(getattr(tc, "tie_word_embeddings", getattr(cfg, "tie_word_embeddings", False)))
    if hasattr(getattr(model, "model", None), "language_model"):
        lm = model.model.language_model
    elif hasattr(model, "language_model"):
        lm = model.language_model
    else:
        lm = model.model
    return lm.embed_tokens, lm.layers, getattr(model, "lm_head", None), tie


def main() -> None:
    os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
    ensure_dependencies()

    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    deltas_p = find_input_file("deltas.pt", "ckpt_best")
    ptr_p = (
        find_input_file("best_pointer_head.npz", "v2p_ckpts")
        if any(Path("/kaggle/input").rglob("best_pointer_head.npz"))
        else find_input_file("pointer_head.npz", "ckpt_best")
    )
    print(f"Found deltas={deltas_p} | pointer_head={ptr_p}", flush=True)

    cfg = AutoConfig.from_pretrained(MODEL_ID)
    if getattr(cfg, "quantization_config", None) is not None:
        raise ValueError("[G27] Refusing quantized base config for FP16 merge.")

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True
    )
    blob = torch.load(deltas_p, map_location="cpu", weights_only=True)
    embed, layers, lm_head, tie = resolve_handles(model)

    with torch.no_grad():
        for key, ab in blob["lora"].items():
            # key format: layers.{idx}.self_attn.{proj}
            _, idx, _, proj = key.split(".")
            w = getattr(layers[int(idx)].self_attn, proj).weight
            delta = (ab["B"].float() @ ab["A"].float()) * LORA_SCALE
            w.copy_((w.float() + delta).to(w.dtype))
        embed.weight[ACTOR_ID].copy_(blob["actor_embed"].reshape(-1).to(embed.weight.dtype))
        if not tie and lm_head is not None and blob.get("actor_lm_head") is not None:
            lm_head.weight[ACTOR_ID].copy_(blob["actor_lm_head"].reshape(-1).to(lm_head.weight.dtype))

    if TMP_HF.exists():
        shutil.rmtree(TMP_HF)
    TMP_HF.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(TMP_HF, safe_serialization=True)
    AutoProcessor.from_pretrained(MODEL_ID).save_pretrained(TMP_HF)
    del model, blob
    shutil.rmtree("/tmp/hf_cache", ignore_errors=True)

    if not TMP_LLAMA.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(TMP_LLAMA)])
    run([
        "cmake",
        "-S",
        str(TMP_LLAMA),
        "-B",
        str(TMP_LLAMA / "build"),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=OFF",
        "-DLLAMA_CURL=OFF",
    ])
    run(["cmake", "--build", str(TMP_LLAMA / "build"), "--target", "llama-quantize", "-j"])

    conv = str(TMP_LLAMA / "convert_hf_to_gguf.py")
    qbin = str(TMP_LLAMA / "build/bin/llama-quantize")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    out_model = OUT_DIR / "gui-owl-1.5-4b-pqbawsc-q4km.gguf"
    out_mmproj = OUT_DIR / "mmproj-q8_0.gguf"

    run([sys.executable, conv, "--outtype", "f16", "--outfile", str(TMP_F16), str(TMP_HF)])
    run([
        qbin,
        "--tensor-type",
        "attn_q=q8_0",
        "--tensor-type",
        "attn_k=q8_0",
        str(TMP_F16),
        str(out_model),
        "Q4_K_M",
    ])
    TMP_F16.unlink(missing_ok=True)

    help_txt = subprocess.run([sys.executable, conv, "--help"], capture_output=True, text=True).stdout
    if "--mmproj" in help_txt:
        run([sys.executable, conv, "--mmproj", "--outtype", "f16", "--outfile", str(TMP_MMP), str(TMP_HF)])
        run([qbin, str(TMP_MMP), str(out_mmproj), "Q8_0"])
        TMP_MMP.unlink(missing_ok=True)
    else:
        raise RuntimeError("convert_hf_to_gguf.py does not support --mmproj")

    shutil.rmtree(TMP_HF, ignore_errors=True)
    shutil.copy2(ptr_p, OUT_DIR / "best_pointer_head.npz")

    files = [p for p in sorted(OUT_DIR.iterdir()) if p.is_file() and p.name != "manifest.json"]
    total = sum(p.stat().st_size for p in files)
    if total >= MAX_BYTES:
        raise RuntimeError(f"Release size {total / 1e9:.3f} GB exceeds 4.8 GB Kaggle working budget.")

    manifest = {
        "base_model": MODEL_ID,
        "lora_scale": LORA_SCALE,
        "actor_token_id": ACTOR_ID,
        "quant_recipe": "Q4_K_M + attn_q=q8_0 + attn_k=q8_0 + mmproj=q8_0",
        "total_bytes": total,
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in files},
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE: {total / 1e9:.3f} GB packaged in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
