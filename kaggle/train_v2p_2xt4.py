#!/usr/bin/env python3
"""Kaggle 2xT4 FP16 V2P training + ScreenSpot-v2 evaluation pipeline for mPLUG/GUI-Owl-1.5-4B-Instruct."""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

MODEL_ID = "mPLUG/GUI-Owl-1.5-4B-Instruct"
ACTOR_TOKEN_ID = 151_669
DEFAULT_IMAGE_TOKEN_ID = 151_655
EXPECTED_HIDDEN_SIZE = 2560
EXPECTED_NUM_LAYERS = 36
FROZEN_LAYER_END = 32
LORA_LAYERS = (32, 33, 34, 35)
LORA_TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_RANK = 8
LORA_ALPHA = 16
POINTER_RANK = 128
EXPECTED_POINTER_PARAMS = 660_481
DEFAULT_GRAD_ACCUM = 16

STAGE1_MAX_PIXELS = 960 * 512  # ~480 visual tokens
STAGE2_SIZE = 512              # 16x16 = 256 visual tokens
STAGE2_CROP_PROB = 0.40

ALLOWED_DATASETS: Dict[str, str] = {
    "showlab/ShowUI-desktop": "Apache-2.0",
    "agentsea/wave-ui-25k": "Apache-2.0",
    "ServiceNow/GroundCUA": "MIT",
}

EVAL_BENCHMARK_DATASET = "lmms-lab/ScreenSpot-v2"

FORBIDDEN_DATASET_SUBSTRINGS: Tuple[str, ...] = (
    "screenspot-pro",
    "screenspot_pro",
    "screenspotpro",
    "screenspot-v2",
    "screenspot_v2",
    "uground-v1-data",
    "uground_v1_data",
    "uground-v1",
    "uground",
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
LOGGER = logging.getLogger("v2p_2xt4")


def _ensure_qwen3vl_dependencies() -> None:
    """Install/upgrade transformers if the runtime image lacks qwen3_vl support."""
    try:
        import transformers
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        if "qwen3_vl" in CONFIG_MAPPING:
            LOGGER.info("transformers %s already supports qwen3_vl.", transformers.__version__)
            return
    except Exception:
        pass
    LOGGER.info("Upgrading transformers/accelerate/datasets for Qwen3-VL support...")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            "transformers>=4.57.0",
            "accelerate>=1.2.0",
            "datasets>=3.0.0",
            "qwen-vl-utils",
        ]
    )


def assert_no_ddp() -> None:
    import torch

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 or os.environ.get("LOCAL_RANK") is not None or os.environ.get("RANK") is not None:
        raise RuntimeError("[G09] DDP/torchrun forbidden. Launch with plain python.")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise RuntimeError("[G09] torch.distributed process group is initialized.")


def assert_datasets_permissive(dataset_names: Sequence[str]) -> None:
    if not dataset_names:
        raise ValueError("[G24] Dataset list cannot be empty.")
    for name in dataset_names:
        lower = name.lower()
        for banned in FORBIDDEN_DATASET_SUBSTRINGS:
            if banned in lower:
                raise RuntimeError(f"[G24] Forbidden dataset '{name}' matched '{banned}'.")
        if name not in ALLOWED_DATASETS:
            raise RuntimeError(f"[G24] Dataset '{name}' not in allowlist {sorted(ALLOWED_DATASETS.keys())}.")


def set_zero_disk_cache_env() -> None:
    os.environ["HF_DATASETS_OFFLINE"] = "0"
    os.environ["HF_DATASETS_IN_MEMORY_MAX_SIZE"] = "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resize_to_max_pixels(img: Image.Image, max_pixels: int = STAGE1_MAX_PIXELS, align: int = 32) -> Image.Image:
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image size: {img.size}")
    scale = min(1.0, math.sqrt(float(max_pixels) / float(w * h)))
    new_w = max(align, int(round((w * scale) / align)) * align)
    new_h = max(align, int(round((h * scale) / align)) * align)
    while new_w * new_h > max_pixels and (new_w > align or new_h > align):
        if new_w >= new_h and new_w > align:
            new_w -= align
        elif new_h > align:
            new_h -= align
        else:
            break
    if (new_w, new_h) == (w, h):
        return img.convert("RGB")
    return img.convert("RGB").resize((new_w, new_h), Image.Resampling.BICUBIC)


def _zoomclick_crop_augment(
    img: Image.Image,
    bbox_norm: List[float],
    rng: random.Random,
    out_size: int = STAGE2_SIZE,
) -> Tuple[Image.Image, List[float]]:
    """Create a jittered Stage-2 ZoomClick crop around the target bbox."""
    w, h = img.size
    x1, y1, x2, y2 = bbox_norm
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = max(0.01, x2 - x1), max(0.01, y2 - y1)

    crop_frac = rng.uniform(0.32, 0.58)
    crop_w = max(bw * 1.8, crop_frac)
    crop_h = max(bh * 1.8, crop_frac)
    crop_w = min(0.95, crop_w)
    crop_h = min(0.95, crop_h)

    jx = rng.uniform(-0.28, 0.28) * crop_w
    jy = rng.uniform(-0.28, 0.28) * crop_h
    left = max(0.0, min(1.0 - crop_w, cx + jx - 0.5 * crop_w))
    top = max(0.0, min(1.0 - crop_h, cy + jy - 0.5 * crop_h))
    right = min(1.0, left + crop_w)
    bottom = min(1.0, top + crop_h)

    # Ensure target center remains comfortably inside the crop
    if not (left + 0.02 <= cx <= right - 0.02 and top + 0.02 <= cy <= bottom - 0.02):
        left = max(0.0, min(1.0 - crop_w, cx - 0.5 * crop_w))
        top = max(0.0, min(1.0 - crop_h, cy - 0.5 * crop_h))
        right = min(1.0, left + crop_w)
        bottom = min(1.0, top + crop_h)

    px1, py1 = int(round(left * w)), int(round(top * h))
    px2, py2 = max(px1 + 16, int(round(right * w))), max(py1 + 16, int(round(bottom * h)))
    crop = img.convert("RGB").crop((px1, py1, px2, py2)).resize((out_size, out_size), Image.Resampling.BICUBIC)

    cw_norm = max(1e-6, (px2 - px1) / float(w))
    ch_norm = max(1e-6, (py2 - py1) / float(h))
    nx1 = max(0.0, min(1.0, (x1 - px1 / float(w)) / cw_norm))
    ny1 = max(0.0, min(1.0, (y1 - py1 / float(h)) / ch_norm))
    nx2 = max(nx1 + 1e-3, min(1.0, (x2 - px1 / float(w)) / cw_norm))
    ny2 = max(ny1 + 1e-3, min(1.0, (y2 - py1 / float(h)) / ch_norm))
    return crop, [nx1, ny1, nx2, ny2]


def _normalize_bbox_xyxy(bbox: Sequence[Any], width: int, height: int) -> Optional[List[float]]:
    if bbox is None or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
        if width <= 0 or height <= 0:
            return None
        x1, x2 = x1 / float(width), x2 / float(width)
        y1, y2 = y1 / float(height), y2 / float(height)
    x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
    y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
    if (x2 - x1) < 1e-4 or (y2 - y1) < 1e-4:
        return None
    return [x1, y1, x2, y2]


def _fetch_groundcua_image(image_path: str, timeout: float = 12.0) -> Optional[Image.Image]:
    encoded = urllib.parse.quote(image_path.lstrip("/"))
    url = f"https://huggingface.co/datasets/ServiceNow/GroundCUA/resolve/main/images/{encoded}"
    req = urllib.request.Request(url, headers={"User-Agent": "gui-owl-local-trainer/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return None


def _parse_dataset_row(ds_name: str, row: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    if ds_name == "showlab/ShowUI-desktop":
        img = row.get("image")
        instr = row.get("instruction")
        bbox = row.get("bbox")
        if not isinstance(img, Image.Image) or not instr or bbox is None:
            return None
        norm = _normalize_bbox_xyxy(bbox, img.width, img.height)
        if norm is None:
            return None
        return {"image": img.convert("RGB"), "instruction": str(instr).strip(), "bbox_norm": norm, "source": ds_name}

    if ds_name == "agentsea/wave-ui-25k":
        img = row.get("image")
        bbox = row.get("bbox")
        if not isinstance(img, Image.Image) or bbox is None:
            return None
        candidates = [
            str(row.get("name") or "").strip(),
            str(row.get("description") or "").strip(),
            str(row.get("purpose") or "").strip(),
        ]
        candidates = [c for c in candidates if len(c) >= 3]
        if not candidates:
            ocr = str(row.get("OCR") or "").strip()
            if len(ocr) >= 2:
                candidates = [f"Click '{ocr}'"]
        if not candidates:
            return None
        instr = rng.choice(candidates)
        norm = _normalize_bbox_xyxy(bbox, img.width, img.height)
        if norm is None:
            return None
        return {"image": img.convert("RGB"), "instruction": instr, "bbox_norm": norm, "source": ds_name}

    if ds_name == "ServiceNow/GroundCUA":
        image_path = row.get("image_path")
        text = str(row.get("text") or "").strip()
        bbox = row.get("bbox")
        if not image_path or len(text) < 2 or bbox is None:
            return None
        img = _fetch_groundcua_image(str(image_path))
        if img is None:
            return None
        norm = _normalize_bbox_xyxy(bbox, img.width, img.height)
        if norm is None:
            return None
        return {"image": img, "instruction": text, "bbox_norm": norm, "source": ds_name}

    return None


def stream_permissive_examples(
    dataset_names: Sequence[str],
    max_examples: int,
    seed: int = 42,
) -> Iterator[Dict[str, Any]]:
    """Balanced round-robin zero-disk streaming across verified permissive GUI datasets."""
    from datasets import load_dataset

    assert_datasets_permissive(dataset_names)
    rng = random.Random(seed)
    iters: List[Tuple[str, Iterator[Dict[str, Any]]]] = []
    for ds_name in dataset_names:
        try:
            ds = load_dataset(ds_name, split="train", streaming=True)
            ds = ds.shuffle(seed=seed, buffer_size=256)
            iters.append((ds_name, iter(ds)))
            LOGGER.info("Connected streaming dataset: %s (%s)", ds_name, ALLOWED_DATASETS[ds_name])
        except Exception as exc:
            LOGGER.warning("Skipping unstreamable dataset %s: %s", ds_name, exc)

    if not iters:
        raise RuntimeError("No streaming datasets could be opened.")

    yielded = 0
    idx = 0
    consecutive_misses = 0
    while yielded < max_examples and iters:
        ds_name, it = iters[idx % len(iters)]
        idx += 1
        try:
            row = next(it)
        except StopIteration:
            # Restart stream for multi-epoch coverage on long runs
            try:
                ds = load_dataset(ds_name, split="train", streaming=True).shuffle(
                    seed=seed + yielded + 1, buffer_size=256
                )
                iters[(idx - 1) % len(iters)] = (ds_name, iter(ds))
                continue
            except Exception:
                iters.pop((idx - 1) % len(iters))
                continue
        except Exception as exc:
            LOGGER.warning("Transient stream error on %s: %s", ds_name, exc)
            consecutive_misses += 1
            if consecutive_misses > 200:
                raise RuntimeError("Too many consecutive streaming errors.")
            continue

        parsed = _parse_dataset_row(ds_name, row, rng)
        if parsed is None:
            consecutive_misses += 1
            if consecutive_misses > 500:
                raise RuntimeError("Too many unparseable rows across datasets.")
            continue
        consecutive_misses = 0
        yield parsed
        yielded += 1


def _assert_working_disk_budget(root: Path, max_bytes: int = 4_800_000_000) -> None:
    total = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    if total > max_bytes:
        raise RuntimeError(f"/kaggle/working budget exceeded: {total / 1e9:.2f} GB > {max_bytes / 1e9:.2f} GB")


# --- PyTorch modules (imported lazily when training or running dry-run) ---
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms) * self.weight


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = LORA_RANK, alpha: int = LORA_ALPHA) -> None:
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.alpha = alpha
        self.scaling = float(alpha) / float(r)
        dev = base_layer.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base_layer.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((base_layer.out_features, r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_f32 = x.to(device=self.lora_A.device, dtype=torch.float32)
        delta = F.linear(F.linear(x_f32, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(device=base_out.device, dtype=base_out.dtype)


class ActorBilinearPointerHead(nn.Module):
    def __init__(self, hidden_size: int = EXPECTED_HIDDEN_SIZE, rank: int = POINTER_RANK) -> None:
        super().__init__()
        self.q_norm = RMSNorm(hidden_size)
        self.k_norm = RMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, rank, bias=False, dtype=torch.float32)
        self.k_proj = nn.Linear(hidden_size, rank, bias=False, dtype=torch.float32)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(float(rank))), dtype=torch.float32))
        self.float()

    def forward(
        self,
        actor_hidden: torch.Tensor,
        visual_hidden: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dev = self.q_proj.weight.device
        q = self.q_proj(self.q_norm(actor_hidden.to(device=dev, dtype=torch.float32)))
        k = self.k_proj(self.k_norm(visual_hidden.to(device=dev, dtype=torch.float32)))
        scale = self.log_scale.clamp(min=-4.0, max=4.0).exp()
        logits = torch.einsum("br,bnr->bn", q, k) * scale
        if visual_mask is not None:
            logits = logits.masked_fill(~visual_mask.to(device=dev, dtype=torch.bool), -1e4)
        return logits

    def export_numpy_npz(self, path: Path) -> None:
        np.savez(
            path,
            q_norm_weight=self.q_norm.weight.detach().cpu().numpy().astype(np.float32),
            k_norm_weight=self.k_norm.weight.detach().cpu().numpy().astype(np.float32),
            q_proj_weight=self.q_proj.weight.detach().cpu().numpy().astype(np.float32),
            k_proj_weight=self.k_proj.weight.detach().cpu().numpy().astype(np.float32),
            log_scale=np.array([float(self.log_scale.detach().cpu().clamp(-4.0, 4.0).item())], dtype=np.float32),
        )


class SpareActorTokenAdapter(nn.Module):
    def __init__(
        self,
        embed_tokens: nn.Embedding,
        lm_head: Optional[nn.Linear],
        tie_word_embeddings: bool,
        token_id: int = ACTOR_TOKEN_ID,
    ) -> None:
        super().__init__()
        vocab_size, hidden_size = embed_tokens.weight.shape
        if token_id >= vocab_size:
            raise ValueError(f"[G28] Spare token_id={token_id} out of bounds for vocab_size={vocab_size}.")
        self.token_id = token_id
        self.tie_word_embeddings = bool(tie_word_embeddings)
        with torch.no_grad():
            init_e = embed_tokens.weight[token_id].detach().clone().float()
            if float(init_e.abs().sum()) == 0.0:
                init_e = embed_tokens.weight[: min(1024, vocab_size)].detach().float().mean(dim=0)
        self.actor_embed = nn.Parameter(init_e.reshape(1, hidden_size).to(embed_tokens.weight.device))
        self.actor_lm_head: Optional[nn.Parameter] = None
        if not self.tie_word_embeddings:
            if lm_head is None or lm_head.weight.shape[0] <= token_id:
                raise ValueError("[G28] Untied model requires valid lm_head with token_id in bounds.")
            with torch.no_grad():
                init_l = lm_head.weight[token_id].detach().clone().float()
                if float(init_l.abs().sum()) == 0.0:
                    init_l = lm_head.weight[: min(1024, lm_head.weight.shape[0])].detach().float().mean(dim=0)
            self.actor_lm_head = nn.Parameter(init_l.reshape(1, hidden_size).to(lm_head.weight.device))

    def inject_inputs_embeds(self, input_ids: torch.Tensor, base_embeds: torch.Tensor) -> torch.Tensor:
        mask = (input_ids == self.token_id).unsqueeze(-1).to(base_embeds.device)
        row = self.actor_embed.to(device=base_embeds.device, dtype=base_embeds.dtype).view(1, 1, -1)
        return torch.where(mask, row, base_embeds)


def v2p_fitts_gaussian_loss(
    logits: torch.Tensor,
    patch_xy: torch.Tensor,
    target_bbox: torch.Tensor,
    visual_mask: Optional[torch.Tensor] = None,
    fitts_coeff: float = 0.5,
    min_sigma: float = 0.03,
    lambda_bg: float = 0.5,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    logits_f32 = logits.float()
    xy = patch_xy.to(device=logits_f32.device, dtype=torch.float32)
    bbox = target_bbox.to(device=logits_f32.device, dtype=torch.float32)
    x1, y1, x2, y2 = bbox[:, 0:1], bbox[:, 1:2], bbox[:, 2:3], bbox[:, 3:4]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    sigma_x = (fitts_coeff * (x2 - x1).clamp(min=eps)).clamp(min=min_sigma)
    sigma_y = (fitts_coeff * (y2 - y1).clamp(min=eps)).clamp(min=min_sigma)
    gauss_logits = -0.5 * (((xy[..., 0] - cx) / sigma_x).pow(2) + ((xy[..., 1] - cy) / sigma_y).pow(2))
    mask = (
        visual_mask.to(device=logits_f32.device, dtype=torch.bool)
        if visual_mask is not None
        else torch.ones_like(logits_f32, dtype=torch.bool)
    )
    gauss_logits = gauss_logits.masked_fill(~mask, -1e9)
    pred_logits = logits_f32.masked_fill(~mask, -1e9)
    target_q = F.softmax(gauss_logits, dim=-1)
    log_p = F.log_softmax(pred_logits, dim=-1)
    kl_loss = F.kl_div(log_p, target_q, reduction="batchmean")
    inside = (xy[..., 0] >= x1) & (xy[..., 0] <= x2) & (xy[..., 1] >= y1) & (xy[..., 1] <= y2) & mask
    p_bg = (log_p.exp() * ((~inside) & mask).float()).sum(dim=-1).clamp(min=0.0, max=1.0 - 1e-4)
    bg_loss = -torch.log(1.0 - p_bg).mean()
    total = kl_loss + lambda_bg * bg_loss
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite V2P loss")
    return total, {"kl": float(kl_loss.detach().item()), "bg": float(bg_loss.detach().item())}


def resolve_qwen3vl_handles(model: nn.Module):
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    tie_flag = bool(getattr(text_cfg, "tie_word_embeddings", getattr(cfg, "tie_word_embeddings", False)))
    hidden_size = int(getattr(text_cfg, "hidden_size", getattr(cfg, "hidden_size", EXPECTED_HIDDEN_SIZE)))
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        embed_tokens, layers, final_norm = lm.embed_tokens, lm.layers, getattr(lm, "norm", None)
    elif hasattr(model, "language_model"):
        lm = model.language_model
        embed_tokens, layers, final_norm = lm.embed_tokens, lm.layers, getattr(lm, "norm", None)
    else:
        embed_tokens, layers = model.model.embed_tokens, model.model.layers
        final_norm = getattr(model.model, "norm", None)
    return embed_tokens, layers, getattr(model, "lm_head", None), tie_flag, hidden_size, final_norm


def freeze_and_attach_lora(model: nn.Module) -> Dict[str, LoRALinear]:
    for p in model.parameters():
        p.requires_grad = False
    _, layers, _, _, _, _ = resolve_qwen3vl_handles(model)
    if len(layers) != EXPECTED_NUM_LAYERS:
        raise RuntimeError(f"[G27] Expected {EXPECTED_NUM_LAYERS} layers, found {len(layers)}.")
    attached: Dict[str, LoRALinear] = {}
    for layer_idx in LORA_LAYERS:
        attn = layers[layer_idx].self_attn
        for proj_name in LORA_TARGET_PROJS:
            wrapper = LoRALinear(getattr(attn, proj_name), r=LORA_RANK, alpha=LORA_ALPHA)
            setattr(attn, proj_name, wrapper)
            attached[f"layers.{layer_idx}.self_attn.{proj_name}"] = wrapper
    for i in range(FROZEN_LAYER_END):
        if any(p.requires_grad for p in layers[i].parameters()):
            raise RuntimeError(f"[G27] Layer L{i} has trainable parameters.")
    return attached


def collect_trainable_params(lora_mods, actor_adapter, pointer_head) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    for m in lora_mods.values():
        params.extend([m.lora_A, m.lora_B])
    params.append(actor_adapter.actor_embed)
    if actor_adapter.actor_lm_head is not None:
        params.append(actor_adapter.actor_lm_head)
    params.extend(pointer_head.parameters())
    return params


def save_delta_checkpoint(
    output_dir: Path,
    name: str,
    step: int,
    lora_mods: Dict[str, LoRALinear],
    actor_adapter: SpareActorTokenAdapter,
    pointer_head: ActorBilinearPointerHead,
    tie_flag: bool,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    ckpt_dir = output_dir / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "lora": {k: {"A": m.lora_A.detach().cpu(), "B": m.lora_B.detach().cpu()} for k, m in lora_mods.items()},
            "actor_embed": actor_adapter.actor_embed.detach().cpu(),
            "actor_lm_head": actor_adapter.actor_lm_head.detach().cpu() if actor_adapter.actor_lm_head is not None else None,
            "pointer_head": {k: v.detach().cpu() for k, v in pointer_head.state_dict().items()},
        },
        ckpt_dir / "deltas.pt",
    )
    pointer_head.export_numpy_npz(ckpt_dir / "pointer_head.npz")
    meta = {"step": step, "tie_word_embeddings": tie_flag, **(extra_meta or {})}
    (ckpt_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ckpt_dir


def load_delta_checkpoint(ckpt_dir: Path, lora_mods, actor_adapter, pointer_head) -> None:
    blob = torch.load(ckpt_dir / "deltas.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        for k, m in lora_mods.items():
            m.lora_A.copy_(blob["lora"][k]["A"].to(m.lora_A.device))
            m.lora_B.copy_(blob["lora"][k]["B"].to(m.lora_B.device))
        actor_adapter.actor_embed.copy_(blob["actor_embed"].to(actor_adapter.actor_embed.device))
        if actor_adapter.actor_lm_head is not None and blob["actor_lm_head"] is not None:
            actor_adapter.actor_lm_head.copy_(blob["actor_lm_head"].to(actor_adapter.actor_lm_head.device))
        pointer_head.load_state_dict(blob["pointer_head"])


def _make_grid_xy(grid_hw: Tuple[int, int], device: torch.device) -> torch.Tensor:
    h, w = grid_hw
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1).unsqueeze(0)


def _prepare_v2p_inputs(
    processor: Any,
    image: Image.Image,
    instruction: str,
    first_dev: torch.device,
) -> Dict[str, torch.Tensor]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"Locate the UI element: {instruction}"},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt")
    actor_col = torch.tensor([[ACTOR_TOKEN_ID]], dtype=inputs["input_ids"].dtype)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], actor_col], dim=1)
    if "attention_mask" in inputs:
        ones = torch.ones((1, 1), dtype=inputs["attention_mask"].dtype)
        inputs["attention_mask"] = torch.cat([inputs["attention_mask"], ones], dim=1)
    for tt_key in ("mm_token_type_ids", "token_type_ids"):
        if tt_key in inputs:
            zeros = torch.zeros((1, 1), dtype=inputs[tt_key].dtype)
            inputs[tt_key] = torch.cat([inputs[tt_key], zeros], dim=1)
    return {k: v.to(first_dev) for k, v in inputs.items()}


def _forward_pointer_logits(
    model: nn.Module,
    pointer_head: ActorBilinearPointerHead,
    inputs: Dict[str, torch.Tensor],
    captured_norm: Dict[str, Optional[torch.Tensor]],
    image_token_id: int,
    spatial_merge_size: int,
    head_device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    captured_norm["h"] = None
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        model(**inputs, use_cache=False, output_hidden_states=False)
    last_h = captured_norm["h"]
    if last_h is None:
        raise RuntimeError("Final norm hook failed to capture result_norm hidden states.")
    last_h = last_h.to(head_device)

    ids = inputs["input_ids"][0].to(head_device)
    vis_mask = ids == image_token_id
    if int(vis_mask.sum().item()) == 0:
        raise RuntimeError("No visual tokens found in input_ids.")
    vis_h = last_h[0, vis_mask, :].unsqueeze(0).float()
    actor_h = last_h[0, -1:, :].float()

    thw = inputs["image_grid_thw"][0].detach().cpu().tolist()
    grid_h = max(1, int(thw[1]) // spatial_merge_size)
    grid_w = max(1, int(thw[2]) // spatial_merge_size)
    patch_xy = _make_grid_xy((grid_h, grid_w), head_device)
    if patch_xy.shape[1] != vis_h.shape[1]:
        # Defensive fallback if image_grid_thw differs from visual token count
        n_vis = vis_h.shape[1]
        side = int(math.isqrt(n_vis))
        patch_xy = _make_grid_xy((side, max(1, (n_vis + side - 1) // max(1, side))), head_device)[:, :n_vis, :]

    with torch.amp.autocast("cuda", enabled=False):
        logits = pointer_head(actor_h, vis_h)
    return logits, patch_xy


def _predict_xy_from_logits(logits: torch.Tensor, patch_xy: torch.Tensor, top_k: int = 5) -> Tuple[float, float]:
    probs = F.softmax(logits[0].float(), dim=-1)
    k = min(top_k, probs.shape[0])
    top_vals, top_idx = torch.topk(probs, k=k)
    weights = top_vals / top_vals.sum().clamp(min=1e-8)
    coords = patch_xy[0, top_idx, :]
    xy = (coords * weights.unsqueeze(-1)).sum(dim=0)
    return float(xy[0].item()), float(xy[1].item())


@torch.no_grad()
def evaluate_screenspot_v2(
    model: nn.Module,
    processor: Any,
    pointer_head: ActorBilinearPointerHead,
    captured_norm: Dict[str, Optional[torch.Tensor]],
    image_token_id: int,
    spatial_merge_size: int,
    first_dev: torch.device,
    head_device: torch.device,
    max_samples: Optional[int] = 200,
) -> Dict[str, Any]:
    """Zero-shot held-out evaluation on lmms-lab/ScreenSpot-v2 (Stage-1 and 2-Stage ZoomClick)."""
    from datasets import load_dataset

    ds = load_dataset(EVAL_BENCHMARK_DATASET, split="train", streaming=True)
    s1_hits, s2_hits, total = 0, 0, 0
    by_bucket: Dict[str, List[int]] = {}

    for row in ds:
        if max_samples is not None and total >= max_samples:
            break
        img = row.get("image")
        bbox = row.get("bbox")
        instr = str(row.get("instruction") or "").strip()
        if not isinstance(img, Image.Image) or not bbox or len(bbox) != 4 or not instr:
            continue
        w, h = img.size
        # ScreenSpot-v2 bbox is pixel [x, y, bw, bh]
        bx, by, bw, bh = [float(v) for v in bbox]
        x1, y1 = bx / float(w), by / float(h)
        x2, y2 = (bx + bw) / float(w), (by + bh) / float(h)

        # Stage 1: full screen resized to <= 960x512
        img_s1 = _resize_to_max_pixels(img, STAGE1_MAX_PIXELS)
        inp1 = _prepare_v2p_inputs(processor, img_s1, instr, first_dev)
        logits1, xy1 = _forward_pointer_logits(
            model, pointer_head, inp1, captured_norm, image_token_id, spatial_merge_size, head_device
        )
        px1, py1 = _predict_xy_from_logits(logits1, xy1, top_k=5)
        hit1 = int(x1 <= px1 <= x2 and y1 <= py1 <= y2)

        # Stage 2: ZoomClick 512x512 crop (40% viewport around Stage-1 prediction)
        crop_w, crop_h = 0.40, 0.40
        left = max(0.0, min(1.0 - crop_w, px1 - 0.5 * crop_w))
        top = max(0.0, min(1.0 - crop_h, py1 - 0.5 * crop_h))
        c_px1, c_py1 = int(round(left * w)), int(round(top * h))
        c_px2, c_py2 = max(c_px1 + 16, int(round((left + crop_w) * w))), max(c_py1 + 16, int(round((top + crop_h) * h)))
        img_s2 = img.convert("RGB").crop((c_px1, c_py1, c_px2, c_py2)).resize((STAGE2_SIZE, STAGE2_SIZE), Image.Resampling.BICUBIC)
        inp2 = _prepare_v2p_inputs(processor, img_s2, instr, first_dev)
        logits2, xy2 = _forward_pointer_logits(
            model, pointer_head, inp2, captured_norm, image_token_id, spatial_merge_size, head_device
        )
        lx2, ly2 = _predict_xy_from_logits(logits2, xy2, top_k=5)
        px2 = (c_px1 + lx2 * (c_px2 - c_px1)) / float(w)
        py2 = (c_py1 + ly2 * (c_py2 - c_py1)) / float(h)
        hit2 = int(x1 <= px2 <= x2 and y1 <= py2 <= y2)

        s1_hits += hit1
        s2_hits += hit2
        total += 1
        bucket = f"{row.get('data_source', 'unk')}_{row.get('data_type', 'unk')}"
        by_bucket.setdefault(bucket, []).append(hit2)

    if total == 0:
        return {"total": 0, "stage1_acc": 0.0, "zoomclick_acc": 0.0}
    res = {
        "total": total,
        "stage1_acc": round(100.0 * s1_hits / total, 2),
        "zoomclick_acc": round(100.0 * s2_hits / total, 2),
        "buckets_zoomclick": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_bucket.items())},
    }
    LOGGER.info("ScreenSpot-v2 (n=%d) | Stage-1: %.2f%% | 2-Stage ZoomClick: %.2f%%", total, res["stage1_acc"], res["zoomclick_acc"])
    return res


def run_dry_run() -> None:
    assert_no_ddp()
    assert_datasets_permissive(list(ALLOWED_DATASETS.keys()))
    head_full = ActorBilinearPointerHead(hidden_size=EXPECTED_HIDDEN_SIZE, rank=POINTER_RANK)
    actual_params = sum(p.numel() for p in head_full.parameters())
    assert actual_params == EXPECTED_POINTER_PARAMS, f"Expected {EXPECTED_POINTER_PARAMS}, got {actual_params}"

    class TinyAttn(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))

    class TinyLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.self_attn = TinyAttn(d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.01 * self.self_attn(x)

    class TinyModel(nn.Module):
        def __init__(self, d: int = 64, vocab: int = 152_000) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"tie_word_embeddings": True, "hidden_size": d})()
            self.language_model = nn.Module()
            self.language_model.embed_tokens = nn.Embedding(vocab, d)
            self.language_model.layers = nn.ModuleList([TinyLayer(d) for _ in range(EXPECTED_NUM_LAYERS)])
            self.language_model.norm = RMSNorm(d)
            self.lm_head = None

        def forward(self, emb: torch.Tensor) -> torch.Tensor:
            h = emb
            for layer in self.language_model.layers:
                h = layer(h)
            return self.language_model.norm(h)

    model = TinyModel(d=64)
    lora_mods = freeze_and_attach_lora(model)
    embed_tokens, _, lm_head, tie_flag, hidden_size, _ = resolve_qwen3vl_handles(model)
    actor_adapter = SpareActorTokenAdapter(embed_tokens, lm_head, tie_flag, token_id=ACTOR_TOKEN_ID)
    pointer_head = ActorBilinearPointerHead(hidden_size=hidden_size, rank=16)
    params = collect_trainable_params(lora_mods, actor_adapter, pointer_head)
    opt = torch.optim.AdamW(params, lr=1e-3)
    patch_xy = _make_grid_xy((4, 4), torch.device("cpu"))
    losses = []
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        ids = torch.randint(0, 1000, (1, 17))
        ids[0, -1] = ACTOR_TOKEN_ID
        emb = actor_adapter.inject_inputs_embeds(ids, embed_tokens(ids))
        h = model(emb)
        logits = pointer_head(h[:, -1, :], h[:, :-1, :])
        loss, _ = v2p_fitts_gaussian_loss(logits, patch_xy, torch.tensor([[0.2, 0.2, 0.6, 0.6]]))
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = save_delta_checkpoint(Path(tmp), "ckpt_step_000003", 3, lora_mods, actor_adapter, pointer_head, tie_flag)
        assert (ckpt / "pointer_head.npz").exists()
        before = float(pointer_head.log_scale.item())
        with torch.no_grad():
            pointer_head.log_scale.fill_(0.0)
        load_delta_checkpoint(ckpt, lora_mods, actor_adapter, pointer_head)
        assert abs(float(pointer_head.log_scale.item()) - before) < 1e-7
    LOGGER.info("DRY-RUN PASSED: pointer_params=%d | losses=%s", actual_params, [round(v, 4) for v in losses])


def main() -> None:
    parser = argparse.ArgumentParser(description="GUI-Owl-1.5-4B Kaggle 2xT4 V2P Trainer")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", default="/kaggle/working/v2p_ckpts")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--lr-lora", type=float, default=2e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-subset", type=int, default=200)
    parser.add_argument("--max-wall-hours", type=float, default=10.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--datasets", nargs="+", default=list(ALLOWED_DATASETS.keys()))
    args = parser.parse_args()

    set_zero_disk_cache_env()
    set_seed(args.seed)
    if args.dry_run:
        run_dry_run()
        return

    t0 = time.monotonic()
    assert_no_ddp()
    assert_datasets_permissive(args.datasets)
    _ensure_qwen3vl_dependencies()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    LOGGER.info("Loading %s across 2xT4 with device_map='balanced' (FP16)...", MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="balanced", low_cpu_mem_usage=True
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    cfg = model.config
    image_token_id = int(getattr(cfg, "image_token_id", DEFAULT_IMAGE_TOKEN_ID))
    vision_cfg = getattr(cfg, "vision_config", None)
    spatial_merge_size = int(getattr(vision_cfg, "spatial_merge_size", 2))

    lora_mods = freeze_and_attach_lora(model)
    embed_tokens, _, lm_head, tie_flag, hidden_size, final_norm = resolve_qwen3vl_handles(model)
    if hidden_size != EXPECTED_HIDDEN_SIZE:
        raise RuntimeError(f"Expected hidden_size={EXPECTED_HIDDEN_SIZE}, got {hidden_size}")
    if final_norm is None:
        raise RuntimeError("Could not resolve final RMSNorm (result_norm) module.")

    actor_adapter = SpareActorTokenAdapter(embed_tokens, lm_head, tie_flag, token_id=ACTOR_TOKEN_ID)
    head_device = next(iter(lora_mods.values())).lora_A.device
    pointer_head = ActorBilinearPointerHead(hidden_size=hidden_size, rank=POINTER_RANK).to(head_device)
    assert sum(p.numel() for p in pointer_head.parameters()) == EXPECTED_POINTER_PARAMS

    # Register forward hooks: (1) inject trainable <ACTOR> row, (2) capture exact result_norm
    def _embed_hook(_mod, hook_args, output):
        return actor_adapter.inject_inputs_embeds(hook_args[0], output)

    captured_norm: Dict[str, Optional[torch.Tensor]] = {"h": None}

    def _norm_hook(_mod, _args, output):
        captured_norm["h"] = output

    embed_tokens.register_forward_hook(_embed_hook)
    final_norm.register_forward_hook(_norm_hook)

    lora_params = [p for m in lora_mods.values() for p in (m.lora_A, m.lora_B)]
    head_params = [actor_adapter.actor_embed] + list(pointer_head.parameters())
    if actor_adapter.actor_lm_head is not None:
        head_params.append(actor_adapter.actor_lm_head)
    all_params = lora_params + head_params

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 0.01},
        ]
    )
    warmup_steps = max(20, int(0.05 * args.max_steps))

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        progress = min(1.0, float(cur_step - warmup_steps) / float(max(1, args.max_steps - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_delta_checkpoint(out_dir, "ckpt_init", 0, lora_mods, actor_adapter, pointer_head, tie_flag, {"phase": "init"})
    _assert_working_disk_budget(out_dir)

    first_dev = next(model.parameters()).device
    eval_history: List[Dict[str, Any]] = []
    best_zoomclick = -1.0

    # Baseline zero-shot evaluation before step 1
    LOGGER.info("Running Step-0 baseline ScreenSpot-v2 evaluation (n=%d)...", args.eval_subset)
    base_eval = evaluate_screenspot_v2(
        model, processor, pointer_head, captured_norm, image_token_id, spatial_merge_size, first_dev, head_device, args.eval_subset
    )
    eval_history.append({"step": 0, "elapsed_min": round((time.monotonic() - t0) / 60.0, 2), **base_eval})
    best_zoomclick = base_eval["zoomclick_acc"]

    rng = random.Random(args.seed + 101)
    optimizer.zero_grad(set_to_none=True)
    step, micro, running_loss, running_kl, running_bg = 0, 0, 0.0, 0.0, 0.0
    max_wall_sec = args.max_wall_hours * 3600.0

    for ex in stream_permissive_examples(args.datasets, max_examples=args.max_steps * args.grad_accum * 2, seed=args.seed):
        if (time.monotonic() - t0) >= max_wall_sec:
            LOGGER.info("Reached wall-clock budget (%.2fh) at step=%d; stopping cleanly for final eval.", args.max_wall_hours, step)
            break

        try:
            if rng.random() < STAGE2_CROP_PROB:
                img_in, bbox_in = _zoomclick_crop_augment(ex["image"], ex["bbox_norm"], rng, out_size=STAGE2_SIZE)
            else:
                img_in = _resize_to_max_pixels(ex["image"], STAGE1_MAX_PIXELS)
                bbox_in = ex["bbox_norm"]

            inputs = _prepare_v2p_inputs(processor, img_in, ex["instruction"], first_dev)
            logits, patch_xy = _forward_pointer_logits(
                model, pointer_head, inputs, captured_norm, image_token_id, spatial_merge_size, head_device
            )
            with torch.amp.autocast("cuda", enabled=False):
                bbox_t = torch.tensor([bbox_in], dtype=torch.float32, device=head_device)
                loss, parts = v2p_fitts_gaussian_loss(logits, patch_xy, bbox_t)
                scaled_loss = loss / float(args.grad_accum)
            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.item()) / float(args.grad_accum)
            running_kl += parts["kl"] / float(args.grad_accum)
            running_bg += parts["bg"] / float(args.grad_accum)
            micro += 1
        except torch.cuda.OutOfMemoryError:
            LOGGER.warning("CUDA OOM on sample (source=%s); clearing cache and skipping.", ex.get("source"))
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            continue
        except Exception as exc:
            LOGGER.warning("Skipping sample due to error: %s", exc)
            continue

        if micro % args.grad_accum == 0:
            scaler.unscale_(optimizer)
            by_dev: Dict[torch.device, List[nn.Parameter]] = {}
            for _p in all_params:
                if _p.grad is not None:
                    by_dev.setdefault(_p.device, []).append(_p)
            for _dev_params in by_dev.values():
                torch.nn.utils.clip_grad_norm_(_dev_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % 25 == 0 or step == 1:
                elapsed_min = (time.monotonic() - t0) / 60.0
                LOGGER.info(
                    "step=%d/%d | loss=%.4f (kl=%.4f bg=%.4f) | lr_head=%.2e | elapsed=%.1fm",
                    step,
                    args.max_steps,
                    running_loss,
                    running_kl,
                    running_bg,
                    scheduler.get_last_lr()[1],
                    elapsed_min,
                )

            if step % args.eval_every == 0 or step == args.max_steps:
                ev = evaluate_screenspot_v2(
                    model,
                    processor,
                    pointer_head,
                    captured_norm,
                    image_token_id,
                    spatial_merge_size,
                    first_dev,
                    head_device,
                    args.eval_subset,
                )
                ev_rec = {"step": step, "loss": round(running_loss, 4), "elapsed_min": round((time.monotonic() - t0) / 60.0, 2), **ev}
                eval_history.append(ev_rec)
                save_delta_checkpoint(out_dir, "ckpt_latest", step, lora_mods, actor_adapter, pointer_head, tie_flag, ev_rec)
                if ev["zoomclick_acc"] >= best_zoomclick:
                    best_zoomclick = ev["zoomclick_acc"]
                    save_delta_checkpoint(out_dir, "ckpt_best", step, lora_mods, actor_adapter, pointer_head, tie_flag, ev_rec)
                    shutil.copy2(out_dir / "ckpt_best" / "pointer_head.npz", out_dir / "best_pointer_head.npz")
                    LOGGER.info("New BEST checkpoint at step=%d | ScreenSpot-v2 ZoomClick=%.2f%%", step, best_zoomclick)
                (out_dir / "eval_history.json").write_text(json.dumps(eval_history, indent=2), encoding="utf-8")
                _assert_working_disk_budget(out_dir)

            running_loss, running_kl, running_bg = 0.0, 0.0, 0.0
            if step >= args.max_steps:
                break

    # Reload best checkpoint and run FULL ScreenSpot-v2 benchmark (all 1,272 samples)
    best_dir = out_dir / "ckpt_best"
    if best_dir.exists():
        load_delta_checkpoint(best_dir, lora_mods, actor_adapter, pointer_head)
    LOGGER.info("Running FINAL full ScreenSpot-v2 evaluation on best checkpoint...")
    final_eval = evaluate_screenspot_v2(
        model, processor, pointer_head, captured_norm, image_token_id, spatial_merge_size, first_dev, head_device, max_samples=None
    )
    summary = {
        "model_id": MODEL_ID,
        "final_step": step,
        "elapsed_hours": round((time.monotonic() - t0) / 3600.0, 2),
        "best_subset_zoomclick_acc": best_zoomclick,
        "final_full_screenspot_v2": final_eval,
        "eval_history": eval_history,
    }
    (out_dir / "final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _assert_working_disk_budget(out_dir)
    LOGGER.info("DONE | step=%d | full ScreenSpot-v2 Stage-1=%.2f%% ZoomClick=%.2f%%", step, final_eval["stage1_acc"], final_eval["zoomclick_acc"])


if __name__ == "__main__":
    main()
