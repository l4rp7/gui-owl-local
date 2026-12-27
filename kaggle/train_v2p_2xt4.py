#!/usr/bin/env python3
"""Kaggle 2xT4 FP16 V2P training pipeline for mPLUG/GUI-Owl-1.5-4B-Instruct."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ID = "mPLUG/GUI-Owl-1.5-4B-Instruct"
ACTOR_TOKEN_ID = 151_669
EXPECTED_HIDDEN_SIZE = 2560
EXPECTED_NUM_LAYERS = 36
FROZEN_LAYER_END = 32
LORA_LAYERS = (32, 33, 34, 35)
LORA_TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_RANK = 8
LORA_ALPHA = 16
POINTER_RANK = 128
EXPECTED_POINTER_PARAMS = 660_481
DEFAULT_GRAD_ACCUM = 32

ALLOWED_DATASETS: Dict[str, str] = {
    "ServiceNow/GroundCUA": "MIT",
    "OpenGVLab/ScaleCUA-Data": "Apache-2.0",
    "OS-Copilot/OS-Atlas-data": "Apache-2.0",
}

FORBIDDEN_DATASET_SUBSTRINGS: Tuple[str, ...] = (
    "screenspot-pro",
    "screenspot_pro",
    "screenspotpro",
    "uground-v1-data",
    "uground_v1_data",
    "uground-v1",
    "uground",
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
LOGGER = logging.getLogger("v2p_2xt4")


def assert_no_ddp() -> None:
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
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
        embed_tokens, layers = lm.embed_tokens, lm.layers
    elif hasattr(model, "language_model"):
        lm = model.language_model
        embed_tokens, layers = lm.embed_tokens, lm.layers
    else:
        embed_tokens, layers = model.model.embed_tokens, model.model.layers
    return embed_tokens, layers, getattr(model, "lm_head", None), tie_flag, hidden_size


def freeze_and_attach_lora(model: nn.Module) -> Dict[str, LoRALinear]:
    for p in model.parameters():
        p.requires_grad = False
    _, layers, _, _, _ = resolve_qwen3vl_handles(model)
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
    step: int,
    lora_mods: Dict[str, LoRALinear],
    actor_adapter: SpareActorTokenAdapter,
    pointer_head: ActorBilinearPointerHead,
    tie_flag: bool,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    ckpt_dir = output_dir / f"ckpt_step_{step:06d}"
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


def stream_permissive_examples(dataset_names: Sequence[str], max_examples: int) -> Iterator[Dict[str, Any]]:
    from datasets import load_dataset

    assert_datasets_permissive(dataset_names)
    yielded = 0
    for ds_name in dataset_names:
        try:
            ds = load_dataset(ds_name, split="train", streaming=True)
        except Exception as exc:
            LOGGER.warning("Skipping unstreamable dataset %s: %s", ds_name, exc)
            continue
        for row in ds:
            img = row.get("image")
            bbox = row.get("bbox") or row.get("bbox_norm")
            instr = row.get("instruction") or row.get("text") or "Click the target element"
            if img is None or bbox is None or len(bbox) != 4:
                continue
            yield {"image": img, "instruction": str(instr), "bbox_norm": [float(v) for v in bbox]}
            yielded += 1
            if yielded >= max_examples:
                return


def _make_grid_xy(grid_hw: Tuple[int, int], device: torch.device) -> torch.Tensor:
    h, w = grid_hw
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1).unsqueeze(0)


def _assert_working_disk_budget(root: Path, max_bytes: int = 4_800_000_000) -> None:
    total = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    if total > max_bytes:
        raise RuntimeError(f"/kaggle/working budget exceeded: {total / 1e9:.2f} GB > {max_bytes / 1e9:.2f} GB")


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
            self.lm_head = None

        def forward(self, emb: torch.Tensor) -> torch.Tensor:
            h = emb
            for layer in self.language_model.layers:
                h = layer(h)
            return h

    model = TinyModel(d=64)
    lora_mods = freeze_and_attach_lora(model)
    embed_tokens, _, lm_head, tie_flag, hidden_size = resolve_qwen3vl_handles(model)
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
        ckpt = save_delta_checkpoint(Path(tmp), 3, lora_mods, actor_adapter, pointer_head, tie_flag)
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
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--datasets", nargs="+", default=list(ALLOWED_DATASETS.keys()))
    args = parser.parse_args()

    set_zero_disk_cache_env()
    set_seed(args.seed)
    if args.dry_run:
        run_dry_run()
        return

    assert_no_ddp()
    assert_datasets_permissive(args.datasets)
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="balanced", low_cpu_mem_usage=True
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    lora_mods = freeze_and_attach_lora(model)
    embed_tokens, _, lm_head, tie_flag, hidden_size = resolve_qwen3vl_handles(model)
    assert hidden_size == EXPECTED_HIDDEN_SIZE
    actor_adapter = SpareActorTokenAdapter(embed_tokens, lm_head, tie_flag, token_id=ACTOR_TOKEN_ID)
    head_device = next(iter(lora_mods.values())).lora_A.device
    pointer_head = ActorBilinearPointerHead(hidden_size=hidden_size, rank=POINTER_RANK).to(head_device)
    assert sum(p.numel() for p in pointer_head.parameters()) == EXPECTED_POINTER_PARAMS

    params = collect_trainable_params(lora_mods, actor_adapter, pointer_head)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_delta_checkpoint(out_dir, 0, lora_mods, actor_adapter, pointer_head, tie_flag, {"phase": "init"})
    _assert_working_disk_budget(out_dir)

    optimizer.zero_grad(set_to_none=True)
    step, micro, running_loss = 0, 0, 0.0
    first_dev = next(model.parameters()).device
    for ex in stream_permissive_examples(args.datasets, max_examples=args.max_steps * args.grad_accum):
        inputs = processor(
            text=f"<|vision_start|><|image_pad|><|vision_end|>{ex['instruction']}<|actor|>",
            images=ex["image"],
            return_tensors="pt",
        )
        inputs = {k: v.to(first_dev) for k, v in inputs.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            outputs = model(**inputs, output_hidden_states=True, use_cache=False)
            last_h = outputs.hidden_states[-1].to(head_device)
        with torch.amp.autocast("cuda", enabled=False):
            actor_h = last_h[:, -1, :].float()
            vis_h = last_h[:, :-1, :].float()
            n_vis = vis_h.shape[1]
            side = int(math.isqrt(n_vis))
            grid_hw = (side, max(1, n_vis // max(1, side)))
            patch_xy = _make_grid_xy(grid_hw, head_device)[:, :n_vis, :]
            logits = pointer_head(actor_h, vis_h)
            bbox = torch.tensor([ex["bbox_norm"]], dtype=torch.float32, device=head_device)
            loss, _ = v2p_fitts_gaussian_loss(logits, patch_xy, bbox)
            loss = loss / float(args.grad_accum)
        scaler.scale(loss).backward()
        running_loss += float(loss.item())
        micro += 1
        if micro % args.grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0 or step == args.max_steps:
                save_delta_checkpoint(out_dir, step, lora_mods, actor_adapter, pointer_head, tie_flag, {"loss": running_loss})
                _assert_working_disk_budget(out_dir)
                LOGGER.info("step=%d/%d | loss=%.4f", step, args.max_steps, running_loss)
            running_loss = 0.0
            if step >= args.max_steps:
                break
    LOGGER.info("Kaggle 2xT4 V2P training completed cleanly at step=%d", step)


if __name__ == "__main__":
    main()
