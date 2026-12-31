"""Drop-in GUI-Owl Pointer/ZoomClick HTTP server matching DeskDive's grounder protocol."""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
from io import BytesIO
from threading import Lock
from time import perf_counter_ns
from typing import Any, Callable, Tuple
from urllib import request as urlrequest

import numpy as np
from PIL import Image

from .frame_delta import FrameDeltaConfig, FrameDeltaGate
from .phase0 import fuse_stage1_stage2_log_density, normalized_entropy_ratio
from .pointer_head import (
    HAS_TORCH,
    BilinearPointerHead,
    EngineMode,
    ModeController,
    NumpyBilinearPointerHead,
    PointerResult,
    SafeGroundConfig,
    ZoomClickConfig,
    prepare_zoomclick_stage,
    project_crop_point,
    soft_argmax_2d,
    softmax_1d,
    stage2_crop_box,
)

if HAS_TORCH:
    import torch

RESULT_NORM_MAGIC = 0x4D524E52
RESULT_NORM_HDR_FMT = "<IIIIQ"
RESULT_NORM_HDR_SIZE = struct.calcsize(RESULT_NORM_HDR_FMT)


def decode_png(url: str) -> Image.Image:
    prefix = "data:image/png;base64,"
    if not isinstance(url, str) or not url.startswith(prefix):
        raise ValueError("Expected an inline PNG")
    raw = base64.b64decode(url[len(prefix) :], validate=True)
    with Image.open(BytesIO(raw), formats=["PNG"]) as image:
        if image.width * image.height > 8192 * 4320:
            raise ValueError("Image too large")
        return image.convert("RGB")


def parse_messages(messages: list) -> Tuple[str, Image.Image]:
    prompt_parts: list[str] = []
    image: Image.Image | None = None
    for msg in messages:
        role = msg.get("role")
        if role not in ("system", "user", "assistant"):
            raise ValueError("Invalid role")
        parts = msg.get("content")
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        for part in parts:
            ptype = part.get("type")
            if ptype == "text" and isinstance(part.get("text"), str):
                if role == "user":
                    prompt_parts.append(part["text"])
            elif ptype == "image_url":
                image = decode_png(part["image_url"]["url"])
            else:
                raise ValueError("Invalid message content")
    if image is None:
        raise ValueError("Missing screenshot")
    return "\n".join(prompt_parts), image


def fetch_result_norm(llama_url: str, timeout: float = 5.0) -> Tuple[np.ndarray, int] | None:
    req = urlrequest.Request(f"{llama_url.rstrip('/')}/v1/result_norm", method="GET")
    with urlrequest.urlopen(req, timeout=timeout) as resp:
        if resp.status == 204:
            return None
        raw = resp.read()
    if len(raw) < RESULT_NORM_HDR_SIZE:
        raise ValueError("Truncated result_norm header")
    magic, version, n_embd, n_tok, seq = struct.unpack_from(RESULT_NORM_HDR_FMT, raw, 0)
    if magic != RESULT_NORM_MAGIC or version != 1:
        raise ValueError(f"Unexpected result_norm header: magic={hex(magic)} v={version}")
    arr = np.frombuffer(raw, dtype=np.float32, offset=RESULT_NORM_HDR_SIZE)
    if arr.size != n_tok * n_embd:
        raise ValueError(f"result_norm payload mismatch: got {arr.size}, expected {n_tok * n_embd}")
    return arr.reshape(n_tok, n_embd), int(seq)


def _trigger_llama_prefill(llama_url: str, image: Image.Image, prompt: str, timeout: float = 30.0) -> None:
    buf = BytesIO()
    image.save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    payload = json.dumps(
        {
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
    ).encode("utf-8")
    req = urlrequest.Request(
        f"{llama_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlrequest.urlopen(req, timeout=timeout) as resp:
        resp.read()


class GuiOwlEngine:
    def __init__(
        self,
        model_id: str,
        pointer_head: NumpyBilinearPointerHead | BilinearPointerHead,
        hidden_fn: Callable[[Image.Image, str, Tuple[int, int]], Tuple[Any, Any]],
        reflect_fn: Callable[[Image.Image, str], str] | None = None,
        sg_cfg: SafeGroundConfig = SafeGroundConfig(),
        zc_cfg: ZoomClickConfig = ZoomClickConfig(),
        device: str = "cpu",
        delta_gate: FrameDeltaGate | None = None,
        skip_zoom_entropy_threshold: float = 0.0,
        use_jacobian_fusion: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._is_numpy = isinstance(pointer_head, NumpyBilinearPointerHead)
        if not self._is_numpy and HAS_TORCH:
            self.head = pointer_head.to(torch.device(device)).eval()
        else:
            self.head = pointer_head
        self.hidden_fn = hidden_fn
        self.reflect_fn = reflect_fn
        self.controller = ModeController(sg_cfg)
        self.zc_cfg = zc_cfg
        self.delta_gate = delta_gate
        self.skip_zoom_entropy_threshold = float(skip_zoom_entropy_threshold)
        self.use_jacobian_fusion = bool(use_jacobian_fusion)

    def _score(self, image: Image.Image, prompt: str, grid: Tuple[int, int]) -> np.ndarray:
        actor_h, vis_h = self.hidden_fn(image, prompt, grid)
        w_p, h_p = grid
        if self._is_numpy:
            logits = self.head(np.asarray(actor_h, dtype=np.float32), np.asarray(vis_h, dtype=np.float32))
            probs = softmax_1d(logits)
            return probs.reshape(h_p, w_p)
        with torch.inference_mode():
            dev = torch.device(self.device)
            a_t = torch.as_tensor(actor_h, device=dev, dtype=torch.float32).unsqueeze(0)
            v_t = torch.as_tensor(vis_h, device=dev, dtype=torch.float32).unsqueeze(0)
            logits = self.head(a_t, v_t).squeeze(0)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs.reshape(h_p, w_p)

    def localize(self, image: Image.Image, prompt: str) -> PointerResult:
        decision = self.delta_gate.evaluate(image, prompt) if self.delta_gate is not None else None
        if decision is not None and decision.action == "skip" and decision.cached_result is not None:
            return decision.cached_result

        if decision is not None and decision.action == "roi" and decision.roi_box is not None:
            crop = decision.roi_box
            s2_img, s2_grid = prepare_zoomclick_stage(image, stage=2, crop_box=crop, cfg=self.zc_cfg)
            p2 = self._score(s2_img, prompt, s2_grid)
            pt2 = soft_argmax_2d(p2)
            x_n1000, y_n1000 = project_crop_point(pt2, crop, image.size)
            cx = (crop[0] + crop[2]) / (2.0 * max(1, image.size[0]))
            cy = (crop[1] + crop[3]) / (2.0 * max(1, image.size[1]))
            history = np.array([[cx, cy], [x_n1000 / 1000.0, y_n1000 / 1000.0]], dtype=np.float64)
            mode, h_ax, u_ta, u_ie, u_cd, u_tot, abstain = self.controller.decide(p2, history)
            if abstain or mode == EngineMode.REFLECT_COT:
                s1_img, s1_grid = prepare_zoomclick_stage(image, stage=1, cfg=self.zc_cfg)
                p1 = self._score(s1_img, prompt, s1_grid)
                pt1 = soft_argmax_2d(p1)
                crop = stage2_crop_box(image.size, pt1, cfg=self.zc_cfg)
                s2_img, s2_grid = prepare_zoomclick_stage(image, stage=2, crop_box=crop, cfg=self.zc_cfg)
                p2 = self._score(s2_img, prompt, s2_grid)
                pt2 = soft_argmax_2d(p2)
                x_n1000, y_n1000 = project_crop_point(pt2, crop, image.size)
                history = np.array([[pt1[0], pt1[1]], [x_n1000 / 1000.0, y_n1000 / 1000.0]], dtype=np.float64)
                mode, h_ax, u_ta, u_ie, u_cd, u_tot, abstain = self.controller.decide(p2, history)
        else:
            s1_img, s1_grid = prepare_zoomclick_stage(image, stage=1, cfg=self.zc_cfg)
            p1 = self._score(s1_img, prompt, s1_grid)
            pt1 = soft_argmax_2d(p1)
            # Phase 0: Normalized-Entropy Skip-Zoom (H_tilde = H / ln(N))
            if self.skip_zoom_entropy_threshold > 0.0 and normalized_entropy_ratio(p1) <= self.skip_zoom_entropy_threshold:
                mode, h_ax, u_ta, u_ie, u_cd, u_tot, abstain = self.controller.decide(p1)
                res = PointerResult(
                    x_norm1000=round(pt1[0] * 1000.0, 2),
                    y_norm1000=round(pt1[1] * 1000.0, 2),
                    stage=1,
                    mode=mode,
                    axial_entropy=h_ax,
                    u_ta=u_ta,
                    u_ie=u_ie,
                    u_cd=u_cd,
                    u_total=u_tot,
                    abstain=abstain,
                    crop_box=None,
                )
                if self.delta_gate is not None:
                    self.delta_gate.commit(image, prompt, res)
                return res
            crop = stage2_crop_box(image.size, pt1, cfg=self.zc_cfg)
            s2_img, s2_grid = prepare_zoomclick_stage(image, stage=2, crop_box=crop, cfg=self.zc_cfg)
            p2 = self._score(s2_img, prompt, s2_grid)
            if self.use_jacobian_fusion:
                fused_xy, _, _ = fuse_stage1_stage2_log_density(p1, p2, crop, image.size)
                x_n1000, y_n1000 = fused_xy[0] * 1000.0, fused_xy[1] * 1000.0
            else:
                pt2 = soft_argmax_2d(p2)
                x_n1000, y_n1000 = project_crop_point(pt2, crop, image.size)
            history = np.array([[pt1[0], pt1[1]], [x_n1000 / 1000.0, y_n1000 / 1000.0]], dtype=np.float64)
            mode, h_ax, u_ta, u_ie, u_cd, u_tot, abstain = self.controller.decide(p2, history)

        res = PointerResult(
            x_norm1000=round(x_n1000, 2),
            y_norm1000=round(y_n1000, 2),
            stage=2,
            mode=mode,
            axial_entropy=h_ax,
            u_ta=u_ta,
            u_ie=u_ie,
            u_cd=u_cd,
            u_total=u_tot,
            abstain=abstain,
            crop_box=crop,
        )
        if self.delta_gate is not None:
            self.delta_gate.commit(image, prompt, res)
        return res


def create_app(engine: GuiOwlEngine):
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="GUI-Owl Pointer Grounder")
    lock = Lock()

    @app.get("/health")
    def health():
        return {
            "model": engine.model_id,
            "device": str(engine.device),
            "backend": "numpy" if engine._is_numpy else "torch",
            "pointer_params": engine.head.param_count(),
            "zoomclick": {
                "stage1": list(engine.zc_cfg.stage1_size),
                "stage2": list(engine.zc_cfg.stage2_size),
            },
            "delta_gate": engine.delta_gate.stats() if engine.delta_gate is not None else {"enabled": False},
        }

    @app.post("/v1/chat/completions")
    def complete(request: dict):
        if request.get("model", engine.model_id) != engine.model_id or request.get("stream", False):
            raise HTTPException(422, "Expected the loaded model and a non-streaming request")
        start = perf_counter_ns()
        try:
            prompt, image = parse_messages(request["messages"])
        except (KeyError, TypeError, ValueError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(422, "Expected chat messages with an inline PNG") from exc

        with lock:
            res = engine.localize(image, prompt)
            if res.mode == EngineMode.REFLECT_COT and engine.reflect_fn is not None:
                answer = engine.reflect_fn(image, prompt)
            elif res.abstain:
                answer = json.dumps({"found": False}, separators=(",", ":"))
            else:
                answer = json.dumps(
                    {"x": res.x_norm1000, "y": res.y_norm1000, "space": "norm1000"},
                    separators=(",", ":"),
                )

        elapsed_ms = (perf_counter_ns() - start) / 1_000_000
        return {
            "model": engine.model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}}],
            "usage": {
                "latency_ms": elapsed_ms,
                "mode": res.mode.value,
                "axial_entropy": round(res.axial_entropy, 4),
                "u_total": round(res.u_total, 4),
            },
        }

    return app


def _llama_hidden_adapter(llama_url: str, d_model: int):
    last_seq = [-1]

    def hidden_fn(img: Image.Image, prompt: str, grid: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        n_vis = grid[0] * grid[1]
        _trigger_llama_prefill(llama_url, img, prompt)
        fetched = fetch_result_norm(llama_url)
        if fetched is None:
            raise RuntimeError("llama.cpp /v1/result_norm returned 204 after prefill")
        arr, seq = fetched
        if seq <= last_seq[0]:
            raise RuntimeError(f"Stale /v1/result_norm sequence: {seq} <= {last_seq[0]}")
        last_seq[0] = seq
        if arr.shape[0] < n_vis + 1:
            raise RuntimeError("llama.cpp /v1/result_norm returned insufficient tokens")
        vis = arr[:n_vis].copy()
        actor = arr[-1].copy()
        if vis.shape[-1] != d_model:
            raise ValueError(f"Expected d_model={d_model}, got {vis.shape[-1]}")
        return actor, vis

    return hidden_fn


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="GUI-Owl Pointer Grounder Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--model-id", default="gui-owl-1.5-4b-pointer")
    parser.add_argument("--llama-url", default="http://127.0.0.1:8080")
    parser.add_argument("--d-model", type=int, default=2560)
    parser.add_argument("--pointer-npz", default=os.environ.get("GUI_OWL_POINTER_NPZ"))
    parser.add_argument("--delta-gate", type=float, default=0.0, help="Enable FrameDeltaGate SAD threshold (0 disables)")
    parser.add_argument("--skip-zoom-entropy", type=float, default=0.0, help="Phase 0 normalized-entropy skip-zoom threshold (0 disables)")
    parser.add_argument("--jacobian-fusion", action="store_true", help="Phase 0 Jacobian-corrected Stage-1/Stage-2 log-density fusion")
    args = parser.parse_args()

    if args.pointer_npz:
        head = NumpyBilinearPointerHead.from_npz(args.pointer_npz)
        if head.d_model != args.d_model:
            raise ValueError(f"pointer NPZ d_model={head.d_model} != --d-model={args.d_model}")
    else:
        head = NumpyBilinearPointerHead(d_model=args.d_model, rank=128)
    gate = FrameDeltaGate(FrameDeltaConfig(tile_sad_threshold=args.delta_gate)) if args.delta_gate > 0.0 else None
    engine = GuiOwlEngine(
        model_id=args.model_id,
        pointer_head=head,
        hidden_fn=_llama_hidden_adapter(args.llama_url, args.d_model),
        delta_gate=gate,
        skip_zoom_entropy_threshold=args.skip_zoom_entropy,
        use_jacobian_fusion=args.jacobian_fusion,
    )
    uvicorn.run(create_app(engine), host=args.host, port=args.port, ws="none")


if __name__ == "__main__":
    main()
