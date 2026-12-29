"""X11-free 1280x720 H.264 video HUD recorder and mathematical workflow statistics."""

from __future__ import annotations

import subprocess
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 15


def _dist(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    a = np.asarray(vals, dtype=float)
    return {
        k: round(float(v), 2)
        for k, v in zip(
            ("mean", "p50", "p95", "p99"),
            (a.mean(), np.percentile(a, 50), np.percentile(a, 95), np.percentile(a, 99)),
        )
    }


def compute_workflow_stats(
    records: List[Dict[str, Any]],
    delta_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    n = len(records)
    dm = delta_metrics or {}
    errs = [
        float(np.hypot(r["pred_xy"][0] - r["gt_xy"][0], r["pred_xy"][1] - r["gt_xy"][1]))
        for r in records
        if r.get("pred_xy") and r.get("gt_xy")
    ]
    pe = _dist(errs)
    by_app: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_app[r.get("app", "unknown")].append(r)

    tf = int(dm.get("total_frames", max(n, 1)))
    sk = int(dm.get("skip_hits", sum(r.get("delta_gate") == "SKIP" for r in records)))
    ro = int(dm.get("roi_hits", sum(r.get("delta_gate") == "ROI" for r in records)))
    fu = int(dm.get("full_runs", sum(r.get("delta_gate", "FULL") == "FULL" for r in records)))

    def pct(fn: Any, xs: List[Dict[str, Any]]) -> float:
        return round(100.0 * sum(bool(fn(x)) for x in xs) / max(len(xs), 1), 2)

    app_complete = {
        a: all(bool(x.get("dom_pass")) for x in xs) for a, xs in by_app.items()
    }
    task_completion_pct = round(
        100.0 * sum(app_complete.values()) / max(len(app_complete), 1), 2
    )

    return {
        "total_steps": n,
        "total_workflows": len(by_app),
        "click_in_bbox_acc_pct": pct(lambda r: r.get("click_hit"), records),
        "dom_state_pass_pct": pct(lambda r: r.get("dom_pass"), records),
        "task_completion_pct": task_completion_pct,
        "pixel_error_px": {"mean": pe["mean"], "median": pe["p50"], "p95": pe["p95"]},
        "latency_ms": {
            k: _dist([float(r.get(f"{k}_ms", 0.0)) for r in records])
            for k in ("stage1", "stage2", "pointer_head", "total_step")
        },
        "delta_gate": {
            "total_frames": tf,
            "skip_hits": sk,
            "roi_hits": ro,
            "full_runs": fu,
            "skip_rate_pct": round(100.0 * sk / max(tf, 1), 2),
        },
        "per_app": {
            a: {
                "steps": len(xs),
                "workflow_passed": app_complete[a],
                "click_in_bbox_acc_pct": pct(lambda r: r.get("click_hit"), xs),
                "dom_state_pass_pct": pct(lambda r: r.get("dom_pass"), xs),
                "total_step_mean_ms": _dist([float(r.get("total_step_ms", 0.0)) for r in xs])["mean"],
            }
            for a, xs in by_app.items()
        },
    }


def _dashed_rect(
    d: ImageDraw.ImageDraw,
    box: Tuple[float, float, float, float],
    color: Tuple[int, int, int],
    width: int = 2,
    dash: int = 10,
) -> None:
    x1, y1, x2, y2 = map(int, box)
    for x in range(x1, x2, dash * 2):
        d.line([(x, y1), (min(x + dash, x2), y1)], fill=color, width=width)
        d.line([(x, y2), (min(x + dash, x2), y2)], fill=color, width=width)
    for y in range(y1, y2, dash * 2):
        d.line([(x1, y), (x1, min(y + dash, y2))], fill=color, width=width)
        d.line([(x2, y), (x2, min(y + dash, y2))], fill=color, width=width)


class VideoHUDRecorder:
    def __init__(self, out_path: str = "gui_owl_chromium_workflow.mp4", fps: int = FPS) -> None:
        self.fps = fps
        self.prev_xy = (W // 2, H // 2)
        self.font = ImageFont.load_default()
        self.proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out_path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def _emit(self, img: Image.Image) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(img.convert("RGB").resize((W, H)).tobytes())

    def _draw_hud(self, d: ImageDraw.ImageDraw, s: Dict[str, Any]) -> None:
        d.rectangle([0, 0, W, 32], fill=(15, 20, 30))
        d.rectangle([0, H - 30, W, H], fill=(15, 20, 30))
        top = (
            f"GUI-OWL-LOCAL | {s.get('app', '?')} | Step {s.get('k', 0)}/{s.get('n', 0)} | "
            f"{str(s.get('instruction', ''))[:72]}"
        )
        bot = (
            f"DeltaGate: {s.get('delta_gate', 'FULL')} | "
            f"Latency: {s.get('total_step_ms', 0.0):.0f} ms | "
            f"Click Acc: {s.get('click_acc_pct', 0.0):.1f}% | "
            f"DOM Pass: {s.get('dom_pass_pct', 0.0):.1f}%"
        )
        d.text((12, 10), top, fill=(240, 244, 248), font=self.font)
        d.text((12, H - 20), bot, fill=(140, 220, 255), font=self.font)

    def record_step(
        self,
        before_img: Image.Image,
        s: Dict[str, Any],
        after_img: Optional[Image.Image] = None,
        hold_frames: int = 7,
    ) -> None:
        base = before_img.convert("RGB").resize((W, H))
        nx, ny = map(int, s.get("pred_xy", self.prev_xy))
        px, py = self.prev_xy
        hit_col = (46, 204, 113) if s.get("click_hit") else (231, 76, 60)

        for i in range(1, 9):
            t = i / 8.0
            t = t * t * (3.0 - 2.0 * t)
            cx, cy = int(px + (nx - px) * t), int(py + (ny - py) * t)
            f = base.copy()
            d = ImageDraw.Draw(f)
            if s.get("gt_bbox"):
                _dashed_rect(d, s["gt_bbox"], (0, 220, 255), 2)
            if s.get("crop_box"):
                d.rectangle(s["crop_box"], outline=(255, 191, 0), width=2)
            d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(255, 255, 255), outline=(0, 0, 0))
            self._draw_hud(d, s)
            self._emit(f)

        for j in range(hold_frames):
            r = 8 + j * 4
            f = base.copy()
            d = ImageDraw.Draw(f)
            if s.get("gt_bbox"):
                _dashed_rect(d, s["gt_bbox"], (0, 220, 255), 2)
            if s.get("crop_box"):
                d.rectangle(s["crop_box"], outline=(255, 191, 0), width=2)
            d.ellipse([nx - r, ny - r, nx + r, ny + r], outline=hit_col, width=3)
            self._draw_hud(d, s)
            self._emit(f)

        if after_img is not None:
            after = after_img.convert("RGB").resize((W, H))
            for _ in range(5):
                f = after.copy()
                d = ImageDraw.Draw(f)
                self._draw_hud(d, s)
                self._emit(f)

        self.prev_xy = (nx, ny)

    def finish(self, stats: Dict[str, Any]) -> None:
        card = Image.new("RGB", (W, H), (14, 18, 28))
        d = ImageDraw.Draw(card)
        lines = [
            "GUI-OWL-LOCAL CHROMIUM WORKFLOW SUMMARY",
            f"Steps: {stats['total_steps']}  |  Click In-BBox Acc: {stats['click_in_bbox_acc_pct']}%  |  "
            f"DOM State Pass: {stats['dom_state_pass_pct']}%  |  Workflows Completed: {stats['task_completion_pct']}%",
            f"Pixel Error (px): mean={stats['pixel_error_px']['mean']}  "
            f"median={stats['pixel_error_px']['median']}  p95={stats['pixel_error_px']['p95']}",
            f"Total Latency (ms): mean={stats['latency_ms']['total_step']['mean']}  "
            f"p50={stats['latency_ms']['total_step']['p50']}  p95={stats['latency_ms']['total_step']['p95']}  "
            f"p99={stats['latency_ms']['total_step']['p99']}",
            f"DeltaGate: FULL={stats['delta_gate']['full_runs']}  ROI={stats['delta_gate']['roi_hits']}  "
            f"SKIP={stats['delta_gate']['skip_hits']}  ({stats['delta_gate']['skip_rate_pct']}% skip)",
        ]
        for idx, line in enumerate(lines):
            d.text((64, 170 + idx * 54), line, fill=(235, 240, 250), font=self.font)
        for _ in range(self.fps * 3):
            self._emit(card)
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        self.proc.wait()
