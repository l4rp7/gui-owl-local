"""Closed-loop Chromium day-to-day & professional workflow benchmark for gui-owl-local."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT.parent, ROOT.parent / "engine"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import workflow_apps
import video_hud
from engine.gui_owl.frame_delta import FrameDeltaGate
from engine.gui_owl.pointer_head import (
    EngineMode,
    ModeController,
    NumpyBilinearPointerHead,
    PointerResult,
    ZoomClickConfig,
    prepare_zoomclick_stage,
    project_crop_point,
    soft_argmax_2d,
    softmax_1d,
    stage2_crop_box,
)

W, H = 1280, 720
ZCFG = ZoomClickConfig(stage1_size=(960, 512), stage2_size=(512, 512), crop_fraction=0.40)


class DaemonClient:
    def __init__(self, binary: str, model: str, mmproj: str, head_npz: str) -> None:
        self.head = NumpyBilinearPointerHead.from_npz(head_npz)
        self.ctrl = ModeController()
        self.proc = subprocess.Popen(
            [binary, model, mmproj],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        ready = self.proc.stdout.readline().strip()
        if ready != "READY":
            raise RuntimeError(f"Daemon failed to start, got: {ready!r}")

    def _infer_stage(self, img: Image.Image, instr: str, tmp: Path) -> Tuple[np.ndarray, float, float]:
        ip, op = tmp / "in.png", tmp / "out.bin"
        img.save(ip, format="PNG", compress_level=1)
        assert self.proc.stdin is not None and self.proc.stdout is not None
        clean = " ".join(instr.replace("\t", " ").splitlines()).strip()
        self.proc.stdin.write(f"{ip}\t{op}\t{clean}\n")
        self.proc.stdin.flush()
        parts = self.proc.stdout.readline().strip().split()
        if not parts or parts[0] != "OK":
            raise RuntimeError(f"Daemon error: {parts}")
        gh, gw, vc, embd = np.fromfile(op, dtype=np.int32, count=4)
        buf = np.fromfile(op, dtype=np.float32, offset=16)
        actor_h = buf[:embd]
        vis_h = buf[embd : embd + vc * embd].reshape(vc, embd)
        t_ptr = time.perf_counter()
        if int(vc) != int(gh) * int(gw):
            raise ValueError(f'Non-rectangular vision grid: vc={vc} != {gh}*{gw}')
        logits = self.head(actor_h, vis_h)
        probs = softmax_1d(logits).reshape(int(gh), int(gw))
        ptr_ms = (time.perf_counter() - t_ptr) * 1000.0
        return probs, float(parts[5]), ptr_ms

    def predict(
        self,
        img: Image.Image,
        instr: str,
        tmp: Path,
        roi_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[PointerResult, float, float, float]:
        if roi_box is not None:
            ms1, ptr1 = 0.0, 0.0
            crop = roi_box
        else:
            s1, _ = prepare_zoomclick_stage(img, stage=1, cfg=ZCFG)
            p1, ms1, ptr1 = self._infer_stage(s1, instr, tmp)
            crop = stage2_crop_box(img.size, soft_argmax_2d(p1), cfg=ZCFG)
        s2, _ = prepare_zoomclick_stage(img, stage=2, crop_box=crop, cfg=ZCFG)
        p2, ms2, ptr2 = self._infer_stage(s2, instr, tmp)
        mode, hx, uta, uie, ucd, ut, ab = self.ctrl.decide(p2)
        if roi_box is not None and (ab or mode == EngineMode.REFLECT_COT):
            s1, _ = prepare_zoomclick_stage(img, stage=1, cfg=ZCFG)
            p1, ms1, ptr1 = self._infer_stage(s1, instr, tmp)
            crop = stage2_crop_box(img.size, soft_argmax_2d(p1), cfg=ZCFG)
            s2, _ = prepare_zoomclick_stage(img, stage=2, crop_box=crop, cfg=ZCFG)
            p2, ms2_fb, ptr2_fb = self._infer_stage(s2, instr, tmp)
            ms2 += ms2_fb
            ptr2 += ptr2_fb
            mode, hx, uta, uie, ucd, ut, ab = self.ctrl.decide(p2)
        nx, ny = project_crop_point(soft_argmax_2d(p2), crop, img.size)
        res = PointerResult(nx, ny, 2, mode, hx, uta, uie, ucd, ut, ab, crop)
        return res, ms1, ms2, ptr1 + ptr2

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
        self.proc.wait(timeout=10)


def mock_predict(
    img: Image.Image,
    bbox: Dict[str, float],
    idx: int,
) -> Tuple[PointerResult, float, float, float]:
    cx, cy = bbox["x"] + bbox["width"] / 2.0, bbox["y"] + bbox["height"] / 2.0
    jx, jy = ((idx % 3) - 1) * 1.5, (((idx + 1) % 3) - 1) * 1.5
    nx, ny = (cx + jx) / W * 1000.0, (cy + jy) / H * 1000.0
    crop = stage2_crop_box(img.size, (nx / 1000.0, ny / 1000.0), cfg=ZCFG)
    return PointerResult(nx, ny, 2, EngineMode.FAST_POINTER, 0.1, 0.02, 0.02, 0.0, 0.04, False, crop), 12.0, 10.0, 0.3


def _find_chromium() -> Optional[str]:
    for cand in ("chromium", "chromium-browser", "google-chrome"):
        hit = shutil.which(cand)
        if hit:
            return hit
    return None


def run(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "gui_owl_chromium_workflow.mp4"
    stats_path = out_dir / "chromium_workflow_stats.json"

    srv = workflow_apps.serve(port=args.port)
    daemon = None if args.mock_daemon else DaemonClient(args.daemon, args.model, args.mmproj, args.head)
    gate = FrameDeltaGate()
    hud = video_hud.VideoHUDRecorder(str(video_path))
    records: List[Dict[str, Any]] = []
    skip_probe: List[Dict[str, Any]] = []
    total_steps = sum(len(v) for v in workflow_apps.ORACLE.values())

    with tempfile.TemporaryDirectory() as td, sync_playwright() as p:
        tmp = Path(td)
        launch_kw: Dict[str, Any] = {"args": ["--no-sandbox", "--disable-dev-shm-usage"]}
        sys_chrome = _find_chromium()
        if sys_chrome and not os.environ.get("PLAYWRIGHT_USE_BUNDLED"):
            launch_kw["executable_path"] = sys_chrome
        browser = p.chromium.launch(**launch_kw)
        page = browser.new_page(viewport={"width": W, "height": H})

        step_idx = 0
        hits_so_far = 0
        dom_so_far = 0
        for app, steps in workflow_apps.ORACLE.items():
            try:
                page.goto(f"http://127.0.0.1:{args.port}/{app}", wait_until="domcontentloaded")
            except Exception:
                page.close()
                page = browser.new_page(viewport={"width": W, "height": H})
                page.set_content(workflow_apps.ROUTES[f"/{app}"], wait_until="domcontentloaded")
            for instr, act, text, sel, check_js in steps:
                before_img = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
                bbox = page.locator(sel).bounding_box()
                assert bbox is not None, f"Missing bbox: {app} {sel}"
                t0 = time.perf_counter()
                dec = gate.evaluate(before_img, instr)
                if dec.action == "skip" and dec.cached_result is not None:
                    res, ms1, ms2, ptr_ms = dec.cached_result, 0.0, 0.0, 0.0
                elif daemon is None:
                    res, ms1, ms2, ptr_ms = mock_predict(before_img, bbox, step_idx)
                else:
                    roi = dec.roi_box if dec.action == "roi" else None
                    res, ms1, ms2, ptr_ms = daemon.predict(before_img, instr, tmp, roi_box=roi)
                gate.commit(before_img, instr, res)
                wall_ms = (time.perf_counter() - t0) * 1000.0

                px, py = res.x_norm1000 * W / 1000.0, res.y_norm1000 * H / 1000.0
                cx, cy = bbox["x"] + bbox["width"] / 2.0, bbox["y"] + bbox["height"] / 2.0
                hit = (
                    bbox["x"] <= px <= bbox["x"] + bbox["width"]
                    and bbox["y"] <= py <= bbox["y"] + bbox["height"]
                )
                page.mouse.click(px, py)
                if act == "type" and text is not None:
                    page.keyboard.press("Control+a")
                    page.keyboard.type(text)
                dom_ok = bool(page.evaluate(check_js))
                after_img = Image.open(io.BytesIO(page.screenshot())).convert("RGB")

                step_idx += 1
                hits_so_far += int(hit)
                dom_so_far += int(dom_ok)

                rec = {
                    "app": app,
                    "k": step_idx,
                    "n": total_steps,
                    "instruction": instr,
                    "delta_gate": dec.action.upper(),
                    "click_hit": bool(hit),
                    "dom_pass": bool(dom_ok),
                    "pred_xy": [round(px, 1), round(py, 1)],
                    "gt_xy": [round(cx, 1), round(cy, 1)],
                    "gt_bbox": [
                        round(bbox["x"], 1),
                        round(bbox["y"], 1),
                        round(bbox["x"] + bbox["width"], 1),
                        round(bbox["y"] + bbox["height"], 1),
                    ],
                    "crop_box": list(res.crop_box) if res.crop_box else None,
                    "pixel_error_px": round(math.hypot(px - cx, py - cy), 2),
                    "stage1_ms": round(ms1, 2),
                    "stage2_ms": round(ms2, 2),
                    "pointer_head_ms": round(ptr_ms, 3),
                    "total_step_ms": round(wall_ms, 2),
                    "click_acc_pct": round(100.0 * hits_so_far / step_idx, 1),
                    "dom_pass_pct": round(100.0 * dom_so_far / step_idx, 1),
                }
                records.append(rec)
                hud.record_step(before_img, rec, after_img=after_img)

                if step_idx == 1:
                    probe_gate = FrameDeltaGate()
                    probe_gate.commit(before_img, instr, res)
                    for q in range(4):
                        tq = time.perf_counter()
                        dq = probe_gate.evaluate(before_img, instr)
                        skip_probe.append(
                            {"q": q, "action": dq.action, "wall_ms": round((time.perf_counter() - tq) * 1000.0, 3)}
                        )
        browser.close()

    if daemon is not None:
        daemon.close()
    srv.shutdown()

    stats = video_hud.compute_workflow_stats(records, delta_metrics=vars(gate.metrics))
    stats["mode"] = "mock" if args.mock_daemon else "real"
    stats["gate_skip_probe"] = skip_probe
    stats["records"] = records
    hud.finish(stats)

    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "records"}, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--mock-daemon", action="store_true")
    ap.add_argument("--daemon", default=os.environ.get("DAEMON_BIN", "./gui-owl-eval-daemon"))
    ap.add_argument("--model", default=os.environ.get("MODEL_GGUF", ""))
    ap.add_argument("--mmproj", default=os.environ.get("MMPROJ_GGUF", ""))
    ap.add_argument("--head", default=os.environ.get("POINTER_NPZ", ""))
    ap.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/tmp/chromium_eval"))
    run(ap.parse_args())


if __name__ == "__main__":
    main()
