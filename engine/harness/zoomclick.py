"""Two-stage coarse-to-fine ZoomClick GUI grounding engine."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

PredictFn = Callable[[np.ndarray, str], tuple[float, float, float]]
FrameProvider = Callable[[], np.ndarray | None]
ExecuteClickFn = Callable[[str, int, int, str], Any]


@dataclass(frozen=True, slots=True)
class ZoomClickResult:
    """Result of a coarse-to-fine ZoomClick grounding pass."""

    x: int
    y: int
    confidence: float
    stage1_xy: tuple[int, int]
    crop_rect: tuple[int, int, int, int]
    stage1_ms: float
    stage2_ms: float
    total_ms: float
    used_stage2: bool


def compute_zoom_crop(
    frame_w: int,
    frame_h: int,
    cx: int,
    cy: int,
    crop_fraction: float = 0.40,
) -> tuple[int, int, int, int]:
    """Return edge-shifted (x1, y1, x2, y2) crop centered on (cx, cy)."""
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError("Frame dimensions must be positive.")
    if not (math.isfinite(crop_fraction) and 0.0 < crop_fraction <= 1.0):
        raise ValueError("crop_fraction must be finite and in (0.0, 1.0].")
    crop_w = min(frame_w, max(1, round(frame_w * crop_fraction)))
    crop_h = min(frame_h, max(1, round(frame_h * crop_fraction)))
    x1 = max(0, min(cx - crop_w // 2, frame_w - crop_w))
    y1 = max(0, min(cy - crop_h // 2, frame_h - crop_h))
    return (x1, y1, x1 + crop_w, y1 + crop_h)


def _to_rgb(frame: np.ndarray) -> np.ndarray:
    """Validate 2D/3D non-empty numeric array and return 3-channel RGB."""
    if not isinstance(frame, np.ndarray):
        raise TypeError("frame must be a numpy.ndarray.")
    if not np.issubdtype(frame.dtype, np.number):
        raise TypeError(f"frame must have numeric dtype, got {frame.dtype}.")
    if frame.ndim not in (2, 3) or frame.size == 0 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError(f"Expected non-empty 2D/3D frame, got {frame.shape}.")
    if frame.ndim == 2:
        return np.repeat(frame[:, :, None], 3, axis=2)
    ch = frame.shape[2]
    if ch == 3:
        return frame
    if ch == 4:
        return frame[:, :, :3]
    if ch == 1:
        return np.repeat(frame, 3, axis=2)
    raise ValueError(f"Expected 1, 3, or 4 channels, got {ch}.")


def _downscale_fit(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    """Aspect-preserving downscale via rounded NumPy indexing (zero top-left truncation bias)."""
    h, w = img.shape[:2]
    if w <= max_w and h <= max_h:
        return img
    scale = min(max_w / w, max_h / h)
    nw = max(1, min(max_w, round(w * scale)))
    nh = max(1, min(max_h, round(h * scale)))
    ys = np.rint(np.linspace(0, h - 1, nh)).astype(np.intp)
    xs = np.rint(np.linspace(0, w - 1, nw)).astype(np.intp)
    return img[np.ix_(ys, xs)]


def _validate_prediction(nx: float, ny: float, raw_c: float) -> tuple[float, float, float]:
    fx, fy, fc = float(nx), float(ny), float(raw_c)
    if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fc)):
        raise ValueError(f"predict_fn returned non-finite values: ({nx}, {ny}, {raw_c})")
    return fx, fy, min(1.0, max(0.0, fc))


def _norm_to_px(nx: float, ny: float, w: int, h: int) -> tuple[int, int]:
    cx = min(1.0, max(0.0, nx))
    cy = min(1.0, max(0.0, ny))
    px = round(cx * (w - 1)) if w > 1 else 0
    py = round(cy * (h - 1)) if h > 1 else 0
    return (max(0, min(w - 1, px)), max(0, min(h - 1, py)))


class ZoomClickGrounder:
    """Two-stage coarse-to-fine coordinate grounder for GUI agents."""

    def __init__(
        self,
        predict_fn: PredictFn,
        crop_fraction: float = 0.40,
        stage1_max_w: int = 960,
        stage1_max_h: int = 512,
        stage2_max_size: int = 512,
        max_latency_samples: int = 1024,
    ) -> None:
        if not (math.isfinite(crop_fraction) and 0.0 < crop_fraction <= 1.0):
            raise ValueError("crop_fraction must be finite and in (0.0, 1.0].")
        if min(stage1_max_w, stage1_max_h, stage2_max_size) <= 0:
            raise ValueError("Max dimensions must be positive.")
        self._predict_fn = predict_fn
        self._crop_fraction = crop_fraction
        self._s1_w = stage1_max_w
        self._s1_h = stage1_max_h
        self._s2_max = stage2_max_size
        self._latencies_ms: deque[float] = deque(maxlen=max(1, max_latency_samples))
        self._call_count: int = 0

    @property
    def calls(self) -> int:
        return self._call_count

    @property
    def p50_ms(self) -> float:
        return float(np.median(list(self._latencies_ms))) if self._latencies_ms else 0.0

    def _record_latency(self, ms: float) -> None:
        self._call_count += 1
        self._latencies_ms.append(ms)

    def ground(
        self,
        frame: np.ndarray,
        instruction: str,
        skip_stage2_conf: float = 0.98,
    ) -> ZoomClickResult:
        """Run Stage 1 global grounding and optional Stage 2 zoom crop."""
        if not (math.isfinite(skip_stage2_conf) and 0.0 < skip_stage2_conf <= 1.0):
            raise ValueError("skip_stage2_conf must be finite and in (0.0, 1.0].")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a non-empty string.")

        t0 = time.perf_counter()
        rgb = _to_rgb(frame)
        fh, fw = rgb.shape[:2]

        s1_img = _downscale_fit(rgb, self._s1_w, self._s1_h)
        nx1, ny1, conf1 = _validate_prediction(*self._predict_fn(s1_img, instruction))
        x1_px, y1_px = _norm_to_px(nx1, ny1, fw, fh)
        t1 = time.perf_counter()
        s1_ms = (t1 - t0) * 1000.0

        if conf1 >= skip_stage2_conf:
            self._record_latency(s1_ms)
            return ZoomClickResult(
                x=x1_px, y=y1_px, confidence=conf1, stage1_xy=(x1_px, y1_px),
                crop_rect=(0, 0, fw, fh), stage1_ms=s1_ms, stage2_ms=0.0,
                total_ms=s1_ms, used_stage2=False,
            )

        rect = compute_zoom_crop(fw, fh, x1_px, y1_px, self._crop_fraction)
        cx1, cy1, cx2, cy2 = rect
        s2_img = _downscale_fit(rgb[cy1:cy2, cx1:cx2], self._s2_max, self._s2_max)
        nx2, ny2, conf2 = _validate_prediction(*self._predict_fn(s2_img, instruction))
        dx, dy = _norm_to_px(nx2, ny2, cx2 - cx1, cy2 - cy1)
        px = max(0, min(fw - 1, cx1 + dx))
        py = max(0, min(fh - 1, cy1 + dy))
        t2 = time.perf_counter()
        s2_ms, total_ms = (t2 - t1) * 1000.0, (t2 - t0) * 1000.0
        self._record_latency(total_ms)

        # Prevent lower-confidence Stage-2 regression.
        if conf2 < conf1:
            return ZoomClickResult(
                x=x1_px, y=y1_px, confidence=conf1, stage1_xy=(x1_px, y1_px),
                crop_rect=rect, stage1_ms=s1_ms, stage2_ms=s2_ms,
                total_ms=total_ms, used_stage2=True,
            )

        return ZoomClickResult(
            x=px, y=py, confidence=conf2, stage1_xy=(x1_px, y1_px),
            crop_rect=rect, stage1_ms=s1_ms, stage2_ms=s2_ms,
            total_ms=total_ms, used_stage2=True,
        )

    def make_gui_callback(
        self,
        frame_provider: FrameProvider,
        execute_click_fn: ExecuteClickFn | None = None,
    ) -> Callable[[str, str, str], dict[str, Any]]:
        """Return `(action, target, text) -> dict` for ToolRegistry.gui_fn."""

        def _callback(action: str, target: str, text: str = "") -> dict[str, Any]:
            if not isinstance(target, str) or not target.strip():
                return {"ok": False, "error": "target must be a non-empty string."}
            try:
                frame = frame_provider()
                if frame is None:
                    return {"ok": False, "error": "No frame available from frame_provider."}
                res = self.ground(frame, target)
            except (TypeError, ValueError) as exc:
                return {"ok": False, "error": str(exc)}

            out: dict[str, Any] = {
                "ok": True, "action": action, "target": target, "text": text,
                "x": res.x, "y": res.y, "confidence": res.confidence,
                "used_stage2": res.used_stage2, "stage1_xy": res.stage1_xy,
                "crop_rect": res.crop_rect, "total_ms": res.total_ms,
            }
            if execute_click_fn is not None:
                out["execution"] = execute_click_fn(action, res.x, res.y, text)
            return out

        return _callback
