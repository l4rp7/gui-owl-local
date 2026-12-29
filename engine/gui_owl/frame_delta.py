"""Pure-NumPy tile-level frame-delta streaming gate for GUI-Owl (zero PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
from PIL import Image

from .pointer_head import PointerResult

Box = Tuple[int, int, int, int]
DeltaAction = Literal["skip", "roi", "full"]


@dataclass(frozen=True)
class FrameDeltaConfig:
    probe_size: Tuple[int, int] = (160, 90)
    tile_grid: Tuple[int, int] = (16, 9)
    tile_sad_threshold: float = 3.0
    full_refresh_ratio: float = 0.35
    roi_pad_px: int = 24
    min_roi_px: int = 256


@dataclass(frozen=True)
class DeltaDecision:
    action: DeltaAction
    changed_ratio: float
    mean_sad: float
    roi_box: Optional[Box] = None
    cached_result: Optional[PointerResult] = None


@dataclass
class DeltaMetrics:
    total_frames: int = 0
    skip_hits: int = 0
    roi_hits: int = 0
    full_runs: int = 0
    last_changed_ratio: float = 0.0
    last_mean_sad: float = 0.0


class FrameDeltaGate:
    """Computes tile-level SAD deltas to skip unchanged frames or zoom into dirty ROIs."""

    def __init__(self, cfg: FrameDeltaConfig = FrameDeltaConfig()) -> None:
        self.cfg = cfg
        self.metrics = DeltaMetrics()
        self._prev_frame: Optional[np.ndarray] = None
        self._prev_size: Optional[Tuple[int, int]] = None
        self._prev_prompt: Optional[str] = None
        self._cached_result: Optional[PointerResult] = None

    def _to_probe(self, image: Image.Image) -> np.ndarray:
        gray = image.convert("L").resize(self.cfg.probe_size, Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32)

    def _tile_diff(self, cur: np.ndarray, prev: np.ndarray) -> Tuple[np.ndarray, float]:
        pw, ph = self.cfg.probe_size
        gw, gh = self.cfg.tile_grid
        diff = np.abs(cur - prev)
        tiles = diff.reshape(gh, ph // gh, gw, pw // gw).mean(axis=(1, 3))
        return tiles, float(diff.mean())

    def _dirty_box(self, dirty_mask: np.ndarray, full_size: Tuple[int, int]) -> Box:
        ys, xs = np.nonzero(dirty_mask)
        gw, gh = self.cfg.tile_grid
        fw, fh = full_size
        sx, sy = fw / gw, fh / gh
        pad = self.cfg.roi_pad_px
        l = max(0, int(np.floor(xs.min() * sx)) - pad)
        t = max(0, int(np.floor(ys.min() * sy)) - pad)
        r = min(fw, int(np.ceil((xs.max() + 1) * sx)) + pad)
        b = min(fh, int(np.ceil((ys.max() + 1) * sy)) + pad)
        min_px = min(self.cfg.min_roi_px, fw, fh)
        if r - l < min_px:
            cx = (l + r) // 2
            l = max(0, min(fw - min_px, cx - min_px // 2))
            r = l + min_px
        if b - t < min_px:
            cy = (t + b) // 2
            t = max(0, min(fh - min_px, cy - min_px // 2))
            b = t + min_px
        return (l, t, r, b)

    def evaluate(self, image: Image.Image, prompt: str) -> DeltaDecision:
        self.metrics.total_frames += 1
        cur = self._to_probe(image)
        if (
            self._prev_frame is None
            or self._prev_size != image.size
            or self._prev_prompt != prompt
            or self._cached_result is None
        ):
            self.metrics.full_runs += 1
            self.metrics.last_changed_ratio = 1.0
            self.metrics.last_mean_sad = 0.0
            return DeltaDecision(action="full", changed_ratio=1.0, mean_sad=0.0)

        tiles, mean_sad = self._tile_diff(cur, self._prev_frame)
        dirty = tiles >= self.cfg.tile_sad_threshold
        ratio = float(dirty.mean())
        self.metrics.last_changed_ratio = ratio
        self.metrics.last_mean_sad = mean_sad

        if not dirty.any():
            self.metrics.skip_hits += 1
            return DeltaDecision("skip", ratio, mean_sad, cached_result=self._cached_result)
        if ratio <= self.cfg.full_refresh_ratio:
            self.metrics.roi_hits += 1
            return DeltaDecision("roi", ratio, mean_sad, roi_box=self._dirty_box(dirty, image.size))
        self.metrics.full_runs += 1
        return DeltaDecision("full", ratio, mean_sad)

    def commit(self, image: Image.Image, prompt: str, result: PointerResult) -> None:
        self._prev_frame = self._to_probe(image)
        self._prev_size = image.size
        self._prev_prompt = prompt
        self._cached_result = result

    def stats(self) -> dict:
        total = max(1, self.metrics.total_frames)
        return {
            "enabled": True,
            "total_frames": self.metrics.total_frames,
            "skip_hits": self.metrics.skip_hits,
            "roi_hits": self.metrics.roi_hits,
            "full_runs": self.metrics.full_runs,
            "skip_rate": round(self.metrics.skip_hits / total, 4),
            "last_changed_ratio": round(self.metrics.last_changed_ratio, 4),
            "last_mean_sad": round(self.metrics.last_mean_sad, 4),
        }
