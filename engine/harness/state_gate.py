"""Fast pixel-diff, UI settle gate, and 2-strike stuck detector."""
from __future__ import annotations

import base64
import hashlib
import json
import struct
import time
import zlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

Rect = tuple[int, int, int, int]
Frame = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class PixelDiffResult:
    mean_abs_diff: float
    changed_tile_ratio: float
    frame_changed: bool
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class GateDecision:
    is_settled: bool
    frame_changed: bool
    ui_hash_changed: bool
    pixel_diff_ms: float
    ui_hash: str
    should_skip_vlm: bool


@dataclass(frozen=True, slots=True)
class VisualDeltaPacket:
    state_hash: str
    consecutive_strikes: int
    failed_bbox: Rect
    before_crop_b64: str
    after_crop_b64: str
    ocr_hint: str


class PixelDiffGate:
    """Strided NumPy pixel-diff gate with ignore rects and masked 8x8 tiles."""

    def __init__(
        self,
        stride: int = 8,
        grid_size: int = 8,
        mean_diff_threshold: float = 2.0,
        tile_diff_threshold: float = 4.0,
        changed_tile_ratio_threshold: float = 0.05,
        ignore_regions: Sequence[Rect] = (),
    ) -> None:
        if stride < 1 or grid_size < 1:
            raise ValueError("stride and grid_size must be >= 1")
        self.stride = stride
        self.grid_size = grid_size
        self.mean_diff_threshold = mean_diff_threshold
        self.tile_diff_threshold = tile_diff_threshold
        self.changed_tile_ratio_threshold = changed_tile_ratio_threshold
        self.ignore_regions: tuple[Rect, ...] = tuple(ignore_regions)

    def _mask(self, h: int, w: int) -> NDArray[np.bool_] | None:
        if not self.ignore_regions:
            return None
        mask = np.ones((h, w), dtype=np.bool_)
        s = self.stride
        for x1, y1, x2, y2 in self.ignore_regions:
            mask[max(0, y1 // s) : min(h, (y2 + s - 1) // s), max(0, x1 // s) : min(w, (x2 + s - 1) // s)] = False
        return mask

    def compare(self, prev_frame: Frame, curr_frame: Frame) -> PixelDiffResult:
        t0 = time.perf_counter()
        if prev_frame.ndim not in (2, 3) or curr_frame.ndim not in (2, 3):
            raise ValueError("Frames must be 2D grayscale or 3D RGB/RGBA arrays")
        if prev_frame.shape[:2] != curr_frame.shape[:2]:
            return PixelDiffResult(255.0, 1.0, True, (time.perf_counter() - t0) * 1000.0)
        s = self.stride
        p = prev_frame[::s, ::s, :3] if prev_frame.ndim == 3 else prev_frame[::s, ::s]
        c = curr_frame[::s, ::s, :3] if curr_frame.ndim == 3 else curr_frame[::s, ::s]
        if p.shape != c.shape:
            return PixelDiffResult(255.0, 1.0, True, (time.perf_counter() - t0) * 1000.0)
        diff = np.subtract(p, c, dtype=np.int16)
        np.abs(diff, out=diff)
        dmap = diff.mean(axis=2, dtype=np.float32) if diff.ndim == 3 else diff.astype(np.float32)
        h, w = dmap.shape
        mask = self._mask(h, w)
        if mask is not None:
            valid = int(mask.sum())
            if valid == 0:
                return PixelDiffResult(0.0, 0.0, False, (time.perf_counter() - t0) * 1000.0)
            dmap = np.where(mask, dmap, 0.0)
            mean_diff = float(dmap.sum() / valid)
        else:
            mean_diff = float(dmap.mean())
        g = self.grid_size
        th, tw = max(1, h // g), max(1, w // g)
        if h >= g and w >= g:
            tile_sums = dmap[: th * g, : tw * g].reshape(g, th, g, tw).sum(axis=(1, 3))
            if mask is not None:
                valid_tiles = mask[: th * g, : tw * g].reshape(g, th, g, tw).sum(axis=(1, 3))
                tmeans = np.where(valid_tiles > 0, tile_sums / np.maximum(valid_tiles, 1), 0.0)
                active_tiles = int((valid_tiles > 0).sum())
                ratio = float((tmeans >= self.tile_diff_threshold).sum() / max(active_tiles, 1))
            else:
                tmeans = tile_sums / float(th * tw)
                ratio = float((tmeans >= self.tile_diff_threshold).mean())
        else:
            ratio = 1.0 if mean_diff >= self.tile_diff_threshold else 0.0
        changed = mean_diff >= self.mean_diff_threshold or ratio >= self.changed_tile_ratio_threshold
        return PixelDiffResult(mean_diff, ratio, changed, (time.perf_counter() - t0) * 1000.0)


def compute_ui_state_hash(elements: Sequence[Mapping[str, Any]], grid: int = 4) -> str:
    """Hash {role, name, bbox} dicts rounded to a 4px grid."""
    items: list[tuple[str, str, tuple[int, int, int, int]]] = []
    for el in elements:
        raw = el.get("bbox", (0, 0, 0, 0))
        bbox = tuple(int(round(float(v) / grid) * grid) for v in raw) if len(raw) == 4 else (0, 0, 0, 0)
        items.append((str(el.get("role", "")), str(el.get("name", "")), bbox))  # type: ignore[arg-type]
    items.sort()
    payload = json.dumps(items, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.blake2b(payload, digest_size=8).hexdigest()


class UISettleGate:
    """Combines PixelDiffGate and UI-element hash to gate VLM calls."""

    def __init__(self, pixel_gate: PixelDiffGate | None = None, grid: int = 4) -> None:
        self.pixel_gate = pixel_gate or PixelDiffGate()
        self.grid = grid

    def evaluate(
        self,
        prev_frame: Frame,
        curr_frame: Frame,
        prev_elements: Sequence[Mapping[str, Any]],
        curr_elements: Sequence[Mapping[str, Any]],
        settle_elapsed_ms: float,
        min_settle_ms: float = 250.0,
    ) -> GateDecision:
        diff = self.pixel_gate.compare(prev_frame, curr_frame)
        ui_hash = compute_ui_state_hash(curr_elements, self.grid)
        ui_changed = ui_hash != compute_ui_state_hash(prev_elements, self.grid)
        settled = settle_elapsed_ms >= min_settle_ms and not diff.frame_changed
        should_skip_vlm = settled and not ui_changed
        return GateDecision(settled, diff.frame_changed, ui_changed, diff.elapsed_ms, ui_hash, should_skip_vlm)


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _encode_crop_b64(frame: Frame, bbox: Rect, pad: int = 16, max_side: int = 256) -> str:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    cx1, cy1, cx2, cy2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
    if cx2 <= cx1 or cy2 <= cy1:
        return ""
    crop = frame[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    if max(ch, cw) > max_side:
        step = max(2, (max(ch, cw) + max_side - 1) // max_side)
        crop = crop[::step, ::step]
    crop = np.ascontiguousarray(crop, dtype=np.uint8)
    if crop.ndim == 3 and crop.shape[2] == 3:
        ctype, row_bytes = 2, crop.reshape(crop.shape[0], -1)
    elif crop.ndim == 3 and crop.shape[2] == 4:
        ctype, row_bytes = 6, crop.reshape(crop.shape[0], -1)
    elif crop.ndim == 2:
        ctype, row_bytes = 0, crop
    else:
        return base64.b64encode(zlib.compress(crop.tobytes(), 6)).decode("ascii")
    raw = np.hstack((np.zeros((crop.shape[0], 1), dtype=np.uint8), row_bytes)).tobytes()
    ihdr = struct.pack("!IIBBBBB", crop.shape[1], crop.shape[0], 8, ctype, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


class StuckDetector:
    """2-strike post-action unchanged-hash detector emitting VisualDeltaPacket."""

    def __init__(self, strike_threshold: int = 2, crop_pad: int = 16) -> None:
        if strike_threshold < 1:
            raise ValueError("strike_threshold must be >= 1")
        self.strike_threshold = strike_threshold
        self.crop_pad = crop_pad
        self._last_hash: str | None = None
        self.consecutive_unchanged = 0

    def reset(self) -> None:
        self._last_hash = None
        self.consecutive_unchanged = 0

    def record(
        self,
        state_hash: str,
        prev_frame: Frame,
        curr_frame: Frame,
        failed_bbox: Rect,
        ocr_hint: str = "",
    ) -> VisualDeltaPacket | None:
        if self._last_hash is None:
            self._last_hash = state_hash
            self.consecutive_unchanged = 0
            return None
        if self._last_hash == state_hash:
            self.consecutive_unchanged += 1
        else:
            self._last_hash = state_hash
            self.consecutive_unchanged = 0
        if self.consecutive_unchanged < self.strike_threshold:
            return None
        return VisualDeltaPacket(
            state_hash,
            self.consecutive_unchanged,
            failed_bbox,
            _encode_crop_b64(prev_frame, failed_bbox, self.crop_pad),
            _encode_crop_b64(curr_frame, failed_bbox, self.crop_pad),
            ocr_hint,
        )
