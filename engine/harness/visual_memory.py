"""v1.1 Rolling Visual Memory (3-image cap + zero-LLM folding + raw archive) & Eidolon Proactive KV Warmer."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import threading
import time
from typing import Any

import numpy as np

from .state_gate import Frame


@dataclass(frozen=True, slots=True)
class VisualTurnRecord:
    """Compact symbolic record for a visual turn (kept in prompt after raw pixels are folded)."""

    step_idx: int
    action_summary: str
    ocr_summary: str
    pixel_diff_mean: float
    is_silent_tick: bool
    frame_sha256: str
    frame_shape: tuple[int, ...]
    has_raw_frame: bool = True

    def to_folded_text(self) -> str:
        """Render a zero-LLM folded symbolic line for prompt history."""
        parts = [f"[Step {self.step_idx}]", f"act={self.action_summary}"]
        if self.pixel_diff_mean >= 0.0:
            parts.append(f"diff={self.pixel_diff_mean:.2f}")
        if self.ocr_summary:
            parts.append(f"ocr={self.ocr_summary[:160]}")
        return " | ".join(parts)


@dataclass(frozen=True, slots=True)
class RecallResult:
    """Result of an on-demand raw visual archive recall (strictly bounded to <= max_active_images)."""

    records: tuple[VisualTurnRecord, ...]
    frames: tuple[Frame, ...]
    truncated: bool


@dataclass(frozen=True, slots=True)
class MemoryStepResult:
    """Outcome of recording one step into RollingVisualMemory."""

    accepted: bool
    filtered_silent: bool
    evicted_step_idx: int | None
    active_image_count: int
    aspect_ratio_warning: str | None


@dataclass
class VisualMemoryMetrics:
    total_frames_seen: int = 0
    silent_ticks_filtered: int = 0
    frames_folded: int = 0
    recall_calls: int = 0
    aspect_ratio_warnings: int = 0
    tokens_per_image: int = 1200

    @property
    def estimated_image_tokens_saved(self) -> int:
        return (self.frames_folded + self.silent_ticks_filtered) * self.tokens_per_image


def _frame_digest(frame: Frame) -> str:
    """Fast deterministic digest on strided frame bytes."""
    sample = np.ascontiguousarray(frame[::8, ::8]).tobytes()
    return hashlib.blake2b(sample, digest_size=8).hexdigest()


def check_aspect_ratio(frame: Frame, *, min_ratio: float = 1.2, max_ratio: float = 1.95) -> str | None:
    """Warn on non-16:9 ultrawide/extreme frames (Skydive-Neo §9: 21:9 drops [0,1000] VLMs by -17.3 pp)."""
    if frame.ndim < 2 or frame.shape[0] == 0:
        return "invalid_frame_shape"
    h, w = int(frame.shape[0]), int(frame.shape[1])
    ratio = w / float(h)
    if ratio > max_ratio:
        return f"ultrawide_aspect_ratio:{w}x{h} ({ratio:.2f}:1 > {max_ratio:.2f}:1); prefer 16:9 viewport"
    if ratio < min_ratio:
        return f"narrow_aspect_ratio:{w}x{h} ({ratio:.2f}:1 < {min_ratio:.2f}:1); prefer 16:9 viewport"
    return None


class VisualArchive:
    """Bounded in-memory raw frame archive supporting on-demand recall_history()."""

    def __init__(self, max_archived_frames: int = 64) -> None:
        if max_archived_frames < 1:
            raise ValueError("max_archived_frames must be >= 1")
        self.max_archived_frames = max_archived_frames
        self._order: deque[int] = deque()
        self._records: dict[int, VisualTurnRecord] = {}
        self._frames: dict[int, Frame] = {}

    def store(self, record: VisualTurnRecord, frame: Frame) -> None:
        step = record.step_idx
        if step not in self._records:
            self._order.append(step)
        self._records[step] = record
        self._frames[step] = frame
        while len(self._order) > self.max_archived_frames:
            oldest = self._order.popleft()
            self._records.pop(oldest, None)
            self._frames.pop(oldest, None)

    def __len__(self) -> int:
        return len(self._records)

    def get_frame(self, step_idx: int) -> Frame | None:
        return self._frames.get(step_idx)

    def recall_history(
        self,
        *,
        step_range: tuple[int, int] | None = None,
        query: str = "",
        max_frames: int = 3,
    ) -> RecallResult:
        """Retrieve up to max_frames archived raw frames by [start, end] range or keyword query."""
        limit = max(1, min(int(max_frames), 3))
        candidates: list[VisualTurnRecord] = []
        q = query.strip().lower()
        for step in self._order:
            rec = self._records[step]
            if step_range is not None:
                lo, hi = step_range
                if not (lo <= rec.step_idx <= hi):
                    continue
            if q:
                haystack = f"{rec.action_summary} {rec.ocr_summary}".lower()
                if q not in haystack:
                    continue
            candidates.append(rec)

        truncated = len(candidates) > limit
        selected = candidates[-limit:] if truncated else candidates
        frames = tuple(self._frames[r.step_idx] for r in selected if r.step_idx in self._frames)
        return RecallResult(records=tuple(selected), frames=frames, truncated=truncated)


class RollingVisualMemory:
    """Zero-LLM distant screenshot folder with GUI-Owl-1.5 3-image cap, silent-tick filter, and raw archive.

    Grounded in:
    - arXiv:2612.16433 (GUI-Owl-1.5 drops 49.1% -> 31.5% from 3 -> 5 screenshots; writes 'nothing relevant' 78% of time).
    - arXiv:2612.36607 (Skydive-Neo distant folding: initial anchor + latest window cuts context 48.2%).
    - arXiv:2612.35593v1 (MiniSkydive Design 3: silent-tick filtering + zero-LLM folding + recall_history).
    """

    def __init__(
        self,
        *,
        max_active_images: int = 3,
        keep_initial_anchor: bool = True,
        filter_silent_ticks: bool = True,
        max_folded_entries: int = 24,
        max_archived_frames: int = 64,
        tokens_per_image: int = 1200,
    ) -> None:
        if max_active_images < 1:
            raise ValueError("max_active_images must be >= 1")
        if max_folded_entries < 1:
            raise ValueError("max_folded_entries must be >= 1")
        self.max_active_images = max_active_images
        self.keep_initial_anchor = keep_initial_anchor
        self.filter_silent_ticks = filter_silent_ticks
        self.max_folded_entries = max_folded_entries
        self.archive = VisualArchive(max_archived_frames=max_archived_frames)
        self.metrics = VisualMemoryMetrics(tokens_per_image=tokens_per_image)

        self._anchor_record: VisualTurnRecord | None = None
        self._anchor_frame: Frame | None = None
        self._recent_records: list[VisualTurnRecord] = []
        self._recent_frames: list[Frame] = []
        self._folded_logs: list[str] = []

    def reset(self) -> None:
        self._anchor_record = None
        self._anchor_frame = None
        self._recent_records.clear()
        self._recent_frames.clear()
        self._folded_logs.clear()

    @property
    def initial_anchor_frame(self) -> Frame | None:
        return self._anchor_frame

    @property
    def active_frames(self) -> tuple[Frame, ...]:
        frames: list[Frame] = []
        if self._anchor_frame is not None:
            frames.append(self._anchor_frame)
        frames.extend(self._recent_frames)
        return tuple(frames)

    @property
    def active_records(self) -> tuple[VisualTurnRecord, ...]:
        recs: list[VisualTurnRecord] = []
        if self._anchor_record is not None:
            recs.append(self._anchor_record)
        recs.extend(self._recent_records)
        return tuple(recs)

    @property
    def folded_logs(self) -> tuple[str, ...]:
        return tuple(self._folded_logs)

    def record_step(
        self,
        step_idx: int,
        frame: Frame,
        *,
        action_summary: str = "observe",
        ocr_summary: str = "",
        pixel_diff_mean: float = 0.0,
        is_silent_tick: bool = False,
    ) -> MemoryStepResult:
        """Record a step, filtering silent ticks and folding distant screenshots past max_active_images."""
        self.metrics.total_frames_seen += 1
        aspect_warn = check_aspect_ratio(frame)
        if aspect_warn is not None:
            self.metrics.aspect_ratio_warnings += 1

        if self.filter_silent_ticks and is_silent_tick and self._anchor_record is not None:
            self.metrics.silent_ticks_filtered += 1
            return MemoryStepResult(
                accepted=False,
                filtered_silent=True,
                evicted_step_idx=None,
                active_image_count=len(self.active_frames),
                aspect_ratio_warning=aspect_warn,
            )

        rec = VisualTurnRecord(
            step_idx=step_idx,
            action_summary=action_summary.strip() or "observe",
            ocr_summary=ocr_summary.strip(),
            pixel_diff_mean=float(pixel_diff_mean),
            is_silent_tick=is_silent_tick,
            frame_sha256=_frame_digest(frame),
            frame_shape=tuple(int(d) for d in frame.shape),
            has_raw_frame=True,
        )
        self.archive.store(rec, frame)

        evicted_step_idx: int | None = None
        if self.keep_initial_anchor and self._anchor_record is None:
            self._anchor_record = rec
            self._anchor_frame = frame
            return MemoryStepResult(
                accepted=True,
                filtered_silent=False,
                evicted_step_idx=None,
                active_image_count=len(self.active_frames),
                aspect_ratio_warning=aspect_warn,
            )

        self._recent_records.append(rec)
        self._recent_frames.append(frame)

        max_recent = max(0, self.max_active_images - (1 if self._anchor_record is not None else 0))
        while len(self._recent_records) > max_recent:
            evicted = self._recent_records.pop(0)
            self._recent_frames.pop(0)
            evicted_step_idx = evicted.step_idx
            self.metrics.frames_folded += 1
            self._folded_logs.append(evicted.to_folded_text())
            if len(self._folded_logs) > self.max_folded_entries:
                self._folded_logs = self._folded_logs[-self.max_folded_entries :]

        return MemoryStepResult(
            accepted=True,
            filtered_silent=False,
            evicted_step_idx=evicted_step_idx,
            active_image_count=len(self.active_frames),
            aspect_ratio_warning=aspect_warn,
        )

    def recall_history(
        self,
        *,
        step_range: tuple[int, int] | None = None,
        query: str = "",
        max_frames: int | None = None,
    ) -> RecallResult:
        """On-demand raw visual recall bounded to <= max_active_images (MiniSkydive Design 3)."""
        self.metrics.recall_calls += 1
        cap = min(max_frames if max_frames is not None else self.max_active_images, self.max_active_images)
        return self.archive.recall_history(step_range=step_range, query=query, max_frames=cap)

    def active_prompt_history(self) -> list[str]:
        """Build compact prompt history: folded distant logs + active turn summaries."""
        lines: list[str] = []
        if self._folded_logs:
            lines.append("FOLDED_HISTORY:")
            lines.extend(self._folded_logs)
        for rec in self.active_records:
            tag = "ANCHOR" if (self._anchor_record is not None and rec.step_idx == self._anchor_record.step_idx) else "ACTIVE"
            lines.append(f"[{tag} Step {rec.step_idx}] act={rec.action_summary} | img={rec.frame_sha256}")
        return lines


WarmupFn = Callable[[dict[str, Any]], Any]


@dataclass
class KVWarmerMetrics:
    warmups_triggered: int = 0
    warmups_completed: int = 0
    warmups_failed: int = 0
    last_warmup_ms: float = 0.0
    evictions_covered: int = 0
    _latencies_ms: list[float] = field(default_factory=list, repr=False)


class ProactiveKVWarmer:
    """Eidolon §4.3 Proactive Shifted-History KV Warmer.

    When a sliding-window eviction shifts history token positions, fires a non-blocking
    1-token warmup request (`n_predict=1, cache_prompt=True`) during desktop settling so
    the next step prefills only the new screenshot instead of recomputing the shifted prefix.
    """

    def __init__(self, warmup_fn: WarmupFn, *, enabled: bool = True) -> None:
        self._warmup_fn = warmup_fn
        self.enabled = enabled
        self.metrics = KVWarmerMetrics()
        self._lock = threading.Lock()
        self._inflight: list[threading.Thread] = []

    def build_warmup_payload(self, shifted_prompt: str) -> dict[str, Any]:
        return {
            "prompt": shifted_prompt,
            "cache_prompt": True,
            "n_predict": 1,
            "temperature": 0.0,
            "stop": [],
        }

    def schedule_warmup(
        self,
        shifted_prompt: str,
        *,
        on_eviction: bool = True,
    ) -> bool:
        """Fire a non-blocking 1-token warmup request in a daemon thread."""
        if not self.enabled or not on_eviction or not shifted_prompt.strip():
            return False

        payload = self.build_warmup_payload(shifted_prompt)
        with self._lock:
            self.metrics.warmups_triggered += 1
            self.metrics.evictions_covered += 1

        def _worker() -> None:
            t0 = time.perf_counter()
            try:
                self._warmup_fn(payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self.metrics.warmups_completed += 1
                    self.metrics.last_warmup_ms = round(elapsed_ms, 3)
                    self.metrics._latencies_ms.append(elapsed_ms)
            except Exception:
                with self._lock:
                    self.metrics.warmups_failed += 1

        thread = threading.Thread(target=_worker, name="proactive-kv-warmup", daemon=True)
        with self._lock:
            self._inflight = [t for t in self._inflight if t.is_alive()]
            self._inflight.append(thread)
        thread.start()
        return True

    def wait_for_pending(self, timeout_s: float = 2.0) -> None:
        """Wait for any in-flight warmup threads (useful for tests and clean shutdown)."""
        with self._lock:
            threads = list(self._inflight)
        for t in threads:
            t.join(timeout=timeout_s)
