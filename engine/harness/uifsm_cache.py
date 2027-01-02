"""Conflict-Gated L0 UI-FSM with PATCHBELL Gaussian visual guard & Unified Action Gate."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Literal

import numpy as np

GateVerdict = Literal["ALLOW", "CONFIRM_REQUIRED", "BLOCK"]

_IRREVERSIBLE_RE = re.compile(
    r"\b(delete|remove|drop|erase|wipe|format|purchase|buy|checkout|pay|transfer|wire|send_email|submit_order|rm\s+-rf)\b",
    re.IGNORECASE,
)


def extract_patch_descriptor(frame: np.ndarray) -> np.ndarray:
    """Fast (<0.5ms) 16-dim normalized spatial luminance descriptor (4x4 grid means)."""
    if not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3) or frame.size == 0:
        raise ValueError("frame must be a non-empty 2D or 3D numpy array.")
    gray = frame.astype(np.float32) if frame.ndim == 2 else frame[:, :, :3].mean(axis=2, dtype=np.float32)
    h, w = gray.shape
    ys = np.linspace(0, h, 5, dtype=np.intp)
    xs = np.linspace(0, w, 5, dtype=np.intp)
    vec = np.empty(16, dtype=np.float32)
    idx = 0
    for r in range(4):
        y0, y1 = ys[r], max(ys[r] + 1, ys[r + 1])
        for c in range(4):
            x0, x1 = xs[c], max(xs[c] + 1, xs[c + 1])
            vec[idx] = float(gray[y0:y1, x0:x1].mean()) / 255.0
            idx += 1
    return vec


class PatchbellGaussianGuard:
    """Training-free diagonal-Mahalanobis visual verifier (inspired by PATCHBELL / arXiv:2603.21786)."""

    def __init__(self, eps: float = 1e-3) -> None:
        self.eps = eps

    def distance(self, vec: np.ndarray, mean: np.ndarray, var: np.ndarray) -> float:
        diff = vec.astype(np.float32) - mean.astype(np.float32)
        denom = np.maximum(var.astype(np.float32), self.eps)
        return float(math.sqrt(float(np.mean((diff * diff) / denom))))

    def is_in_distribution(
        self,
        frame: np.ndarray,
        mean: np.ndarray,
        var: np.ndarray,
        *,
        threshold: float = 3.5,
    ) -> bool:
        vec = extract_patch_descriptor(frame)
        return self.distance(vec, mean, var) <= threshold


@dataclass(slots=True)
class UIFSMTransition:
    """Verified L0 state-to-action transition with Gaussian visual fingerprint."""

    app_id: str
    domain: str
    ui_hash: str
    goal_key: str
    action: dict[str, Any]
    verified_count: int
    mean_vec: list[float]
    m2_vec: list[float]
    last_verified_ts: float

    def variance(self) -> np.ndarray:
        if self.verified_count < 2:
            return np.full(16, 0.01, dtype=np.float32)
        return np.array(self.m2_vec, dtype=np.float32) / float(self.verified_count - 1)


class ConflictGatedUIFSM:
    """Sub-millisecond L0 deterministic skill cache with conflict invalidation & visual guard."""

    def __init__(self, *, visual_threshold: float = 3.5) -> None:
        self.visual_threshold = visual_threshold
        self._guard = PatchbellGaussianGuard()
        self._table: dict[str, UIFSMTransition] = {}
        self._conflicted_keys: set[str] = set()
        self.hits: int = 0
        self.visual_rejects: int = 0

    @staticmethod
    def _key(app_id: str, domain: str, ui_hash: str, goal_key: str) -> str:
        return f"{app_id}|{domain}|{ui_hash}|{goal_key.strip().lower()}"

    def record_verified(
        self,
        app_id: str,
        domain: str,
        ui_hash: str,
        goal_key: str,
        action: Mapping[str, Any],
        frame: np.ndarray,
    ) -> None:
        """Record or update a verified L0 transition using Welford online mean/variance."""
        k = self._key(app_id, domain, ui_hash, goal_key)
        if k in self._conflicted_keys:
            return
        vec = extract_patch_descriptor(frame)
        now = time.time()
        existing = self._table.get(k)
        if existing is None:
            self._table[k] = UIFSMTransition(
                app_id=app_id,
                domain=domain,
                ui_hash=ui_hash,
                goal_key=goal_key.strip().lower(),
                action=dict(action),
                verified_count=1,
                mean_vec=vec.tolist(),
                m2_vec=[0.0] * 16,
                last_verified_ts=now,
            )
            return
        if existing.action != dict(action):
            # Conflicting action for the exact same state+goal -> fail-closed invalidate!
            self.invalidate_on_conflict(app_id, domain, ui_hash, goal_key)
            return
        n = existing.verified_count + 1
        mean = np.array(existing.mean_vec, dtype=np.float32)
        m2 = np.array(existing.m2_vec, dtype=np.float32)
        delta = vec - mean
        mean = mean + delta / float(n)
        delta2 = vec - mean
        m2 = m2 + delta * delta2
        existing.verified_count = n
        existing.mean_vec = mean.tolist()
        existing.m2_vec = m2.tolist()
        existing.last_verified_ts = now

    def invalidate_on_conflict(self, app_id: str, domain: str, ui_hash: str, goal_key: str) -> None:
        k = self._key(app_id, domain, ui_hash, goal_key)
        self._table.pop(k, None)
        self._conflicted_keys.add(k)

    def lookup(
        self,
        app_id: str,
        domain: str,
        ui_hash: str,
        goal_key: str,
        frame: np.ndarray,
    ) -> dict[str, Any] | None:
        """Return cached action in <1ms only when exact state + Gaussian visual guard pass."""
        k = self._key(app_id, domain, ui_hash, goal_key)
        if k in self._conflicted_keys:
            return None
        tr = self._table.get(k)
        if tr is None:
            return None
        mean = np.array(tr.mean_vec, dtype=np.float32)
        var = tr.variance()
        if not self._guard.is_in_distribution(frame, mean, var, threshold=self.visual_threshold):
            self.visual_rejects += 1
            return None
        self.hits += 1
        return dict(tr.action)

    def save(self, path: str | Path) -> None:
        payload = {
            "visual_threshold": self.visual_threshold,
            "conflicted_keys": sorted(self._conflicted_keys),
            "transitions": {k: asdict(v) for k, v in self._table.items()},
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ConflictGatedUIFSM:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        fsm = cls(visual_threshold=float(raw.get("visual_threshold", 3.5)))
        fsm._conflicted_keys = set(raw.get("conflicted_keys", []))
        for k, v in raw.get("transitions", {}).items():
            fsm._table[k] = UIFSMTransition(**v)
        return fsm


@dataclass(frozen=True, slots=True)
class ActionGateDecision:
    verdict: GateVerdict
    reason: str


class UnifiedActionGate:
    """Fail-closed execution gate separating loop planning from irreversible side effects (Multivac-RSI)."""

    def __init__(self, confirm_fn: Callable[[Mapping[str, Any], str], bool] | None = None) -> None:
        self.confirm_fn = confirm_fn

    def evaluate(self, action: Mapping[str, Any]) -> ActionGateDecision:
        blob = json.dumps(dict(action), sort_keys=True)
        match = _IRREVERSIBLE_RE.search(blob)
        if not match:
            return ActionGateDecision("ALLOW", "safe_action")
        reason = f"irreversible_verb:{match.group(1).lower()}"
        if self.confirm_fn is not None and bool(self.confirm_fn(action, reason)):
            return ActionGateDecision("ALLOW", f"user_confirmed:{reason}")
        return ActionGateDecision("BLOCK", reason)
