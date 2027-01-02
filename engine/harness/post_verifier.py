"""v1.1 Act-First System 1 + Post-Action System 2 Visual Verifier with Symbolic Pre-Reason Gate."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import re
import time
from typing import Any

from .state_gate import Frame

_SYMBOLIC_APPS: tuple[str, ...] = (
    "calc",
    "excel",
    "sheets",
    "spreadsheet",
    "jupyter",
)

_SYMBOLIC_KEYWORDS: tuple[str, ...] = (
    "formula",
    "vlookup",
    "xlookup",
    "sumif",
    "countif",
    "pivot table",
    "spreadsheet",
    "excel",
    "equation",
    "calculate column",
    "refactor",
)

_FORMULA_PREFIX_RE = re.compile(r"=[A-Z]{2,}\(")


def requires_pre_reasoning(
    goal: str,
    *,
    app_id: str = "",
    domain: str = "",
    ui_elements: Sequence[Mapping[str, Any]] = (),
) -> tuple[bool, str]:
    """Force pre-action CoT on formula/spreadsheet tasks where post-reasoning underperforms."""
    app_l = f"{app_id} {domain}".lower()
    for pat in _SYMBOLIC_APPS:
        if pat in app_l:
            return (True, f"symbolic_app:{pat}")

    goal_l = goal.lower()
    for kw in _SYMBOLIC_KEYWORDS:
        if kw in goal_l:
            return (True, f"symbolic_goal:{kw}")

    if _FORMULA_PREFIX_RE.search(goal):
        return (True, "symbolic_goal:spreadsheet_formula")

    for el in ui_elements:
        name = str(el.get("name", "")).lower()
        if "formula bar" in name or "input line" in name or "name box" in name:
            return (True, "symbolic_ui:formula_bar")

    return (False, "")


@dataclass(frozen=True, slots=True)
class VerificationVerdict:
    """Structured JSON output from Post-Action System 2 verification."""

    completed: bool
    need_continue: bool
    error_detected: bool
    next_plan: str
    trigger_reason: str
    pixel_diff_pct: float
    verifier_ms: float


VerifyFn = Callable[
    [str, tuple[Frame, ...], float, Sequence[str], Mapping[str, Any]],
    Mapping[str, Any],
]


@dataclass
class PostVerifierMetrics:
    system1_fast_steps: int = 0
    pre_reason_gated_steps: int = 0
    system2_verifications: int = 0
    errors_detected: int = 0
    false_done_caught: int = 0
    _verifier_ms: list[float] = field(default_factory=list, repr=False)


class PostActionVerifier:
    """Act-First System 1 + Off-Critical-Path System 2 Post-Action Verifier."""

    def __init__(
        self,
        verify_fn: VerifyFn | None = None,
        *,
        burst_limit: int = 3,
        near_zero_diff_pct: float = 0.35,
    ) -> None:
        if burst_limit < 1:
            raise ValueError("burst_limit must be >= 1")
        if near_zero_diff_pct < 0.0:
            raise ValueError("near_zero_diff_pct must be >= 0.0")
        self._verify_fn = verify_fn
        self.burst_limit = burst_limit
        self.near_zero_diff_pct = near_zero_diff_pct
        self.metrics = PostVerifierMetrics()
        self._burst_count: int = 0

    def reset(self) -> None:
        self._burst_count = 0

    def should_pre_reason(
        self,
        goal: str,
        *,
        app_id: str = "",
        domain: str = "",
        ui_elements: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[bool, str]:
        """Return (True, reason) if symbolic/formula pre-reasoning is required."""
        needed, reason = requires_pre_reasoning(goal, app_id=app_id, domain=domain, ui_elements=ui_elements)
        if needed:
            self.metrics.pre_reason_gated_steps += 1
        else:
            self.metrics.system1_fast_steps += 1
        return (needed, reason)

    def should_trigger(
        self,
        *,
        action: Mapping[str, Any],
        pixel_diff_pct: float,
        is_mutating: bool = True,
    ) -> str:
        """Return non-empty trigger reason if System 2 post-action verification should run."""
        action_type = str(action.get("type", "")).lower()
        if action_type == "done":
            return "explicit_done"
        if is_mutating and pixel_diff_pct <= self.near_zero_diff_pct:
            return "near_zero_diff"
        self._burst_count += 1
        if self._burst_count >= self.burst_limit:
            self._burst_count = 0
            return "burst_end"
        return ""

    def _default_heuristic_verify(
        self,
        goal: str,
        frames: tuple[Frame, ...],
        pixel_diff_pct: float,
        shared_history: Sequence[str],
        action: Mapping[str, Any],
    ) -> dict[str, Any]:
        action_type = str(action.get("type", "")).lower()
        if action_type == "done":
            if pixel_diff_pct <= self.near_zero_diff_pct and len(shared_history) <= 1:
                return {
                    "completed": False,
                    "need_continue": True,
                    "error_detected": True,
                    "next_plan": "UI did not change before done claim; verify target state and retry.",
                }
            return {
                "completed": True,
                "need_continue": False,
                "error_detected": False,
                "next_plan": "",
            }
        if pixel_diff_pct <= self.near_zero_diff_pct:
            return {
                "completed": False,
                "need_continue": True,
                "error_detected": True,
                "next_plan": "Previous action produced near-zero visual change; re-ground target or try alternate control.",
            }
        return {
            "completed": False,
            "need_continue": True,
            "error_detected": False,
            "next_plan": "",
        }

    def maybe_verify(
        self,
        *,
        goal: str,
        action: Mapping[str, Any],
        pixel_diff_pct: float,
        initial_frame: Frame | None,
        pre_frame: Frame,
        post_frame: Frame,
        shared_history: Sequence[str],
        is_mutating: bool = True,
    ) -> VerificationVerdict | None:
        """Conditionally run System 2 post-action verification with at most 3 frames."""
        reason = self.should_trigger(action=action, pixel_diff_pct=pixel_diff_pct, is_mutating=is_mutating)
        if not reason:
            return None

        t0 = time.perf_counter()
        self.metrics.system2_verifications += 1
        triad: list[Frame] = []
        if initial_frame is not None:
            triad.append(initial_frame)
        triad.append(pre_frame)
        triad.append(post_frame)
        frames_arg = tuple(triad[-3:])

        fn = self._verify_fn or self._default_heuristic_verify
        raw = fn(goal, frames_arg, float(pixel_diff_pct), tuple(shared_history), action)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics._verifier_ms.append(elapsed_ms)

        completed = bool(raw.get("completed", False))
        need_continue = bool(raw.get("need_continue", not completed))
        error_detected = bool(raw.get("error_detected", False))
        next_plan = str(raw.get("next_plan", "")).strip()

        if error_detected:
            self.metrics.errors_detected += 1
        if reason == "explicit_done" and not completed:
            self.metrics.false_done_caught += 1

        return VerificationVerdict(
            completed=completed,
            need_continue=need_continue,
            error_detected=error_detected,
            next_plan=next_plan,
            trigger_reason=reason,
            pixel_diff_pct=round(float(pixel_diff_pct), 4),
            verifier_ms=round(elapsed_ms, 3),
        )


def parse_verifier_json(text: str) -> dict[str, Any]:
    """Parse strict JSON verdict from a local System-2 LLM verifier response."""
    cleaned = text.strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Verifier output must be a JSON object")
    return {
        "completed": bool(parsed.get("completed", False)),
        "need_continue": bool(parsed.get("need_continue", True)),
        "error_detected": bool(parsed.get("error_detected", False)),
        "next_plan": str(parsed.get("next_plan", "")).strip(),
    }
