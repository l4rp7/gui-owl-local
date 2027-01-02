"""Week 1 + Week 2 HarnessRuntime integrating KV prefixing, state gating, and L1 tools."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Callable, Mapping, Sequence

from .kv_prefix import CoTMode, GoalComplexity, KVPrefixManager, PromptBundle, System1CoTController
from .state_gate import Frame, GateDecision, Rect, StuckDetector, UISettleGate, VisualDeltaPacket, compute_ui_state_hash
from .tool_registry import FetchStatus, ToolRegistry, ToolResult

ModelFn = Callable[[dict[str, Any], PromptBundle, Frame], dict[str, Any]]
EscalateFn = Callable[[str, VisualDeltaPacket | None], Any]


@dataclass
class RuntimeMetrics:
    steps: int = 0
    prefix_cache_hits: int = 0
    prefix_cache_misses: int = 0
    cot_skipped_steps: int = 0
    tool_offloaded_steps: int = 0
    gui_fallbacks: int = 0
    escalation_triggers: int = 0
    _pixel_diff_ms: list[float] = field(default_factory=list, repr=False)

    @property
    def pixel_diff_ms_p50(self) -> float:
        return round(float(median(self._pixel_diff_ms)), 3) if self._pixel_diff_ms else 0.0


@dataclass(frozen=True)
class StepOutcome:
    status: str
    action: dict[str, Any]
    cot_mode: CoTMode | None = None
    gate: GateDecision | None = None
    tool_result: ToolResult | None = None
    visual_delta: VisualDeltaPacket | None = None
    escalation_output: Any = None


class HarnessRuntime:
    """Single-step runtime enforcing KV invariance, visual gating, and typed tool fallbacks."""

    def __init__(
        self,
        kv_manager: KVPrefixManager,
        cot_controller: System1CoTController,
        settle_gate: UISettleGate,
        stuck_detector: StuckDetector,
        tool_registry: ToolRegistry,
        *,
        max_history: int = 20,
    ) -> None:
        self.kv_manager = kv_manager
        self.cot_controller = cot_controller
        self.settle_gate = settle_gate
        self.stuck_detector = stuck_detector
        self.tool_registry = tool_registry
        self.max_history = max_history
        self.metrics = RuntimeMetrics()
        self._last_frame: Frame | None = None
        self._last_elements: list[Mapping[str, Any]] = []
        self._history: list[dict[str, Any]] = []
        self._last_tool_status: str = "ok"

    def _append_history(self, entry: dict[str, Any]) -> None:
        self._history.append(entry)
        if len(self._history) > self.max_history:
            self._history = self._history[-self.max_history :]

    def run_step(
        self,
        goal: str,
        frame: Frame,
        ui_elements: Sequence[Mapping[str, Any]],
        model_fn: ModelFn,
        *,
        goal_complexity: GoalComplexity = "simple",
        settle_elapsed_ms: float = 300.0,
        failed_bbox: Rect = (0, 0, 64, 64),
        ocr_hint: str = "",
        escalate_fn: EscalateFn | None = None,
    ) -> StepOutcome:
        step_idx = self.metrics.steps
        self.metrics.steps += 1

        prev_frame = self._last_frame if self._last_frame is not None else frame
        gate = self.settle_gate.evaluate(
            prev_frame,
            frame,
            self._last_elements,
            ui_elements,
            settle_elapsed_ms=settle_elapsed_ms,
        )
        self.metrics._pixel_diff_ms.append(gate.pixel_diff_ms)

        state_hash = gate.ui_hash or compute_ui_state_hash(ui_elements)
        # If pixels visibly changed on canvas/WebGL/empty-A11y screens, reset stuck strikes
        if gate.frame_changed and not ui_elements:
            self.stuck_detector.reset()
            delta = None
        else:
            delta = self.stuck_detector.record(state_hash, prev_frame, frame, failed_bbox, ocr_hint=ocr_hint)

        if delta is not None:
            self.metrics.escalation_triggers += 1
            self._last_frame = frame
            self._last_elements = list(ui_elements)
            if escalate_fn is None:
                return StepOutcome(
                    status="ESCALATE_STUCK",
                    action={"type": "escalate", "reason": "two_strike_unchanged_hash"},
                    cot_mode=CoTMode.ESCALATE_STUCK,
                    gate=gate,
                    visual_delta=delta,
                )
            esc_out = escalate_fn(goal, delta)
            return StepOutcome(
                status="ESCALATED",
                action={"type": "escalate", "reason": "two_strike_unchanged_hash"},
                cot_mode=CoTMode.ESCALATE_STUCK,
                gate=gate,
                visual_delta=delta,
                escalation_output=esc_out,
            )

        cot_mode = self.cot_controller.decide(
            step_idx=step_idx,
            goal_complexity=goal_complexity,
            consecutive_unchanged=self.stuck_detector.consecutive_unchanged,
            last_tool_status=self._last_tool_status,
            has_confident_target=bool(ui_elements) or goal_complexity == "simple",
        )
        if cot_mode == CoTMode.ESCALATE_STEP0:
            self.metrics.escalation_triggers += 1
            self._last_frame = frame
            self._last_elements = list(ui_elements)
            if escalate_fn is None:
                return StepOutcome(
                    status="ESCALATE_STEP0",
                    action={"type": "escalate", "reason": f"step0_{goal_complexity}"},
                    cot_mode=cot_mode,
                    gate=gate,
                )
            esc_out = escalate_fn(goal, None)
            return StepOutcome(
                status="ESCALATED",
                action={"type": "escalate", "reason": f"step0_{goal_complexity}"},
                cot_mode=cot_mode,
                gate=gate,
                escalation_output=esc_out,
            )

        if cot_mode == CoTMode.SKIP_COT:
            self.metrics.cot_skipped_steps += 1

        hits_before = self.kv_manager.prefix_cache_hits
        misses_before = self.kv_manager.prefix_cache_misses
        observation = json.dumps({"ui_hash": state_hash, "elements": list(ui_elements)}, sort_keys=True, separators=(",", ":"))
        bundle = self.kv_manager.build_prompt(goal, observation, self._history, cot_mode=cot_mode)
        self.metrics.prefix_cache_hits += self.kv_manager.prefix_cache_hits - hits_before
        self.metrics.prefix_cache_misses += self.kv_manager.prefix_cache_misses - misses_before
        if self.kv_manager.prefix_cache_misses != misses_before:
            raise RuntimeError("KV prefix cache miss detected during step execution.")

        payload = self.kv_manager.llama_cpp_payload(bundle)
        action = model_fn(payload, bundle, frame)
        self._last_frame = frame
        self._last_elements = list(ui_elements)

        tool_name = action.get("tool_name")
        if not tool_name:
            self._last_tool_status = "ok"
            self._append_history({"step": step_idx, "action": action})
            return StepOutcome(status="OK", action=action, cot_mode=cot_mode, gate=gate)

        args = action.get("args", {})
        result = self.tool_registry.dispatch(tool_name, args)
        self.metrics.tool_offloaded_steps += 1
        self._last_tool_status = "ok" if result.ok else (result.status.value if result.status else "error")
        self._append_history({"step": step_idx, "tool": tool_name, "ok": result.ok})

        if tool_name == "fetch_clean_text" and (result.fallback_to_gui_act or result.status != FetchStatus.OK):
            self.metrics.gui_fallbacks += 1
            override = {
                "type": "gui_act",
                "reason": f"fetch_clean_text:{result.status.value if result.status else 'ERROR'}",
                "target_url": args.get("url"),
            }
            return StepOutcome(
                status="GUI_FALLBACK",
                action=override,
                cot_mode=cot_mode,
                gate=gate,
                tool_result=result,
            )

        return StepOutcome(status="TOOL_OK", action=action, cot_mode=cot_mode, gate=gate, tool_result=result)
