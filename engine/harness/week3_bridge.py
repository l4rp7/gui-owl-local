"""Week 3 + Week 4 + v1.1 bridge wiring KV prefixing, state gating, L1 tools, ZoomClick, escalation, L0 UI-FSM, Gap Detection, visual memory, KV warmup, and post-action verification."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .escalation import EscalationPlan, MultimodalEscalator, select_planner_profile
from .gap_detector import GroupGapDetector
from .kv_prefix import CoTMode, GoalComplexity, KVPrefixManager, System1CoTController
from .post_verifier import PostActionVerifier
from .runtime import HarnessRuntime, ModelFn, StepOutcome
from .state_gate import (
    Frame,
    GateDecision,
    Rect,
    StuckDetector,
    UISettleGate,
    VisualDeltaPacket,
    compute_ui_state_hash,
)
from .tool_registry import ToolRegistry
from .uifsm_cache import ConflictGatedUIFSM, UnifiedActionGate
from .visual_memory import ProactiveKVWarmer, RollingVisualMemory
from .zoomclick import ExecuteClickFn, ZoomClickGrounder, ZoomClickResult

StepPayload = tuple[Frame, Sequence[Mapping[str, Any]], float, Rect, str]
StepProvider = Callable[[int], StepPayload]


@dataclass(frozen=True, slots=True)
class TaskRunResult:
    """Summary returned by TaskRunner.run_task."""

    completed: bool
    steps_executed: int
    outcomes: tuple[StepOutcome, ...]
    active_plan: EscalationPlan | None
    zoomclick_calls: int
    escalations: int
    gui_fallbacks: int
    l0_cache_hits: int = 0
    gate_blocks: int = 0


def _format_goal_with_plan(goal: str, plan: EscalationPlan | None) -> str:
    """Attach active Step-0 or stuck-recovery plan to the per-step goal for the 4B executor."""
    if plan is None:
        return goal
    parts = [goal]
    if plan.subgoals:
        parts.append("Plan: " + " -> ".join(plan.subgoals))
    if plan.preferred_tools:
        parts.append("Preferred tools: " + ", ".join(plan.preferred_tools))
    if plan.recovery_action:
        parts.append("Guidance: " + plan.recovery_action)
    return "\n".join(parts)


class TaskRunner:
    """Executes multi-step tasks across Weeks 1-4 + v1.1 modules."""

    def __init__(
        self,
        runtime: HarnessRuntime,
        grounder: ZoomClickGrounder,
        escalator: MultimodalEscalator,
        *,
        on_frame: Callable[[Frame], None] | None = None,
        execute_click_fn: ExecuteClickFn | None = None,
        uifsm: ConflictGatedUIFSM | None = None,
        gap_detector: GroupGapDetector | None = None,
        safety_gate: UnifiedActionGate | None = None,
    ) -> None:
        self.runtime = runtime
        self.grounder = grounder
        self.escalator = escalator
        self._on_frame = on_frame
        self._execute_click_fn = execute_click_fn
        self.uifsm = uifsm
        self.gap_detector = gap_detector
        self.safety_gate = safety_gate
        self._last_zoomclick_result: ZoomClickResult | None = None

    def _escalate(self, goal: str, delta: VisualDeltaPacket | None) -> EscalationPlan:
        tool_names = tuple(
            str(s.get("name", ""))
            for s in self.runtime.tool_registry.schema_list()
            if s.get("name")
        )
        return self.escalator.escalate(
            goal,
            visual_delta=delta,
            available_tools=tool_names,
        )

    def run_task(
        self,
        goal: str,
        step_provider: StepProvider,
        model_fn: ModelFn,
        *,
        goal_complexity: GoalComplexity = "simple",
        max_steps: int = 16,
        session_id: str = "default",
        app_id: str = "desktop",
        domain: str = "",
    ) -> TaskRunResult:
        """Run up to max_steps with L0 UI-FSM bypass, Step-0 handoff, ZoomClick fallback, and v1.1 memory/verifier hooks."""
        outcomes: list[StepOutcome] = []
        active_plan: EscalationPlan | None = None
        complexity: GoalComplexity = goal_complexity
        zoomclick_calls = 0
        escalations = 0
        gui_fallbacks = 0
        l0_cache_hits = 0
        gate_blocks = 0
        completed = False

        for step_idx in range(max(0, max_steps)):
            frame, ui_elements, settle_elapsed_ms, failed_bbox, ocr_hint = step_provider(step_idx)
            if self._on_frame is not None:
                self._on_frame(frame)

            # L0 Conflict-Gated UI-FSM fast path (<1ms, zero VLM wake)
            if self.uifsm is not None:
                ui_hash = compute_ui_state_hash(ui_elements)
                cached = self.uifsm.lookup(app_id, domain, ui_hash, goal, frame)
                if cached is not None:
                    if self.safety_gate is not None:
                        decision = self.safety_gate.evaluate(cached)
                        if decision.verdict != "ALLOW":
                            gate_blocks += 1
                            outcomes.append(
                                StepOutcome(
                                    status="GATE_BLOCKED",
                                    action={"type": "blocked", "reason": decision.reason, "blocked_action": cached},
                                    cot_mode=CoTMode.SKIP_COT,
                                    gate=GateDecision(True, False, False, 0.0, ui_hash, True),
                                )
                            )
                            break
                    l0_cache_hits += 1
                    outcomes.append(
                        StepOutcome(
                            status="L0_CACHED",
                            action=cached,
                            cot_mode=CoTMode.SKIP_COT,
                            gate=GateDecision(True, False, False, 0.0, ui_hash, True),
                        )
                    )
                    if cached.get("type") == "done":
                        completed = True
                        break
                    continue

            effective_goal = _format_goal_with_plan(goal, active_plan)
            outcome = self.runtime.run_step(
                effective_goal,
                frame,
                ui_elements,
                model_fn,
                goal_complexity=complexity,
                settle_elapsed_ms=settle_elapsed_ms,
                failed_bbox=failed_bbox,
                ocr_hint=ocr_hint,
                escalate_fn=self._escalate,
                app_id=app_id,
                domain=domain,
            )

            # Multivac-RSI Unified Action Gate check on emitted actions
            if self.safety_gate is not None and outcome.status in ("OK", "TOOL_OK"):
                decision = self.safety_gate.evaluate(outcome.action)
                if decision.verdict != "ALLOW":
                    gate_blocks += 1
                    blocked_outcome = StepOutcome(
                        status="GATE_BLOCKED",
                        action={"type": "blocked", "reason": decision.reason, "blocked_action": outcome.action},
                        cot_mode=outcome.cot_mode,
                        gate=outcome.gate,
                    )
                    outcomes.append(blocked_outcome)
                    break

            outcomes.append(outcome)

            if outcome.status == "ESCALATED":
                escalations += 1
                if isinstance(outcome.escalation_output, EscalationPlan):
                    active_plan = outcome.escalation_output
                if outcome.cot_mode == CoTMode.ESCALATE_STEP0:
                    complexity = "simple"
                elif outcome.cot_mode == CoTMode.ESCALATE_STUCK:
                    self.runtime.stuck_detector.reset()

            if outcome.status == "GUI_FALLBACK":
                gui_fallbacks += 1
                target = str(outcome.action.get("target_url") or goal)
                res = self.grounder.ground(frame, f"Open or interact with {target}")
                self._last_zoomclick_result = res
                zoomclick_calls += 1
                if self._execute_click_fn is not None:
                    self._execute_click_fn("click", res.x, res.y, "")
                self.runtime._last_tool_status = "ok"
                self.runtime._append_history(
                    {"step": step_idx, "gui_fallback_click": [res.x, res.y], "target": target}
                )

            if outcome.action.get("type") == "done":
                completed = True
                break

        result = TaskRunResult(
            completed=completed,
            steps_executed=len(outcomes),
            outcomes=tuple(outcomes),
            active_plan=active_plan,
            zoomclick_calls=zoomclick_calls,
            escalations=escalations,
            gui_fallbacks=gui_fallbacks,
            l0_cache_hits=l0_cache_hits,
            gate_blocks=gate_blocks,
        )
        if self.gap_detector is not None:
            self.gap_detector.record_task_result(
                session_id=session_id,
                goal=goal,
                result=result,
                app_id=app_id,
                domain=domain,
            )
        return result


def build_mvp_runtime(
    workspace_root: str | Path,
    system_prompt: str,
    predict_fn: Callable[..., Any],
    *,
    vram_gb: float = 8.0,
    transport_fn: Callable[..., Any] | None = None,
    search_fn: Callable[[str, int], list[dict[str, str]]] | None = None,
    fetch_fn: Callable[[str, float], str] | None = None,
    launcher_fn: Callable[[str], bool] | None = None,
    execute_click_fn: ExecuteClickFn | None = None,
    uifsm: ConflictGatedUIFSM | None = None,
    gap_detector: GroupGapDetector | None = None,
    safety_gate: UnifiedActionGate | None = None,
    visual_memory: RollingVisualMemory | None = None,
    kv_warmer: ProactiveKVWarmer | None = None,
    post_verifier: PostActionVerifier | None = None,
) -> TaskRunner:
    """Assemble the full Week 1-4 + v1.1 TaskRunner stack for local execution."""
    latest_frame: list[Frame | None] = [None]

    grounder = ZoomClickGrounder(predict_fn)
    gui_callback = grounder.make_gui_callback(
        lambda: latest_frame[0],
        execute_click_fn=execute_click_fn,
    )
    tool_registry = ToolRegistry(
        workspace_root=Path(workspace_root),
        search_fn=search_fn,
        fetch_fn=fetch_fn,
        launcher_fn=launcher_fn,
        gui_fn=gui_callback,
    )
    kv_manager = KVPrefixManager(system_prompt, tool_registry.schema_list())
    runtime = HarnessRuntime(
        kv_manager=kv_manager,
        cot_controller=System1CoTController(),
        settle_gate=UISettleGate(),
        stuck_detector=StuckDetector(),
        tool_registry=tool_registry,
        visual_memory=visual_memory,
        kv_warmer=kv_warmer,
        post_verifier=post_verifier,
    )
    profile = select_planner_profile(vram_gb=vram_gb)
    escalator = MultimodalEscalator(profile=profile, transport_fn=transport_fn)
    return TaskRunner(
        runtime=runtime,
        grounder=grounder,
        escalator=escalator,
        on_frame=lambda f: latest_frame.__setitem__(0, f),
        execute_click_fn=execute_click_fn,
        uifsm=uifsm,
        gap_detector=gap_detector,
        safety_gate=safety_gate,
    )
