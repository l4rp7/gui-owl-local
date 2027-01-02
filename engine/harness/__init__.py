"""Week 1-4 Zero-Training Latency, ZoomClick, Escalation, L0 UI-FSM & Gap Detection Harness."""
from .escalation import (
    EscalationPlan,
    HardwareTier,
    MultimodalEscalator,
    PlannerProfile,
    select_planner_profile,
)
from .gap_detector import FailureKind, GapCluster, GapEvent, GroupGapDetector, RecommendationKind
from .kv_prefix import CoTMode, GoalComplexity, KVPrefixManager, PromptBundle, System1CoTController
from .runtime import HarnessRuntime, RuntimeMetrics, StepOutcome
from .state_gate import (
    GateDecision,
    PixelDiffGate,
    PixelDiffResult,
    StuckDetector,
    UISettleGate,
    VisualDeltaPacket,
    compute_ui_state_hash,
)
from .tool_registry import FetchStatus, ToolRegistry, ToolResult, classify_html
from .uifsm_cache import (
    ActionGateDecision,
    ConflictGatedUIFSM,
    PatchbellGaussianGuard,
    UIFSMTransition,
    UnifiedActionGate,
    extract_patch_descriptor,
)
from .week3_bridge import TaskRunner, TaskRunResult, build_mvp_runtime
from .zoomclick import ZoomClickGrounder, ZoomClickResult, compute_zoom_crop

__all__ = [
    "ActionGateDecision",
    "CoTMode",
    "ConflictGatedUIFSM",
    "EscalationPlan",
    "FailureKind",
    "FetchStatus",
    "GapCluster",
    "GapEvent",
    "GateDecision",
    "GoalComplexity",
    "GroupGapDetector",
    "HardwareTier",
    "HarnessRuntime",
    "KVPrefixManager",
    "MultimodalEscalator",
    "PatchbellGaussianGuard",
    "PixelDiffGate",
    "PixelDiffResult",
    "PlannerProfile",
    "PromptBundle",
    "RecommendationKind",
    "RuntimeMetrics",
    "StepOutcome",
    "StuckDetector",
    "System1CoTController",
    "TaskRunResult",
    "TaskRunner",
    "ToolRegistry",
    "ToolResult",
    "UIFSMTransition",
    "UISettleGate",
    "UnifiedActionGate",
    "VisualDeltaPacket",
    "ZoomClickGrounder",
    "ZoomClickResult",
    "build_mvp_runtime",
    "classify_html",
    "compute_ui_state_hash",
    "compute_zoom_crop",
    "extract_patch_descriptor",
    "select_planner_profile",
]
