"""Week 4 verification suite: Group-Level Gap Detection, PATCHBELL L0 UI-FSM & UnifiedActionGate."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from engine.harness import (
    ConflictGatedUIFSM,
    GapEvent,
    GroupGapDetector,
    UnifiedActionGate,
    build_mvp_runtime,
    compute_ui_state_hash,
)


def _frame(val: int, w: int = 160, h: int = 120) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


def test_group_gap_detector_cross_session_clustering_and_rubric(tmp_path: Path) -> None:
    detector = GroupGapDetector(tmp_path / "gaps", min_sessions=2, min_events=3)

    # Single-session burst must NOT trigger cross-session gap yet.
    for i in range(3):
        detector.record(
            GapEvent("sess_1", 100.0 + i, "chrome", "example.com", "h1", "GUI_FALLBACK", "Check pricing")
        )
    assert detector.detect_gaps() == ()

    # Second session crosses min_sessions=2 -> surfaces PROMOTE_TO_L1_TOOL.
    detector.record(
        GapEvent("sess_2", 200.0, "chrome", "example.com", "h1", "GUI_FALLBACK", "Fetch pricing table")
    )
    clusters = detector.detect_gaps()
    assert len(clusters) == 1
    assert clusters[0].recommendation == "PROMOTE_TO_L1_TOOL"
    assert clusters[0].distinct_sessions == 2
    assert clusters[0].count == 4

    rubric_file = detector.sync_rubric_markdown()
    text = rubric_file.read_text(encoding="utf-8")
    assert "GUI_FALLBACK:chrome:example.com" in text
    assert "PROMOTE_TO_L1_TOOL" in text


def test_conflict_gated_uifsm_patchbell_visual_guard_and_conflict_invalidation(tmp_path: Path) -> None:
    fsm = ConflictGatedUIFSM(visual_threshold=2.5)
    ui = [{"role": "button", "name": "Export", "bbox": [10, 10, 60, 30]}]
    ui_hash = compute_ui_state_hash(ui)

    # Train 3 slightly noisy observations of the same screen (no training compute, pure online Welford stats).
    for val in (48, 50, 52):
        fsm.record_verified("chrome", "sheet.local", ui_hash, "export csv", {"type": "done"}, _frame(val))

    # In-distribution screen hits L0 cache (<1ms).
    hit = fsm.lookup("chrome", "sheet.local", ui_hash, "export csv", _frame(51))
    assert hit == {"type": "done"}
    assert fsm.hits == 1

    # Out-of-distribution visual shift (e.g., modal/dark overlay with identical A11y hash) is rejected!
    miss = fsm.lookup("chrome", "sheet.local", ui_hash, "export csv", _frame(240))
    assert miss is None
    assert fsm.visual_rejects == 1

    # Persistence round-trip preserves table & thresholds.
    cache_path = tmp_path / "uifsm.json"
    fsm.save(cache_path)
    reloaded = ConflictGatedUIFSM.load(cache_path)
    assert reloaded.lookup("chrome", "sheet.local", ui_hash, "export csv", _frame(50)) == {"type": "done"}

    # Conflicting action on the same state+goal immediately invalidates the transition fail-closed.
    reloaded.record_verified("chrome", "sheet.local", ui_hash, "export csv", {"type": "click"}, _frame(50))
    assert reloaded.lookup("chrome", "sheet.local", ui_hash, "export csv", _frame(50)) is None


def test_task_runner_l0_bypass_safety_gate_and_gap_logging(tmp_path: Path) -> None:
    fsm = ConflictGatedUIFSM()
    detector = GroupGapDetector(tmp_path / "gaps", min_sessions=1, min_events=1)
    gate = UnifiedActionGate(confirm_fn=None)  # Fail-closed on irreversible verbs

    ui = [{"role": "button", "name": "Submit", "bbox": [10, 10, 50, 30]}]
    ui_hash = compute_ui_state_hash(ui)
    fsm.record_verified("chrome", "app.local", ui_hash, "safe_task", {"type": "done"}, _frame(60))

    vlm_calls = 0

    def never_called_vlm(payload: dict[str, Any], bundle: Any, frame: np.ndarray) -> dict[str, Any]:
        nonlocal vlm_calls
        vlm_calls += 1
        return {"type": "click", "target": "Delete all files"}

    runner = build_mvp_runtime(
        workspace_root=tmp_path,
        system_prompt="You are GUI-Owl.",
        predict_fn=lambda img, instr: (0.5, 0.5, 0.99),
        uifsm=fsm,
        gap_detector=detector,
        safety_gate=gate,
    )

    # 1. Safe cached task completes via L0 UI-FSM with 0 VLM calls!
    res_l0 = runner.run_task(
        goal="safe_task",
        step_provider=lambda i: (_frame(60), ui, 350.0, (0, 0, 20, 20), ""),
        model_fn=never_called_vlm,
        session_id="s1",
        app_id="chrome",
        domain="app.local",
    )
    assert res_l0.completed is True
    assert res_l0.l0_cache_hits == 1
    assert vlm_calls == 0

    # 2. Uncached destructive action is blocked fail-closed by UnifiedActionGate and logged to GapDetector.
    res_blocked = runner.run_task(
        goal="clean up workspace",
        step_provider=lambda i: (_frame(80), ui, 350.0, (0, 0, 20, 20), ""),
        model_fn=never_called_vlm,
        session_id="s2",
        app_id="chrome",
        domain="app.local",
    )
    assert res_blocked.completed is False
    assert res_blocked.gate_blocks == 1
    assert len(detector.detect_gaps()) == 1
    assert detector.detect_gaps()[0].failure_kind == "GATE_BLOCKED"
