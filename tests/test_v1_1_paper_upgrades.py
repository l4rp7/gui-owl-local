"""v1.1 paper-backed upgrade tests: RollingVisualMemory, ProactiveKVWarmer, PostActionVerifier."""
from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from engine.harness import (
    CoTMode,
    HarnessRuntime,
    KVPrefixManager,
    PostActionVerifier,
    ProactiveKVWarmer,
    RollingVisualMemory,
    StuckDetector,
    System1CoTController,
    ToolRegistry,
    UISettleGate,
    check_aspect_ratio,
    parse_verifier_json,
    requires_pre_reasoning,
)
from engine.harness.live_runner import build_production_runner, make_llama_server_warmup_fn


def _frame(val: int, h: int = 128, w: int = 224) -> np.ndarray:
    arr = np.full((h, w, 3), val % 255, dtype=np.uint8)
    arr[0:16, 0:16] = (val * 37) % 255
    return arr


def test_rolling_visual_memory_3_image_cap_anchor_and_silent_filter() -> None:
    mem = RollingVisualMemory(max_active_images=3, keep_initial_anchor=True, filter_silent_ticks=True)
    # Step 0 anchor
    r0 = mem.record_step(0, _frame(10), action_summary="open_app", ocr_summary="Home screen")
    assert r0.accepted and r0.evicted_step_idx is None and r0.active_image_count == 1

    # Silent tick should be filtered out immediately
    r_silent = mem.record_step(1, _frame(10), action_summary="wait", is_silent_tick=True)
    assert not r_silent.accepted and r_silent.filtered_silent
    assert mem.metrics.silent_ticks_filtered == 1
    assert len(mem.active_frames) == 1

    # Steps 2..6 fill window and fold older non-anchor steps
    evicted_steps: list[int] = []
    for s in range(2, 7):
        res = mem.record_step(s, _frame(s * 30), action_summary=f"click_{s}", ocr_summary=f"Panel {s}", pixel_diff_mean=12.5)
        assert res.active_image_count <= 3
        if res.evicted_step_idx is not None:
            evicted_steps.append(res.evicted_step_idx)

    # Anchor (step 0) + latest 2 (steps 5, 6) must remain active; steps 2, 3, 4 folded
    assert [r.step_idx for r in mem.active_records] == [0, 5, 6]
    assert evicted_steps == [2, 3, 4]
    assert mem.metrics.frames_folded == 3
    assert mem.metrics.estimated_image_tokens_saved == (3 + 1) * 1200

    # On-demand raw archive recall stays strictly capped at <= 3 frames
    recalled = mem.recall_history(step_range=(0, 6), max_frames=10)
    assert len(recalled.frames) == 3
    assert recalled.truncated is True

    recalled_kw = mem.recall_history(query="Panel 3")
    assert [r.step_idx for r in recalled_kw.records] == [3]
    assert len(recalled_kw.frames) == 1


def test_aspect_ratio_guardrail_flags_ultrawide() -> None:
    ok_16_9 = np.zeros((720, 1280, 3), dtype=np.uint8)
    bad_21_9 = np.zeros((720, 1720, 3), dtype=np.uint8)
    assert check_aspect_ratio(ok_16_9) is None
    warn = check_aspect_ratio(bad_21_9)
    assert warn is not None and "ultrawide" in warn


def test_proactive_kv_warmer_fires_nonblocking_on_eviction() -> None:
    received: list[dict[str, Any]] = []
    done_evt = threading.Event()

    def fake_warmup(payload: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.02)
        received.append(payload)
        done_evt.set()
        return {"ok": True}

    warmer = ProactiveKVWarmer(fake_warmup)
    # Non-eviction should not trigger
    assert warmer.schedule_warmup("prompt text", on_eviction=False) is False
    assert warmer.metrics.warmups_triggered == 0

    t0 = time.perf_counter()
    assert warmer.schedule_warmup("shifted prompt prefix", on_eviction=True) is True
    dispatch_ms = (time.perf_counter() - t0) * 1000.0
    assert dispatch_ms < 15.0  # non-blocking dispatch

    assert done_evt.wait(timeout=1.5)
    warmer.wait_for_pending()
    assert warmer.metrics.warmups_triggered == 1
    assert warmer.metrics.warmups_completed == 1
    assert received[0]["n_predict"] == 1
    assert received[0]["cache_prompt"] is True

    # Also verify llama-server warmup adapter
    captured_urls: list[str] = []
    adapter = make_llama_server_warmup_fn(
        http_post_fn=lambda url, body, timeout: (captured_urls.append(url) or {"ok": True})
    )
    adapter({"prompt": "p", "n_predict": 1, "cache_prompt": True})
    assert captured_urls == ["http://127.0.0.1:8080/completion"]


def test_post_verifier_pre_reason_gate_and_system2_recovery() -> None:
    # Appendix D gate: Calc/formula tasks require pre-reasoning; routine clicks stay System 1
    need_calc, reason_calc = requires_pre_reasoning("Write =SUMIF(A1:A10, '>5') in B1", app_id="libreoffice-calc")
    assert need_calc is True and "symbolic" in reason_calc
    need_web, _ = requires_pre_reasoning("Click the Next button on settings page", app_id="chrome")
    assert need_web is False

    seen_frame_counts: list[int] = []

    def custom_verify(
        goal: str,
        frames: tuple[np.ndarray, ...],
        diff_pct: float,
        history: Any,
        action: Any,
    ) -> dict[str, Any]:
        seen_frame_counts.append(len(frames))
        if action.get("type") == "done" and diff_pct < 1.0:
            return {
                "completed": False,
                "need_continue": True,
                "error_detected": True,
                "next_plan": "Click Save before finishing.",
            }
        return {"completed": True, "need_continue": False, "error_detected": False, "next_plan": ""}

    verifier = PostActionVerifier(verify_fn=custom_verify, burst_limit=2, near_zero_diff_pct=0.5)
    f0, f1, f2 = _frame(10), _frame(60), _frame(110)

    # First fast action in burst -> no System 2 trigger
    v1 = verifier.maybe_verify(
        goal="Save form",
        action={"type": "click", "x": 100, "y": 100},
        pixel_diff_pct=15.0,
        initial_frame=f0,
        pre_frame=f0,
        post_frame=f1,
        shared_history=["step0"],
    )
    assert v1 is None

    # Second fast action completes burst -> triggers System 2 with <= 3 frames
    v2 = verifier.maybe_verify(
        goal="Save form",
        action={"type": "click", "x": 120, "y": 120},
        pixel_diff_pct=12.0,
        initial_frame=f0,
        pre_frame=f1,
        post_frame=f2,
        shared_history=["step0", "step1"],
    )
    assert v2 is not None and v2.trigger_reason == "burst_end"
    assert seen_frame_counts[-1] <= 3

    # Premature done with near-zero diff caught by System 2
    v3 = verifier.maybe_verify(
        goal="Save form",
        action={"type": "done"},
        pixel_diff_pct=0.1,
        initial_frame=f0,
        pre_frame=f2,
        post_frame=f2,
        shared_history=["step0"],
    )
    assert v3 is not None and v3.completed is False and v3.error_detected is True
    assert verifier.metrics.false_done_caught == 1

    # Strict JSON parser test
    parsed = parse_verifier_json('{"completed": true, "need_continue": false, "error_detected": false, "next_plan": ""}')
    assert parsed["completed"] is True


def test_end_to_end_v1_1_long_horizon_runtime(tmp_path: Path) -> None:
    warmups: list[dict[str, Any]] = []
    runner, _uifsm, _gap = build_production_runner(
        workspace_root=tmp_path,
        system_prompt="You are GUI-Owl-1.5-4B.",
        predict_fn=lambda img, instr: (0.5, 0.5, 0.95),
        enable_v1_1=True,
        max_active_images=3,
        warmup_fn=lambda payload: warmups.append(payload),
    )

    frames = [_frame(15 + i * 28) for i in range(8)]
    step_counter = 0

    def model_fn(payload: dict[str, Any], bundle: Any, frame: np.ndarray) -> dict[str, Any]:
        nonlocal step_counter
        step_counter += 1
        if step_counter >= 7:
            return {"type": "done", "summary": "Finished"}
        return {"type": "click", "x": 50 + step_counter * 10, "y": 80}

    res = runner.run_task(
        goal="Navigate through 7 settings tabs and finish",
        step_provider=lambda i: (frames[i], [{"role": "button", "name": f"Tab {i}"}], 320.0, (0, 0, 32, 32), f"Tab {i}"),
        model_fn=model_fn,
        goal_complexity="simple",
        max_steps=10,
    )
    assert runner.runtime.kv_warmer is not None
    runner.runtime.kv_warmer.wait_for_pending()
    assert res.completed is True
    assert res.steps_executed == 7
    assert runner.runtime.visual_memory is not None
    assert len(runner.runtime.visual_memory.active_frames) == 3
    assert runner.runtime.metrics.folded_frames == 4
    assert runner.runtime.metrics.proactive_kv_warmups == 4
    assert len(warmups) == 4
    assert runner.runtime.metrics.post_verifications >= 2
    assert runner.runtime.metrics.prefix_cache_misses == 0
