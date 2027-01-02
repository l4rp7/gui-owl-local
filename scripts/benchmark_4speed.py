#!/usr/bin/env python3
"""End-to-end 4-speed + v1.1 benchmark for GUI-Owl-Local harness."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

from engine.harness import compute_ui_state_hash
from engine.harness.live_runner import build_production_runner


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clicks: list[tuple[int, int]] = []

        def predict_fn(img: np.ndarray, instruction: str) -> tuple[float, float, float]:
            return (0.52, 0.48, 0.96)

        def transport_fn(payload: dict[str, Any]) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "subgoals": ["Calculate mortgage", "Fetch SPA page", "Finish"],
                                    "preferred_tools": ["python_calc_sandbox", "fetch_clean_text"],
                                    "recovery_action": "proceed",
                                }
                            )
                        }
                    }
                ]
            }

        def fake_fetch(url: str, timeout: float) -> str:
            return "<html><body><div id='root'></div><script>boot()</script></body></html>"

        runner, uifsm, gap_detector = build_production_runner(
            workspace_root=root,
            system_prompt="You are GUI-Owl-1.5-4B.",
            predict_fn=predict_fn,
            vram_gb=8.0,
            transport_fn=transport_fn,
            fetch_fn=fake_fetch,
            execute_click_fn=lambda act, x, y, txt: clicks.append((x, y)),
            enable_v1_1=False,
        )

        # Scenario A: Vague prompt -> Step-0 escalation -> L1 python_calc_sandbox -> L1 fetch -> L3 ZoomClick fallback -> Done
        frames = [np.full((720, 1280, 3), 30 + i * 25, dtype=np.uint8) for i in range(6)]
        t0 = time.perf_counter()
        call_n = 0

        def model_a(payload: dict[str, Any], bundle: Any, frame: np.ndarray) -> dict[str, Any]:
            nonlocal call_n
            call_n += 1
            if call_n == 1:
                return {"tool_name": "python_calc_sandbox", "args": {"expr_or_code": "round(350000*(0.065/12)/(1-(1+0.065/12)**-360), 2)"}}
            if call_n == 2:
                return {"tool_name": "fetch_clean_text", "args": {"url": "https://spa.example.com"}}
            return {"type": "done", "summary": "Completed"}

        res_a = runner.run_task(
            goal="Research mortgage and report",
            step_provider=lambda i: (frames[i], [{"role": "button", "name": f"b{i}"}], 350.0, (0, 0, 40, 40), ""),
            model_fn=model_a,
            goal_complexity="vague",
            session_id="bench_s1",
            app_id="chrome",
            domain="spa.example.com",
        )
        t_a_ms = (time.perf_counter() - t0) * 1000.0

        # Scenario B: Warm L0 Conflict-Gated UI-FSM replay (<1ms, 0 VLM calls)
        ui_b = [{"role": "button", "name": "Export CSV", "bbox": [100, 100, 220, 140]}]
        h_b = compute_ui_state_hash(ui_b)
        uifsm.record_verified("chrome", "sheet.local", h_b, "export budget csv", {"type": "done"}, frames[0])
        t1 = time.perf_counter()
        res_b = runner.run_task(
            goal="export budget csv",
            step_provider=lambda i: (frames[0], ui_b, 350.0, (0, 0, 40, 40), ""),
            model_fn=lambda p, b, f: {"type": "error"},
            session_id="bench_s2",
            app_id="chrome",
            domain="sheet.local",
        )
        t_b_ms = (time.perf_counter() - t1) * 1000.0

        # Scenario C: Cross-session Gap Detection
        gap_detector.min_sessions = 1
        gap_detector.min_events = 1
        rubric_path = gap_detector.sync_rubric_markdown()
        gaps = gap_detector.detect_gaps()

        # Scenario D (v1.1): 15-step long-horizon trajectory with 3-image folding, Eidolon proactive KV warmup, & MiniSkydive post-verification
        warmups_d: list[dict[str, Any]] = []
        runner_d, _, _ = build_production_runner(
            workspace_root=root,
            system_prompt="You are GUI-Owl-1.5-4B.",
            predict_fn=predict_fn,
            vram_gb=8.0,
            enable_v1_1=True,
            max_active_images=3,
            warmup_fn=lambda p: warmups_d.append(p),
        )
        frames_d = [np.full((720, 1280, 3), (15 + i * 16) % 250, dtype=np.uint8) for i in range(16)]
        step_d = 0

        def model_d(payload: dict[str, Any], bundle: Any, frame: np.ndarray) -> dict[str, Any]:
            nonlocal step_d
            step_d += 1
            if step_d >= 15:
                return {"type": "done", "summary": "Completed 15-step flow"}
            return {"type": "click", "x": 100 + step_d * 10, "y": 200}

        t2 = time.perf_counter()
        res_d = runner_d.run_task(
            goal="Complete 15-step multi-screen onboarding flow",
            step_provider=lambda i: (frames_d[i], [{"role": "button", "name": f"Next {i}"}], 320.0, (0, 0, 40, 40), f"Screen {i}"),
            model_fn=model_d,
            goal_complexity="simple",
            max_steps=16,
            session_id="bench_s4_v11",
            app_id="chrome",
            domain="app.local",
        )
        if runner_d.runtime.kv_warmer is not None:
            runner_d.runtime.kv_warmer.wait_for_pending()
        t_d_ms = (time.perf_counter() - t2) * 1000.0
        vm = runner_d.runtime.visual_memory
        assert vm is not None

        pdiff_samples = runner.runtime.metrics._pixel_diff_ms
        pdiff_p50 = float(np.median(pdiff_samples)) if pdiff_samples else 0.0

        report = {
            "scenario_a_vague_4speed": {
                "completed": res_a.completed,
                "steps": res_a.steps_executed,
                "escalations": res_a.escalations,
                "tool_offloaded_steps": runner.runtime.metrics.tool_offloaded_steps,
                "gui_fallbacks": res_a.gui_fallbacks,
                "zoomclick_calls": res_a.zoomclick_calls,
                "zoomclick_p50_ms": round(runner.grounder.p50_ms, 3),
                "kv_prefix_hits": runner.runtime.metrics.prefix_cache_hits,
                "kv_prefix_misses": runner.runtime.metrics.prefix_cache_misses,
                "pixel_diff_p50_ms": round(pdiff_p50, 3),
                "harness_overhead_ms": round(t_a_ms, 3),
            },
            "scenario_b_l0_uifsm": {
                "completed": res_b.completed,
                "l0_cache_hits": res_b.l0_cache_hits,
                "l0_latency_ms": round(t_b_ms, 3),
            },
            "scenario_c_gap_detector": {
                "detected_clusters": len(gaps),
                "top_recommendation": gaps[0].recommendation if gaps else "NONE",
                "rubric_written": rubric_path.exists(),
            },
            "scenario_d_v1_1_long_horizon_15step": {
                "completed": res_d.completed,
                "steps": res_d.steps_executed,
                "active_images_capped_at": len(vm.active_frames),
                "frames_folded": vm.metrics.frames_folded,
                "estimated_image_tokens_saved": vm.metrics.estimated_image_tokens_saved,
                "proactive_kv_warmups_fired": runner_d.runtime.metrics.proactive_kv_warmups,
                "post_action_verifications": runner_d.runtime.metrics.post_verifications,
                "cot_skipped_steps": runner_d.runtime.metrics.cot_skipped_steps,
                "kv_prefix_misses": runner_d.runtime.metrics.prefix_cache_misses,
                "harness_overhead_ms": round(t_d_ms, 3),
            },
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
