"""Week 3 verification suite: ZoomClick, VRAM-safe escalation, and TaskRunner bridge."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from engine.harness import (
    CoTMode,
    EscalationPlan,
    HardwareTier,
    MultimodalEscalator,
    TaskRunner,
    VisualDeltaPacket,
    ZoomClickGrounder,
    build_mvp_runtime,
    compute_zoom_crop,
    select_planner_profile,
)


def _blank_frame(w: int = 1920, h: int = 1080, val: int = 40) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


def test_zoomclick_crop_edge_clamping_exact_mapping_and_regression_guard() -> None:
    assert compute_zoom_crop(1920, 1080, 10, 15, crop_fraction=0.40) == (0, 0, 768, 432)
    assert compute_zoom_crop(1920, 1080, 1915, 1075, crop_fraction=0.40) == (1152, 648, 1920, 1080)

    calls: list[tuple[int, int]] = []

    def predict_fn(img: np.ndarray, instruction: str) -> tuple[float, float, float]:
        h, w = img.shape[:2]
        calls.append((w, h))
        if len(calls) == 1:
            assert w <= 960 and h <= 512
            return (0.5, 0.5, 0.72)
        assert w <= 512 and h <= 512
        return (0.25, 0.75, 0.96)

    grounder = ZoomClickGrounder(predict_fn)
    res = grounder.ground(_blank_frame(1920, 1080), "Click submit")
    assert res.used_stage2 is True
    assert res.stage1_xy == (960, 540)
    assert res.crop_rect == (576, 324, 1344, 756)
    assert (res.x, res.y) == (768, 647)
    assert res.total_ms < 1000.0
    assert grounder.calls == 1
    assert grounder.p50_ms >= 0.0

    stage_calls = 0

    def regress_predict(img: np.ndarray, instruction: str) -> tuple[float, float, float]:
        nonlocal stage_calls
        stage_calls += 1
        return (0.5, 0.5, 0.85) if stage_calls == 1 else (0.1, 0.1, 0.40)

    reg_res = ZoomClickGrounder(regress_predict).ground(_blank_frame(1000, 1000), "Target")
    assert reg_res.used_stage2 is True
    assert (reg_res.x, reg_res.y) == reg_res.stage1_xy
    assert reg_res.confidence == 0.85


def test_zoomclick_nan_guard_rgba_skip_stage2_and_safe_gui_callback() -> None:
    def nan_predict(img: np.ndarray, instruction: str) -> tuple[float, float, float]:
        return (float("nan"), 0.5, 0.9)

    with pytest.raises(ValueError, match="non-finite"):
        ZoomClickGrounder(nan_predict).ground(_blank_frame(100, 100), "Submit")

    def good_predict(img: np.ndarray, instruction: str) -> tuple[float, float, float]:
        assert img.shape[2] == 3
        return (0.1, 0.9, 0.99)

    grounder = ZoomClickGrounder(good_predict)
    res = grounder.ground(np.zeros((1080, 1920, 4), dtype=np.uint8), "Close button")
    assert res.used_stage2 is False

    cb = grounder.make_gui_callback(lambda: None)
    assert cb("click", "   ")["ok"] is False
    assert cb("click", "Submit")["ok"] is False


def test_vram_tier_guards_and_vision_capability_enforcement() -> None:
    with pytest.raises(ValueError, match="finite"):
        select_planner_profile(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        select_planner_profile(-8.0)

    p8 = select_planner_profile(8.0)
    assert p8.tier == HardwareTier.TIER_8_16GB
    assert p8.provider == "byok_cloud"
    assert p8.supports_vision is True

    with pytest.raises(ValueError, match="4B-only"):
        select_planner_profile(16.0, offline_only=True)

    p24_off = select_planner_profile(24.0, offline_only=True)
    assert p24_off.tier == HardwareTier.TIER_24GB_SINGLE
    assert p24_off.quant == "IQ4_XS"
    assert p24_off.kv_quant == "q8_0"
    assert p24_off.use_cpu_moe is True
    assert p24_off.supports_vision is False

    p32 = select_planner_profile(32.0, offline_only=True)
    assert p32.tier == HardwareTier.TIER_32GB_PLUS
    assert p32.quant == "Q4_K_M"
    assert p32.split_mode is True
    assert p32.supports_vision is False

    good_delta = VisualDeltaPacket("h", 2, (0, 0, 10, 10), "AAAA", "BBBB", "OK")
    with pytest.raises(ValueError, match="does not support vision"):
        MultimodalEscalator(p24_off, transport_fn=lambda p: {}).build_stuck_payload("Click", good_delta)


def test_multimodal_escalator_security_json_parsing_and_non_blind_rule() -> None:
    profile = select_planner_profile(8.0)
    captured: list[dict[str, Any]] = []

    def fake_transport(payload: dict[str, Any]) -> dict[str, Any]:
        captured.append(payload)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "subgoals": ["Open calculator", "Compute total"],
                                "preferred_tools": ["python_calc_sandbox"],
                                "recovery_action": "click_alt_target",
                            }
                        )
                    }
                }
            ]
        }

    escalator = MultimodalEscalator(profile, transport_fn=fake_transport)

    empty_delta = VisualDeltaPacket("abc", 2, (0, 0, 50, 50), "", "", "Submit")
    with pytest.raises(ValueError, match="crop evidence"):
        escalator.build_stuck_payload("Submit form", empty_delta)

    good_delta = VisualDeltaPacket("abc", 2, (10, 20, 60, 70), "AAAA", "BBBB", "Submit")
    plan = escalator.escalate("Submit form", visual_delta=good_delta)
    assert plan.mode == "stuck"
    assert plan.recovery_action == "click_alt_target"
    parts = captured[-1]["messages"][0]["content"]
    img_urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
    assert img_urls == ["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"]

    bad_plan = MultimodalEscalator._parse_plan(
        "step0", json.dumps({"subgoals": "abc", "preferred_tools": None, "recovery_action": None})
    )
    assert bad_plan.subgoals == ()
    assert bad_plan.recovery_action == "replan_from_scratch"

    bad_client = MultimodalEscalator(profile, api_url="file:///etc/passwd")
    with pytest.raises(ValueError, match="http\\(s\\)"):
        bad_client.escalate("Goal")
    meta_client = MultimodalEscalator(profile, api_url="http://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError, match="Blocked non-public IP"):
        meta_client.escalate("Goal")


def test_task_runner_step0_plan_propagation_and_gui_fallback(tmp_path: Path) -> None:
    executed_clicks: list[tuple[str, int, int]] = []
    escalation_payloads: list[dict[str, Any]] = []

    def predict_fn(img: np.ndarray, instruction: str) -> tuple[float, float, float]:
        return (0.5, 0.5, 0.99)

    def transport_fn(payload: dict[str, Any]) -> dict[str, Any]:
        escalation_payloads.append(payload)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "subgoals": ["Fetch page", "Finish"],
                                "preferred_tools": ["fetch_clean_text"],
                                "recovery_action": "proceed",
                            }
                        )
                    }
                }
            ]
        }

    def fake_fetch(url: str, timeout: float) -> str:
        return "<html><body><div id='root'></div><script>app()</script></body></html>"

    runner: TaskRunner = build_mvp_runtime(
        workspace_root=tmp_path,
        system_prompt="You are GUI-Owl.",
        predict_fn=predict_fn,
        vram_gb=8.0,
        transport_fn=transport_fn,
        fetch_fn=fake_fetch,
        execute_click_fn=lambda act, x, y, txt: executed_clicks.append((act, x, y)),
    )

    frames = [_blank_frame(320, 240, 20 + i * 30) for i in range(4)]

    def step_provider(idx: int):
        return (frames[idx], [{"role": "button", "name": f"btn{idx}"}], 350.0, (0, 0, 40, 40), "")

    model_calls = 0

    def model_fn(payload: dict[str, Any], bundle: Any, frame: np.ndarray) -> dict[str, Any]:
        nonlocal model_calls
        model_calls += 1
        assert bundle.cot_mode == CoTMode.SKIP_COT
        assert "Fetch page -> Finish" in bundle.dynamic_suffix
        if model_calls == 1:
            return {"tool_name": "fetch_clean_text", "args": {"url": "https://example.com"}}
        return {"type": "done", "summary": "Finished"}

    result = runner.run_task(
        goal="Find the latest pricing and summarize",
        step_provider=step_provider,
        model_fn=model_fn,
        goal_complexity="vague",
        max_steps=6,
    )

    assert result.completed is True
    assert result.escalations == 1
    assert "fetch_clean_text" in escalation_payloads[0]["messages"][0]["content"]
    assert isinstance(result.active_plan, EscalationPlan)
    assert result.gui_fallbacks == 1
    assert result.zoomclick_calls == 1
    assert len(executed_clicks) == 1
    assert result.steps_executed == 3


def test_task_runner_resets_stuck_detector_after_two_strike_escalation(tmp_path: Path) -> None:
    def transport_fn(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "subgoals": ["Click alternate button"],
                                "preferred_tools": ["gui_act"],
                                "recovery_action": "use_alt_selector",
                            }
                        )
                    }
                }
            ]
        }

    runner = build_mvp_runtime(
        workspace_root=tmp_path,
        system_prompt="You are GUI-Owl.",
        predict_fn=lambda img, instr: (0.5, 0.5, 0.99),
        vram_gb=8.0,
        transport_fn=transport_fn,
    )
    static_frame = _blank_frame(160, 120, 50)
    static_ui = [{"role": "button", "name": "StuckBtn", "bbox": [10, 10, 50, 30]}]

    def step_provider(idx: int):
        return (static_frame, static_ui, 350.0, (10, 10, 50, 30), "StuckBtn")

    calls = 0

    def model_fn(payload: dict[str, Any], bundle: Any, frame: np.ndarray) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        # On the step right after 2-strike escalation, recovery guidance must be injected and not stuck-looping!
        if calls == 3:
            assert "use_alt_selector" in bundle.dynamic_suffix
            return {"type": "done"}
        return {"type": "click", "target": "StuckBtn"}

    res = runner.run_task("Click StuckBtn", step_provider, model_fn, max_steps=6)
    assert res.completed is True
    assert res.escalations == 1  # Escalated once at strike 2, then reset so recovery step ran cleanly
    assert res.steps_executed == 4
