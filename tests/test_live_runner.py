"""Tests for live_runner (llama-server model_fn + build_production_runner)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from engine.harness.kv_prefix import CoTMode, PromptBundle
from engine.harness.live_runner import (
    LiveServerConfig,
    build_production_runner,
    make_llama_server_model_fn,
)


def test_llama_server_model_fn_parses_json_and_preserves_cache_prompt() -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def fake_post(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        seen.append((url, body))
        return {"content": json.dumps({"tool_name": "python_calc_sandbox", "args": {"expr_or_code": "2+2"}})}

    model_fn = make_llama_server_model_fn(LiveServerConfig("http://127.0.0.1:8080"), http_post_fn=fake_post)
    bundle = PromptBundle("prefix", "suffix", "hash", CoTMode.SKIP_COT)
    out = model_fn({"prompt": "p", "cache_prompt": True}, bundle, np.zeros((32, 32, 3), dtype=np.uint8))
    assert seen[0][0] == "http://127.0.0.1:8080/completion"
    assert seen[0][1]["cache_prompt"] is True
    assert out == {"tool_name": "python_calc_sandbox", "args": {"expr_or_code": "2+2"}}


def test_build_production_runner_end_to_end(tmp_path: Path) -> None:
    runner, uifsm, gap_detector = build_production_runner(
        workspace_root=tmp_path,
        system_prompt="You are GUI-Owl.",
        predict_fn=lambda img, instr: (0.5, 0.5, 0.99),
    )
    frame = np.full((120, 160, 3), 55, dtype=np.uint8)
    ui = [{"role": "button", "name": "Calc", "bbox": [10, 10, 60, 30]}]

    step = 0

    def model_fn(payload: dict[str, Any], bundle: Any, f: np.ndarray) -> dict[str, Any]:
        nonlocal step
        step += 1
        if step == 1:
            return {"tool_name": "python_calc_sandbox", "args": {"expr_or_code": "350000 * 0.065 / 12"}}
        return {"type": "done", "summary": "Computed"}

    res = runner.run_task(
        goal="Compute monthly interest",
        step_provider=lambda i: (frame, ui, 350.0, (0, 0, 20, 20), ""),
        model_fn=model_fn,
        session_id="prod_1",
        app_id="desktop",
        domain="local",
    )
    assert res.completed is True
    assert res.steps_executed == 2
    assert runner.runtime.metrics.prefix_cache_misses == 0
    assert runner.runtime.metrics.tool_offloaded_steps == 1
    assert gap_detector.events_path.parent.exists()
