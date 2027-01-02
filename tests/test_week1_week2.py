"""Comprehensive Week 1 + Week 2 verification & Wave-2 adversarial regression suite."""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest

from engine.harness import (
    CoTMode,
    FetchStatus,
    HarnessRuntime,
    KVPrefixManager,
    PixelDiffGate,
    StuckDetector,
    System1CoTController,
    ToolRegistry,
    UISettleGate,
    classify_html,
    compute_ui_state_hash,
)


def test_kv_prefix_zero_misses_volatile_rejection_and_no_id_false_positive(tmp_path: Path) -> None:
    reg = ToolRegistry(workspace_root=tmp_path)
    with pytest.raises(ValueError, match="iso_timestamp"):
        KVPrefixManager("Today is 2027-01-02T16:00:00Z", reg.schema_list())
    with pytest.raises(ValueError, match="unix_epoch"):
        KVPrefixManager("Epoch 1798886400", reg.schema_list())
    with pytest.raises(ValueError, match="uuid"):
        KVPrefixManager("Session 123e4567-e89b-12d3-a456-426614174000", reg.schema_list())

    # 10-digit non-epoch ID must NOT false-positive
    mgr = KVPrefixManager("You are GUI-Owl build 1234567890.", reg.schema_list(), max_history_entries=5)
    history = [{"step": i} for i in range(30)]
    for i in range(20):
        bundle = mgr.build_prompt(f"Goal {i}", f"Obs {i}", history, CoTMode.SKIP_COT)
        assert bundle.dynamic_suffix.count('"step":') == 5
        payload = mgr.llama_cpp_payload(bundle)
        assert payload["cache_prompt"] is True
        assert "slot_id" not in payload
    assert mgr.prefix_cache_hits == 20
    assert mgr.prefix_cache_misses == 0


def test_pixel_diff_speed_spinner_ignore_rgba_and_settled_gate() -> None:
    rng = np.random.default_rng(42)
    f1 = rng.integers(0, 255, size=(720, 1280, 4), dtype=np.uint8)
    f2 = f1.copy()
    f2[0:48, 1200:1280, :3] = 255 - f2[0:48, 1200:1280, :3]

    gate = PixelDiffGate(ignore_regions=[(1200, 0, 1280, 48)])
    times = []
    for _ in range(15):
        res = gate.compare(f1, f2)
        assert res.frame_changed is False
        times.append(res.elapsed_ms)
    assert np.median(times) < 2.0

    # Unsettled frame must NOT skip VLM even if unchanged
    sg = UISettleGate(pixel_gate=gate)
    d_early = sg.evaluate(f1, f2, [], [], settle_elapsed_ms=50.0, min_settle_ms=250.0)
    assert d_early.is_settled is False
    assert d_early.should_skip_vlm is False
    d_ready = sg.evaluate(f1, f2, [], [], settle_elapsed_ms=300.0, min_settle_ms=250.0)
    assert d_ready.is_settled is True
    assert d_ready.should_skip_vlm is True


def test_stuck_detector_baseline_two_real_strikes_and_rgba_png() -> None:
    f1 = np.zeros((200, 300, 4), dtype=np.uint8)
    f2 = np.full((200, 300, 4), 20, dtype=np.uint8)
    det = StuckDetector(strike_threshold=2)
    h = compute_ui_state_hash([{"role": "button", "name": "Submit", "bbox": [10, 10, 90, 40]}])
    # Step 0 baseline, Strike 1, Strike 2 -> triggers on 2nd unchanged post-action frame
    assert det.record(h, f1, f1, (10, 10, 90, 40)) is None
    assert det.record(h, f1, f2, (10, 10, 90, 40)) is None
    pkt = det.record(h, f1, f2, (10, 10, 90, 40), ocr_hint="Submit")
    assert pkt is not None
    assert pkt.consecutive_strikes == 2
    assert base64.b64decode(pkt.before_crop_b64).startswith(b"\x89PNG\r\n\x1a\n")
    assert base64.b64decode(pkt.after_crop_b64).startswith(b"\x89PNG\r\n\x1a\n")


def test_sandbox_security_ssrf_dos_format_leak_and_timeout(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    (ws / "escape.txt").symlink_to(outside)

    reg = ToolRegistry(workspace_root=ws)
    assert len(reg.schema_list()) == 8

    # Safe math works
    ok = reg.python_calc_sandbox("x = math.sqrt(144); round(x + statistics.mean([2, 4]), 2)")
    assert ok.ok and ok.data == 15.0

    # Exploits & DoS blocked
    for bad in [
        "import os",
        "__import__('os').system('id')",
        "(lambda: 1)()",
        "open('/etc/passwd').read()",
        "2 ** 50000",
        "(10 ** 1000) ** 100",
        "().__class__.__base__.__subclasses__()",
        "'{0.__init__.__globals__}'.format(math.sin)",
        "'a' * (10 ** 9)",
        "sum(range(10 ** 8))",
        "decimal.Decimal(10) ** 2000",
    ]:
        r = reg.python_calc_sandbox(bad, timeout_s=1.0)
        assert not r.ok, f"Should have blocked: {bad}"

    # SSRF / LFI blocked
    for bad_url in ["file:///etc/passwd", "http://127.0.0.1:8080/", "http://169.254.169.254/latest/meta-data/"]:
        r = reg.fetch_clean_text(bad_url)
        assert not r.ok and r.status == FetchStatus.BLOCKED and r.fallback_to_gui_act is True

    # Path traversal & symlink escape blocked
    assert not reg.read_workspace_file("../secret.txt").ok
    assert not reg.read_workspace_file("escape.txt").ok
    assert not reg.write_markdown_report("evil.py", "print(1)").ok
    assert not reg.launch_app("terminal").ok

    # Legitimate workspace read/write works
    assert reg.write_markdown_report("notes/out.md", "# Hi").ok
    assert reg.read_workspace_file("notes/out.md").data == "# Hi"


def test_fetch_fallback_and_sticky_status_reset(tmp_path: Path) -> None:
    assert classify_html("<html><body>Checking your browser - Cloudflare</body></html>")[0] == FetchStatus.BLOCKED
    assert classify_html("<html><body><div id='root'></div></body></html>")[0] == FetchStatus.JS_SHELL
    assert classify_html("<html><body>Please Sign In with your password</body></html>")[0] == FetchStatus.LOGIN_WALL
    assert classify_html("<html><body><h1>Article</h1><p>Full clean content here.</p></body></html>")[0] == FetchStatus.OK

    reg = ToolRegistry(
        workspace_root=tmp_path,
        fetch_fn=lambda url, t: "<html><body><div id='root'></div></body></html>",
    )
    mgr = KVPrefixManager("You are GUI-Owl.", reg.schema_list())
    rt = HarnessRuntime(mgr, System1CoTController(), UISettleGate(), StuckDetector(), reg)
    f1 = np.zeros((128, 128, 3), dtype=np.uint8)
    f2 = np.full((128, 128, 3), 80, dtype=np.uint8)
    e1 = [{"role": "button", "name": "Open", "bbox": [0, 0, 20, 20]}]
    e2 = [{"role": "button", "name": "Loaded", "bbox": [0, 0, 20, 20]}]

    o1 = rt.run_step(
        "Read dashboard",
        f1,
        e1,
        lambda payload, bundle, f: {"tool_name": "fetch_clean_text", "args": {"url": "https://app.example.com"}},
    )
    assert o1.status == "GUI_FALLBACK" and o1.action["type"] == "gui_act"
    # Following non-tool GUI step recovers and resets _last_tool_status
    o2 = rt.run_step("Click Loaded", f2, e2, lambda p, b, f: {"type": "click"})
    assert o2.status == "OK"
    o3 = rt.run_step("Click Next", f1, e1, lambda p, b, f: {"type": "click"})
    assert o3.cot_mode == CoTMode.SKIP_COT


def test_runtime_step0_escalation_canvas_progress_and_two_strike(tmp_path: Path) -> None:
    reg = ToolRegistry(workspace_root=tmp_path)
    mgr = KVPrefixManager("You are GUI-Owl.", reg.schema_list())

    # 1. Step-0 vague prompt escalates directly without calling 4B model_fn
    rt0 = HarnessRuntime(mgr, System1CoTController(), UISettleGate(), StuckDetector(), reg)
    called_4b = False
    def fail_if_called(p, b, f):
        nonlocal called_4b
        called_4b = True
        return {}
    f0 = np.zeros((128, 128, 3), dtype=np.uint8)
    o0 = rt0.run_step(
        "Compare rates and draft a report",
        f0,
        [],
        fail_if_called,
        goal_complexity="multi_app",
        escalate_fn=lambda g, d: {"plan": ["step1", "step2"]},
    )
    assert o0.status == "ESCALATED" and o0.cot_mode == CoTMode.ESCALATE_STEP0 and not called_4b

    # 2. Canvas/WebGL empty ui_elements with real pixel progress does NOT falsely escalate
    rt_canvas = HarnessRuntime(mgr, System1CoTController(), UISettleGate(), StuckDetector(), reg)
    f_a = np.zeros((128, 128, 3), dtype=np.uint8)
    f_b = np.full((128, 128, 3), 200, dtype=np.uint8)
    f_c = np.full((128, 128, 3), 50, dtype=np.uint8)
    assert rt_canvas.run_step("Draw", f_a, [], lambda p, b, f: {"type": "click"}).status == "OK"
    assert rt_canvas.run_step("Draw", f_b, [], lambda p, b, f: {"type": "click"}).status == "OK"
    assert rt_canvas.run_step("Draw", f_c, [], lambda p, b, f: {"type": "click"}).status == "OK"

    # 3. Real 2-strike unchanged state triggers visual-delta escalation
    rt = HarnessRuntime(mgr, System1CoTController(), UISettleGate(), StuckDetector(strike_threshold=2), reg)
    elems = [{"role": "button", "name": "Save", "bbox": [10, 10, 60, 40]}]
    assert rt.run_step("Click Save", f_a, elems, lambda p, b, f: {"type": "click"}).status == "OK"
    assert rt.run_step("Click Save", f_a, elems, lambda p, b, f: {"type": "click"}).status == "OK"
    seen = []
    o3 = rt.run_step(
        "Click Save",
        f_a,
        elems,
        lambda p, b, f: {"type": "click"},
        escalate_fn=lambda g, d: seen.append((g, d.state_hash)) or {"plan": "check modal"},
    )
    assert o3.status == "ESCALATED" and o3.visual_delta is not None and len(seen) == 1
