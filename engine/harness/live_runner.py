"""Live llama-server + Playwright/CDP adapter for the 4-speed GUI-Owl-Local harness (v1.1)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np

from .gap_detector import GroupGapDetector
from .kv_prefix import GoalComplexity, PromptBundle
from .post_verifier import PostActionVerifier, VerifyFn
from .uifsm_cache import ConflictGatedUIFSM, UnifiedActionGate
from .visual_memory import ProactiveKVWarmer, RollingVisualMemory, WarmupFn
from .week3_bridge import TaskRunner, TaskRunResult, build_mvp_runtime


@dataclass(frozen=True, slots=True)
class LiveServerConfig:
    """Connection config for a local llama.cpp server (e.g. GUI-Owl-1.5-4B Q4_K_M)."""

    base_url: str = "http://127.0.0.1:8080"
    timeout_s: float = 30.0
    max_response_bytes: int = 1_048_576


def make_llama_server_model_fn(
    config: LiveServerConfig | None = None,
    *,
    http_post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> Callable[[dict[str, Any], PromptBundle, np.ndarray], dict[str, Any]]:
    """Return a HarnessRuntime-compatible model_fn calling llama-server /completion with cache_prompt=True."""
    cfg = config or LiveServerConfig()
    endpoint = cfg.base_url.rstrip("/") + "/completion"

    def _default_post(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "GUI-Owl-Local/1.1"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(cfg.max_response_bytes + 1)
            if len(raw) > cfg.max_response_bytes:
                raise RuntimeError("llama-server response exceeded max_response_bytes.")
            return json.loads(raw.decode("utf-8"))

    post = http_post_fn or _default_post

    def _model_fn(payload: dict[str, Any], bundle: PromptBundle, frame: np.ndarray) -> dict[str, Any]:
        try:
            resp = post(endpoint, payload, cfg.timeout_s)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            return {"type": "error", "reason": f"llama_server_error:{exc}"}
        text = str(resp.get("content") or resp.get("text") or "").strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        return {"type": "raw_text", "text": text}

    return _model_fn


def make_llama_server_warmup_fn(
    config: LiveServerConfig | None = None,
    *,
    http_post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> WarmupFn:
    """Return a non-blocking 1-token llama-server /completion warmup callback for ProactiveKVWarmer."""
    cfg = config or LiveServerConfig()
    endpoint = cfg.base_url.rstrip("/") + "/completion"

    def _default_post(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "GUI-Owl-Local/1.1"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=min(timeout, 5.0)) as resp:
            raw = resp.read(cfg.max_response_bytes)
            return json.loads(raw.decode("utf-8"))

    post = http_post_fn or _default_post
    return lambda payload: post(endpoint, payload, min(cfg.timeout_s, 5.0))


class PlaywrightBrowserAdapter:
    """Optional live Chromium adapter (imports playwright lazily so pure-stdlib tests stay zero-dep)."""

    def __init__(self, *, headless: bool = True, viewport: tuple[int, int] = (1280, 720)) -> None:
        self.headless = headless
        self.viewport = viewport
        self._pw: Any = None
        self._browser: Any = None
        self._page: Any = None

    def start(self, start_url: str = "about:blank") -> None:
        try:
            from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "playwright is not installed. Run `pip install playwright && playwright install chromium`."
            ) from exc
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            headless=self.headless,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        self._page = self._browser.new_page(
            viewport={"width": self.viewport[0], "height": self.viewport[1]}
        )
        if start_url and start_url != "about:blank":
            self._page.goto(start_url, wait_until="domcontentloaded", timeout=15000)

    def capture_step(self, step_idx: int) -> tuple[np.ndarray, list[dict[str, Any]], float, tuple[int, int, int, int], str]:
        if self._page is None:
            raise RuntimeError("Call start() before capture_step().")
        from PIL import Image  # type: ignore[import-not-found]
        import io

        t0 = time.perf_counter()
        png_bytes = self._page.screenshot(type="png")
        frame = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)
        elements = self._page.evaluate(
            """() => {
                const nodes = Array.from(document.querySelectorAll('a,button,input,textarea,select,[role="button"]')).slice(0, 60);
                return nodes.map(el => {
                    const r = el.getBoundingClientRect();
                    return {
                        role: el.getAttribute('role') || el.tagName.toLowerCase(),
                        name: (el.innerText || el.getAttribute('aria-label') || el.getAttribute('placeholder') || '').trim().slice(0, 60),
                        bbox: [Math.round(r.x), Math.round(r.y), Math.round(r.x + r.width), Math.round(r.y + r.height)]
                    };
                });
            }"""
        )
        elapsed_ms = max(260.0, (time.perf_counter() - t0) * 1000.0)
        return (frame, elements, elapsed_ms, (0, 0, 64, 64), "")

    def execute_click(self, action: str, x: int, y: int, text: str = "") -> dict[str, Any]:
        if self._page is None:
            return {"ok": False, "error": "browser_not_started"}
        self._page.mouse.click(x, y)
        if action == "type" and text:
            self._page.keyboard.type(text)
        return {"ok": True, "action": action, "x": x, "y": y}

    def close(self) -> None:
        if self._browser is not None:
            self._browser.close()
        if self._pw is not None:
            self._pw.stop()
        self._page = None
        self._browser = None
        self._pw = None


def build_production_runner(
    workspace_root: str | Path,
    system_prompt: str,
    predict_fn: Callable[[np.ndarray, str], tuple[float, float, float]],
    *,
    vram_gb: float = 8.0,
    transport_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    execute_click_fn: Callable[[str, int, int, str], Any] | None = None,
    confirm_fn: Callable[[Any, str], bool] | None = None,
    fetch_fn: Callable[[str, float], str] | None = None,
    search_fn: Callable[[str, int], list[dict[str, str]]] | None = None,
    launcher_fn: Callable[[str], bool] | None = None,
    enable_v1_1: bool = True,
    max_active_images: int = 3,
    warmup_fn: WarmupFn | None = None,
    verify_fn: VerifyFn | None = None,
) -> tuple[TaskRunner, ConflictGatedUIFSM, GroupGapDetector]:
    """Build the full Weeks 1-4 + v1.1 production TaskRunner."""
    root = Path(workspace_root)
    uifsm = ConflictGatedUIFSM()
    gap_detector = GroupGapDetector(root / ".gui_owl_gaps")
    safety_gate = UnifiedActionGate(confirm_fn=confirm_fn)
    visual_memory = RollingVisualMemory(max_active_images=max_active_images) if enable_v1_1 else None
    kv_warmer = ProactiveKVWarmer(warmup_fn) if (enable_v1_1 and warmup_fn is not None) else None
    post_verifier = PostActionVerifier(verify_fn=verify_fn) if enable_v1_1 else None
    runner = build_mvp_runtime(
        workspace_root=root,
        system_prompt=system_prompt,
        predict_fn=predict_fn,
        vram_gb=vram_gb,
        transport_fn=transport_fn,
        search_fn=search_fn,
        fetch_fn=fetch_fn,
        launcher_fn=launcher_fn,
        execute_click_fn=execute_click_fn,
        uifsm=uifsm,
        gap_detector=gap_detector,
        safety_gate=safety_gate,
        visual_memory=visual_memory,
        kv_warmer=kv_warmer,
        post_verifier=post_verifier,
    )
    return runner, uifsm, gap_detector
