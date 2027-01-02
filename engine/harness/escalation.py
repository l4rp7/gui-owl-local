"""Hardware-tier VRAM-safe planner profiles and multimodal escalation client."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
import ipaddress
import json
import math
import re
import socket
from typing import Any, Literal
import urllib.error
import urllib.parse
import urllib.request

from .state_gate import VisualDeltaPacket

Provider = Literal["byok_cloud", "local_moe"]
EscalationMode = Literal["step0", "stuck"]
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_JSON_SPEC = (
    'Return strict JSON: {"subgoals": [str], "preferred_tools": [str], '
    '"recovery_action": str}.'
)
_MAX_RESPONSE_BYTES = 1_048_576  # 1 MiB cap


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects to prevent SSRF bypass and Bearer token leakage."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(
            req.full_url, code, f"Redirects disabled for escalation API ({newurl})", headers, fp
        )


def _validate_api_url(url: str, *, allow_localhost: bool = False) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"api_url must use http(s) with a valid host: {url!r}")
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        if not allow_localhost:
            raise ValueError("Localhost api_url requires allow_localhost=True.")
        return url
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError as exc:
        raise ValueError(f"Could not resolve api_url host {host!r}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            raise ValueError(f"Blocked non-public IP {ip} for escalation api_url.")
    return url


class HardwareTier(StrEnum):
    TIER_8_16GB = "tier_8_16gb"
    TIER_24GB_SINGLE = "tier_24gb_single"
    TIER_32GB_PLUS = "tier_32gb_plus"


@dataclass(frozen=True, slots=True)
class PlannerProfile:
    tier: HardwareTier
    provider: Provider
    model_name: str
    quant: str
    kv_quant: str
    max_ctx: int
    vram_budget_gb: float
    use_cpu_moe: bool = False
    split_mode: bool = False
    supports_vision: bool = True


def select_planner_profile(
    vram_gb: float,
    allow_byok: bool = True,
    offline_only: bool = False,
) -> PlannerProfile:
    """Select planner backend; prevents co-residency and Q4_K_M OOM on 24 GB."""
    if not (math.isfinite(vram_gb) and vram_gb > 0.0):
        raise ValueError(f"vram_gb must be finite and > 0, got {vram_gb!r}.")

    if vram_gb < 24.0:
        if offline_only or not allow_byok:
            raise ValueError(
                f"VRAM={vram_gb:.1f}GB < 24GB: cannot co-reside a local planner; "
                "use 4B-only fallback or enable allow_byok=True."
            )
        return PlannerProfile(
            tier=HardwareTier.TIER_8_16GB,
            provider="byok_cloud",
            model_name="byok-frontier-vlm",
            quant="api",
            kv_quant="api",
            max_ctx=32768,
            vram_budget_gb=0.0,
            supports_vision=True,
        )

    if vram_gb < 32.0:
        if allow_byok and not offline_only:
            return PlannerProfile(
                tier=HardwareTier.TIER_24GB_SINGLE,
                provider="byok_cloud",
                model_name="byok-frontier-vlm",
                quant="api",
                kv_quant="api",
                max_ctx=32768,
                vram_budget_gb=0.0,
                supports_vision=True,
            )
        # Blocks Q4_K_M on 24 GB single GPU to prevent +1.88 GB OOM.
        return PlannerProfile(
            tier=HardwareTier.TIER_24GB_SINGLE,
            provider="local_moe",
            model_name="Qwen3-30B-A3B",
            quant="IQ4_XS",
            kv_quant="q8_0",
            max_ctx=8192,
            vram_budget_gb=16.4,
            use_cpu_moe=True,
            supports_vision=False,
        )

    return PlannerProfile(
        tier=HardwareTier.TIER_32GB_PLUS,
        provider="local_moe",
        model_name="Qwen3-30B-A3B",
        quant="Q4_K_M",
        kv_quant="q8_0",
        max_ctx=16384,
        vram_budget_gb=round(vram_gb, 1),
        split_mode=True,
        supports_vision=False,
    )


@dataclass(frozen=True, slots=True)
class EscalationPlan:
    mode: EscalationMode
    subgoals: tuple[str, ...]
    preferred_tools: tuple[str, ...]
    recovery_action: str
    raw_response: str


class MultimodalEscalator:
    def __init__(
        self,
        profile: PlannerProfile,
        transport_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        api_url: str = "",
        api_key: str = "",
        *,
        allow_localhost: bool = False,
    ) -> None:
        self.profile = profile
        self.transport_fn = transport_fn
        self.api_url = api_url.strip()
        self.api_key = api_key.strip()
        self.allow_localhost = allow_localhost

    def build_step0_payload(
        self, goal: str, available_tools: Sequence[str]
    ) -> dict[str, Any]:
        tools = ", ".join(available_tools) if available_tools else "none"
        prompt = f"Step 0 decomposition.\nGoal: {goal}\nTools: {tools}\n{_JSON_SPEC}"
        return {
            "model": self.profile.model_name,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }

    def build_stuck_payload(
        self, goal: str, visual_delta: VisualDeltaPacket
    ) -> dict[str, Any]:
        if not self.profile.supports_vision:
            raise ValueError(
                f"Planner {self.profile.model_name!r} does not support vision; "
                "2-strike visual stall recovery requires a vision-capable planner."
            )
        if visual_delta is None or not (
            visual_delta.before_crop_b64 or visual_delta.after_crop_b64
        ):
            raise ValueError(
                "2-strike visual stall requires before/after crop evidence."
            )
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Visual stall recovery.\nGoal: {goal}\n"
                    f"failed_bbox={visual_delta.failed_bbox}\n"
                    f"ocr_hint={visual_delta.ocr_hint}\n"
                    f"state_hash={visual_delta.state_hash}\n{_JSON_SPEC}"
                ),
            }
        ]
        for crop in (visual_delta.before_crop_b64, visual_delta.after_crop_b64):
            if crop:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{crop}"},
                    }
                )
        return {
            "model": self.profile.model_name,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": content}],
            "response_format": {"type": "json_object"},
        }

    def _post_openai(self, payload: dict[str, Any]) -> dict[str, Any]:
        safe_url = _validate_api_url(self.api_url, allow_localhost=self.allow_localhost)
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "CoAct1/1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            safe_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        opener = urllib.request.build_opener(_NoRedirectHandler)
        try:
            with opener.open(req, timeout=60) as resp:
                raw = resp.read(_MAX_RESPONSE_BYTES + 1)
                if len(raw) > _MAX_RESPONSE_BYTES:
                    raise RuntimeError("Escalation API response exceeded 1 MiB limit.")
                body = json.loads(raw.decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Escalation API request failed: {exc}") from exc
        if not isinstance(body, dict):
            raise RuntimeError("Escalation API returned non-object JSON payload.")
        return body

    @staticmethod
    def _extract_text(response: dict[str, Any]) -> str:
        if not isinstance(response, dict):
            return ""
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message", {})
            if isinstance(msg, dict) and msg.get("content") is not None:
                return str(msg["content"])
        val = response.get("content") or response.get("text")
        return "" if val is None else str(val)

    @staticmethod
    def _as_str_tuple(value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, list):
            raise ValueError("Expected JSON array for list field.")
        return tuple(str(x) for x in value if x is not None)

    @classmethod
    def _parse_plan(cls, mode: EscalationMode, raw_text: str) -> EscalationPlan:
        match = _FENCE_RE.search(raw_text)
        candidate = match.group(1) if match else raw_text.strip()
        try:
            data = json.loads(candidate)
            if not isinstance(data, dict):
                raise ValueError("JSON root must be an object")
            subgoals = cls._as_str_tuple(data.get("subgoals"))
            tools = cls._as_str_tuple(data.get("preferred_tools"))
            raw_rec = data.get("recovery_action")
            recovery = "" if raw_rec is None else str(raw_rec)
            return EscalationPlan(mode, subgoals, tools, recovery, raw_text)
        except (json.JSONDecodeError, ValueError, TypeError):
            fallback = "replan_from_scratch" if mode == "step0" else "retry_alt_bbox"
            return EscalationPlan(mode, (), (), fallback, raw_text)

    def escalate(
        self,
        goal: str,
        visual_delta: VisualDeltaPacket | None = None,
        available_tools: Sequence[str] = (),
    ) -> EscalationPlan:
        mode: EscalationMode = "stuck" if visual_delta is not None else "step0"
        payload = (
            self.build_stuck_payload(goal, visual_delta)
            if visual_delta is not None
            else self.build_step0_payload(goal, available_tools)
        )
        if self.transport_fn is not None:
            response = self.transport_fn(payload)
        elif self.api_url:
            response = self._post_openai(payload)
        else:
            raise ValueError("Either transport_fn or api_url must be configured.")
        return self._parse_plan(mode, self._extract_text(response))
