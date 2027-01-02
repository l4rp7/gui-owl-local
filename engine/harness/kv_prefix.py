"""KV-cache-stable prompt prefix manager and System-1 CoT-skip controller."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import re
from typing import Any, Literal, Mapping, Sequence

GoalComplexity = Literal["simple", "vague", "multi_app"]

_VOLATILE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "iso_timestamp",
        re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?\b"),
    ),
    ("unix_epoch", re.compile(r"\b1[5-9]\d{8}(?:\d{3})?(?:\.\d+)?\b")),
    ("uuid", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
)


class CoTMode(StrEnum):
    """Reasoning budget mode selected per harness step."""

    SKIP_COT = "skip_cot"
    FULL_COT = "full_cot"
    ESCALATE_STEP0 = "escalate_step0"
    ESCALATE_STUCK = "escalate_stuck"


_COT_DIRECTIVES: dict[CoTMode, str] = {
    CoTMode.SKIP_COT: "MODE:SKIP_COT Emit only the single tool JSON call.",
    CoTMode.FULL_COT: "MODE:FULL_COT Reason briefly, then emit one tool JSON call.",
    CoTMode.ESCALATE_STEP0: "MODE:ESCALATE_STEP0 Plan the workflow first, then emit one tool JSON call.",
    CoTMode.ESCALATE_STUCK: "MODE:ESCALATE_STUCK Diagnose why progress stalled, then try a new tool call.",
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _assert_no_volatile(text: str, field_name: str) -> None:
    """Reject timestamps, modern Unix epochs, and UUIDs inside the static prefix."""
    for label, pattern in _VOLATILE_PATTERNS:
        match = pattern.search(text)
        if match:
            raise ValueError(f"Volatile {label} disallowed in {field_name}: {match.group(0)!r}")


def _tool_sort_key(schema: Mapping[str, Any]) -> str:
    fn = schema.get("function")
    if isinstance(fn, Mapping) and "name" in fn:
        return str(fn["name"])
    return str(schema.get("name", ""))


@dataclass(frozen=True, slots=True)
class PromptBundle:
    """Separated immutable prefix and per-step dynamic suffix."""

    static_prefix: str
    dynamic_suffix: str
    prefix_sha256: str
    cot_mode: CoTMode

    @property
    def full_prompt(self) -> str:
        return f"{self.static_prefix}\n\n{self.dynamic_suffix}"


class KVPrefixManager:
    """Keeps system prompt and sorted tool schemas byte-identical for KV reuse."""

    def __init__(
        self,
        system_prompt: str,
        tool_schemas: Sequence[Mapping[str, Any]],
        *,
        strict_hash: bool = True,
        max_history_entries: int = 20,
    ) -> None:
        if max_history_entries < 1:
            raise ValueError("max_history_entries must be >= 1")
        _assert_no_volatile(system_prompt, "system_prompt")
        canonical_tools = json.dumps(
            sorted(tool_schemas, key=_tool_sort_key),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        _assert_no_volatile(canonical_tools, "tool_schemas")

        self._static_prefix: str = f"<SYSTEM>\n{system_prompt.strip()}\n</SYSTEM>\n<TOOLS>\n{canonical_tools}\n</TOOLS>"
        self._prefix_sha256: str = _sha256(self._static_prefix)
        self._strict_hash = strict_hash
        self._max_history_entries = max_history_entries
        self.prefix_cache_hits: int = 0
        self.prefix_cache_misses: int = 0

    @property
    def static_prefix(self) -> str:
        return self._static_prefix

    @property
    def prefix_sha256(self) -> str:
        return self._prefix_sha256

    def _verify_prefix_hash(self) -> None:
        if _sha256(self._static_prefix) == self._prefix_sha256:
            self.prefix_cache_hits += 1
            return
        self.prefix_cache_misses += 1
        if self._strict_hash:
            raise RuntimeError("Static KV prefix integrity violation: SHA-256 mismatch.")

    def build_prompt(
        self,
        goal: str,
        observation: str,
        history: Sequence[Mapping[str, Any] | str],
        cot_mode: CoTMode = CoTMode.FULL_COT,
    ) -> PromptBundle:
        """Assemble a cache-stable PromptBundle with bounded history tail."""
        self._verify_prefix_hash()
        bounded_history = history[-self._max_history_entries :]
        lines = [
            f"<GOAL>\n{goal.strip()}\n</GOAL>",
            "<HISTORY>",
            *[
                entry if isinstance(entry, str) else json.dumps(entry, sort_keys=True, separators=(",", ":"))
                for entry in bounded_history
            ],
            "</HISTORY>",
            f"<OBSERVATION>\n{observation.strip()}\n</OBSERVATION>",
            _COT_DIRECTIVES[cot_mode],
        ]
        return PromptBundle(
            static_prefix=self._static_prefix,
            dynamic_suffix="\n".join(lines),
            prefix_sha256=self._prefix_sha256,
            cot_mode=cot_mode,
        )

    def llama_cpp_payload(
        self,
        prompt_bundle: PromptBundle,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        stop: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Build a llama.cpp completion payload with KV reuse and no slot I/O."""
        return {
            "prompt": prompt_bundle.full_prompt,
            "cache_prompt": True,
            "n_predict": max_tokens,
            "temperature": temperature,
            "stop": list(stop),
        }


@dataclass(slots=True)
class System1CoTController:
    """MiniSkydive-style controller that skips CoT on routine System-1 steps."""

    stuck_threshold: int = 2
    cot_skipped_steps: int = 0
    cot_full_steps: int = 0

    def __post_init__(self) -> None:
        if self.stuck_threshold < 1:
            raise ValueError("stuck_threshold must be >= 1")

    def decide(
        self,
        *,
        step_idx: int,
        goal_complexity: GoalComplexity,
        consecutive_unchanged: int = 0,
        last_tool_status: str = "ok",
        has_confident_target: bool = True,
    ) -> CoTMode:
        """Select CoTMode and update skipped vs. full-CoT counters."""
        status = last_tool_status.strip().lower()
        if step_idx == 0 and goal_complexity in ("vague", "multi_app"):
            self.cot_full_steps += 1
            return CoTMode.ESCALATE_STEP0
        if consecutive_unchanged >= self.stuck_threshold or status not in ("", "none", "ok", "success"):
            self.cot_full_steps += 1
            return CoTMode.ESCALATE_STUCK
        if goal_complexity == "simple" and has_confident_target:
            self.cot_skipped_steps += 1
            return CoTMode.SKIP_COT
        self.cot_full_steps += 1
        return CoTMode.FULL_COT

    @property
    def cot_skip_rate(self) -> float:
        total = self.cot_skipped_steps + self.cot_full_steps
        return self.cot_skipped_steps / total if total else 0.0
