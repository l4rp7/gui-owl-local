"""Group-Level Gap Detection across sessions (inspired by arXiv:2612.50973)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Literal

FailureKind = Literal[
    "STUCK_2STRIKE",
    "GUI_FALLBACK",
    "ZOOM_LOW_CONF",
    "TOOL_ERROR",
    "GATE_BLOCKED",
]
RecommendationKind = Literal[
    "PROMOTE_TO_L1_TOOL",
    "PROMOTE_TO_L0_UIFSM",
    "REFINE_ZOOMCLICK_PROMPT",
    "MONITOR",
]

_DEFAULT_RUBRIC_CRITERIA: tuple[str, ...] = (
    "Flag recurring cross-session failures (>=2 distinct sessions and >=3 total events).",
    "Promote repeated GUI_FALLBACK failures on the same domain to a deterministic L1 API/tool.",
    "Promote repeated STUCK_2STRIKE loops on stable UI hashes to a Conflict-Gated L0 UI-FSM rule.",
    "Flag recurring ZOOM_LOW_CONF misses (<0.60) for tighter ZoomClick prompt or crop tuning.",
)


@dataclass(frozen=True, slots=True)
class GapEvent:
    """Single observed execution gap or stall event."""

    session_id: str
    ts_epoch: float
    app_id: str
    domain: str
    ui_hash: str
    failure_kind: FailureKind
    goal: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class GapCluster:
    """Aggregated cross-session failure pattern surfaced by the rubric."""

    signature: str
    failure_kind: FailureKind
    app_id: str
    domain: str
    count: int
    distinct_sessions: int
    sample_goals: tuple[str, ...]
    recommendation: RecommendationKind


def _recommend(failure_kind: FailureKind) -> RecommendationKind:
    if failure_kind == "GUI_FALLBACK":
        return "PROMOTE_TO_L1_TOOL"
    if failure_kind == "STUCK_2STRIKE":
        return "PROMOTE_TO_L0_UIFSM"
    if failure_kind == "ZOOM_LOW_CONF":
        return "REFINE_ZOOMCLICK_PROMPT"
    return "MONITOR"


class GroupGapDetector:
    """Cross-session failure aggregator backed by JSONL log + editable plain-text rubric."""

    def __init__(
        self,
        storage_dir: str | Path,
        *,
        min_sessions: int = 2,
        min_events: int = 3,
        rubric_criteria: tuple[str, ...] = _DEFAULT_RUBRIC_CRITERIA,
    ) -> None:
        if min_sessions < 1 or min_events < 1:
            raise ValueError("min_sessions and min_events must be >= 1.")
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.storage_dir / "gap_events.jsonl"
        self.rubric_path = self.storage_dir / "gap_rubric.md"
        self.min_sessions = min_sessions
        self.min_events = min_events
        self.rubric_criteria = list(rubric_criteria)

    def record(self, event: GapEvent) -> None:
        """Append one GapEvent to the persistent JSONL log."""
        line = json.dumps(asdict(event), sort_keys=True, separators=(",", ":"))
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def record_task_result(
        self,
        session_id: str,
        goal: str,
        result: Any,
        *,
        app_id: str = "desktop",
        domain: str = "",
    ) -> int:
        """Extract and record gap events from a TaskRunResult."""
        logged = 0
        now = time.time()
        for outcome in getattr(result, "outcomes", ()):
            ui_hash = getattr(getattr(outcome, "gate", None), "ui_hash", "") or ""
            status = getattr(outcome, "status", "")
            if status == "ESCALATED" and getattr(outcome, "visual_delta", None) is not None:
                self.record(
                    GapEvent(
                        session_id=session_id,
                        ts_epoch=now,
                        app_id=app_id,
                        domain=domain,
                        ui_hash=ui_hash,
                        failure_kind="STUCK_2STRIKE",
                        goal=goal,
                        detail=str(outcome.action.get("reason", "")),
                    )
                )
                logged += 1
            elif status == "GUI_FALLBACK":
                self.record(
                    GapEvent(
                        session_id=session_id,
                        ts_epoch=now,
                        app_id=app_id,
                        domain=domain or str(outcome.action.get("target_url", "")),
                        ui_hash=ui_hash,
                        failure_kind="GUI_FALLBACK",
                        goal=goal,
                        detail=str(outcome.action.get("reason", "")),
                    )
                )
                logged += 1
            elif status == "GATE_BLOCKED":
                self.record(
                    GapEvent(
                        session_id=session_id,
                        ts_epoch=now,
                        app_id=app_id,
                        domain=domain,
                        ui_hash=ui_hash,
                        failure_kind="GATE_BLOCKED",
                        goal=goal,
                        detail=str(outcome.action.get("reason", "")),
                    )
                )
                logged += 1
        return logged

    def load_events(self) -> list[GapEvent]:
        """Load all persisted GapEvents, skipping corrupt lines safely."""
        if not self.events_path.exists():
            return []
        events: list[GapEvent] = []
        for line in self.events_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                events.append(GapEvent(**raw))
            except (json.JSONDecodeError, TypeError, KeyError):
                continue
        return events

    def detect_gaps(self) -> tuple[GapCluster, ...]:
        """Cluster cross-session failures that exceed the rubric thresholds."""
        buckets: dict[tuple[str, str, str], list[GapEvent]] = defaultdict(list)
        for ev in self.load_events():
            key = (ev.failure_kind, ev.app_id, ev.domain or ev.ui_hash)
            buckets[key].append(ev)

        clusters: list[GapCluster] = []
        for (kind, app_id, scope), evs in buckets.items():
            sessions = {e.session_id for e in evs}
            if len(sessions) >= self.min_sessions and len(evs) >= self.min_events:
                goals = tuple(dict.fromkeys(e.goal for e in evs))[:3]
                clusters.append(
                    GapCluster(
                        signature=f"{kind}:{app_id}:{scope}",
                        failure_kind=kind,  # type: ignore[arg-type]
                        app_id=app_id,
                        domain=scope,
                        count=len(evs),
                        distinct_sessions=len(sessions),
                        sample_goals=goals,
                        recommendation=_recommend(kind),  # type: ignore[arg-type]
                    )
                )
        clusters.sort(key=lambda c: (-c.distinct_sessions, -c.count, c.signature))
        return tuple(clusters)

    def sync_rubric_markdown(self) -> Path:
        """Write/update the human-editable plain-text gap rubric with current clusters."""
        clusters = self.detect_gaps()
        lines = [
            "# GUI-Owl-Local Group-Level Gap Rubric",
            "",
            "## Active Rubric Criteria (Human-Editable)",
        ]
        for rule in self.rubric_criteria:
            lines.append(f"- {rule}")
        lines.extend(["", f"## Detected Cross-Session Gaps ({len(clusters)})"])
        if not clusters:
            lines.append("- None above threshold yet.")
        else:
            for c in clusters:
                lines.append(
                    f"- **{c.signature}** | sessions={c.distinct_sessions}, "
                    f"events={c.count} | action=`{c.recommendation}` | "
                    f"examples={'; '.join(c.sample_goals)}"
                )
        self.rubric_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return self.rubric_path
