"""Task-level thought graph: the executive memory of one conversation.

A thought records one sub-problem the agent worked on (what it tried, what came out of it)
and stays in the prompt as long as it is useful. Two maintenance operations keep the graph
small without losing the dependency structure of the work:

* **FOLD** — a resolved sub-trajectory (two or more resolved thoughts) collapses into one
  summary thought that keeps the chain, not the individual steps.
* **FLUSH** — a low-utility thought is replaced by a one-line form (sub-problem and outcome,
  no action detail).

Pruning only removes thoughts nothing else depends on; summaries are scored above raw work.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

STATUS_OPEN = "open"
STATUS_RESOLVED = "resolved"
KIND_WORK = "work"
KIND_SUMMARY = "summary"

_STATUSES = {STATUS_OPEN, STATUS_RESOLVED}

_WS = re.compile(r"\s+")


def _clean(value: Any, limit: int) -> str:
    if value is None:
        return ""
    text = _WS.sub(" ", str(value)).strip()
    return text[:limit].rstrip()


_REF_PLACEHOLDERS = frozenset({"path:line", "...", "…"})


def _refs(value: Any, limit: int = 4) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return ()
    cleaned: list[str] = []
    for item in value:
        text = _clean(item, 100)
        if text and text not in cleaned and text.lower() not in _REF_PLACEHOLDERS:
            cleaned.append(text)
    return tuple(cleaned[:limit])


@dataclass(frozen=True)
class Thought:
    """One unit of task memory."""

    id: str
    subproblem: str
    action: str = ""
    outcome: str = ""
    status: str = STATUS_OPEN
    kind: str = KIND_WORK
    utility: float = 0.5
    turn: int = 0
    created_at: float = 0.0
    covers: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()

    @property
    def resolved(self) -> bool:
        return self.status == STATUS_RESOLVED

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "subproblem": self.subproblem,
            "action": self.action,
            "outcome": self.outcome,
            "status": self.status,
            "kind": self.kind,
            "utility": round(self.utility, 3),
            "turn": self.turn,
            "created_at": self.created_at,
            "covers": list(self.covers),
            "refs": list(self.refs),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Thought | None:
        if not isinstance(raw, Mapping):
            return None
        thought_id = _clean(raw.get("id"), 24)
        subproblem = _clean(raw.get("subproblem"), 240)
        if not thought_id or not subproblem:
            return None
        status = _clean(raw.get("status"), 16).lower()
        kind = _clean(raw.get("kind"), 16).lower()
        try:
            utility = max(0.0, min(1.0, float(raw.get("utility", 0.5))))
        except (TypeError, ValueError):
            utility = 0.5
        try:
            turn = max(0, int(raw.get("turn", 0)))
        except (TypeError, ValueError):
            turn = 0
        try:
            created_at = float(raw.get("created_at", 0.0))
        except (TypeError, ValueError):
            created_at = 0.0
        covers = raw.get("covers")
        return cls(
            id=thought_id,
            subproblem=subproblem,
            action=_clean(raw.get("action"), 400),
            outcome=_clean(raw.get("outcome"), 400),
            status=status if status in _STATUSES else STATUS_OPEN,
            kind=KIND_SUMMARY if kind == KIND_SUMMARY else KIND_WORK,
            utility=utility,
            turn=turn,
            created_at=created_at,
            covers=_refs(covers, limit=12),
            refs=_refs(raw.get("refs")),
        )

    def compact(self, *, max_chars: int) -> Thought:
        """FLUSH: keep the sub-problem and the outcome, drop the action narration."""
        budget = max(60, max_chars)
        head = _clean(self.subproblem, max(24, budget // 3))
        tail = _clean(self.outcome or self.action, max(40, budget - len(head) - 6))
        return replace(
            self,
            subproblem=head,
            action="",
            outcome=tail,
            utility=round(self.utility * 0.6, 3),
        )

    def render(self, *, max_chars: int = 220) -> str:
        label = "summary" if self.kind == KIND_SUMMARY else ("done" if self.resolved else "open")
        body = self.subproblem
        if self.outcome:
            body = f"{body} -> {self.outcome}"
        elif self.action:
            body = f"{body} :: {self.action}"
        line = f"- {label}: {body}"
        refs = f" [{', '.join(self.refs[:2])}]" if self.refs else ""
        return (line[:max(80, max_chars - len(refs))] + refs).strip()


def next_id(thoughts: Iterable[Thought]) -> str:
    highest = 0
    for thought in thoughts:
        suffix = thought.id[1:]
        if thought.id.startswith("t") and suffix.isdigit():
            highest = max(highest, int(suffix))
    return f"t{highest + 1}"


def coerce_thought(raw: Mapping[str, Any], *, turn: int, now: float, max_chars: int) -> Thought | None:
    """Validate one model-authored thought; None when it carries no usable content."""
    if not isinstance(raw, Mapping):
        return None
    subproblem = _clean(raw.get("subproblem") or raw.get("question") or raw.get("goal"), 240)
    outcome = _clean(raw.get("outcome") or raw.get("result"), 400)
    action = _clean(raw.get("action") or raw.get("attempt"), 400)
    if not subproblem or not (outcome or action):
        return None
    status = _clean(raw.get("status"), 16).lower()
    if status not in _STATUSES:
        status = STATUS_RESOLVED if outcome else STATUS_OPEN
    return Thought(
        id="",
        subproblem=subproblem[:max_chars],
        action=action,
        outcome=outcome,
        status=status,
        turn=turn,
        created_at=now,
        refs=_refs(raw.get("refs") or raw.get("evidence")),
    )


def apply_operations(
    thoughts: Sequence[Thought],
    operations: Mapping[str, Any],
    *,
    turn: int,
    now: float,
    max_chars: int,
) -> tuple[list[Thought], dict[str, int]]:
    """Apply one curation round (add / fold / flush / drop); returns the new graph and counts."""
    current: dict[str, Thought] = {thought.id: thought for thought in thoughts}
    stats = {"added": 0, "folded": 0, "flushed": 0, "dropped": 0}

    for raw in _as_list(operations.get("add")):
        thought = coerce_thought(raw, turn=turn, now=now, max_chars=max_chars)
        if thought is None:
            continue
        thought = replace(thought, id=next_id(current.values()))
        current[thought.id] = thought
        stats["added"] += 1

    for raw in _as_list(operations.get("fold")):
        stats["folded"] += _fold(current, raw, turn=turn, now=now, max_chars=max_chars)

    for thought_id in _as_list(operations.get("flush")):
        thought = current.get(_clean(thought_id, 24))
        if thought is not None and thought.kind != KIND_SUMMARY:
            current[thought.id] = thought.compact(max_chars=max_chars)
            stats["flushed"] += 1

    for thought_id in _as_list(operations.get("drop")):
        if current.pop(_clean(thought_id, 24), None) is not None:
            stats["dropped"] += 1

    return list(current.values()), stats


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _fold(
    current: dict[str, Thought], raw: Mapping[str, Any], *, turn: int, now: float, max_chars: int,
) -> int:
    if not isinstance(raw, Mapping):
        return 0
    ids = [
        item for item in _refs(raw.get("ids"), limit=8)
        if item in current and current[item].status == STATUS_RESOLVED
    ]
    if len(ids) < 2:
        return 0
    children = [current.pop(thought_id) for thought_id in ids]
    covered = list(ids)
    for child in children:
        covered.extend(item for item in child.covers if item not in covered)
    subproblem = _clean(raw.get("subproblem") or raw.get("title"), 240) or " + ".join(
        child.subproblem for child in children[:3])
    summary = _clean(raw.get("summary") or raw.get("outcome"), 400)
    if not summary:
        summary = "; ".join(child.outcome or child.subproblem for child in children[:3])
    folded = Thought(
        id=next_id(current.values()),
        subproblem=subproblem[:max_chars],
        outcome=summary[:max_chars],
        status=STATUS_RESOLVED,
        kind=KIND_SUMMARY,
        utility=min(1.0, max(child.utility for child in children) + 0.1),
        turn=turn,
        created_at=now,
        covers=tuple(covered[:12]),
    )
    current[folded.id] = folded
    return 1


def prune(thoughts: Sequence[Thought], limit: int) -> list[Thought]:
    """Keep the *limit* most useful thoughts; summaries outrank raw steps at equal utility."""
    if len(thoughts) <= limit:
        return list(thoughts)

    def score(item: Thought) -> tuple[float, float, int]:
        bonus = 0.25 if item.status == STATUS_OPEN else 0.0
        bonus += 0.15 if item.kind == KIND_SUMMARY else 0.0
        return (item.utility + bonus, item.created_at, item.turn)

    kept = sorted(thoughts, key=score, reverse=True)[:limit]
    return sorted(kept, key=lambda item: item.turn)


def render_lines(thoughts: Sequence[Thought], *, limit: int, max_chars: int = 220) -> list[str]:
    """Open work first, then recent resolved work and summaries."""
    ordered = sorted(
        thoughts,
        key=lambda item: (item.resolved, -item.turn),
    )
    return [thought.render(max_chars=max_chars) for thought in ordered[:limit]]
