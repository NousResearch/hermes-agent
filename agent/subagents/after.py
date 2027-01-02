"""Start after: a ``delegate_task`` task that waits for other tasks and starts with their results.

A source is a task of the same call (its 0-based number) or a subagent of this conversation that is still running (its
id). The waiting child is built and listed like any other, but its worker thread only waits: no credential, no
workspace and no model call until every source completed. A source that failed, was stopped or did not finish ends the
wait, and the task reports why it never started; that in turn ends the tasks waiting for it. The parent still gets
every source's result the usual way.

A background call takes one slot of ``delegation.max_concurrent_children``, but not while all that is left of it only
waits (``holds_slot``): its first task to wake takes one like a new dispatch, or waits until one is free. So whatever a
task waits for never finds the slots held by tasks that wait for it.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

_POLL_S = 0.25  # how soon a waiting child notices that it was stopped or that a slot came free
_SLOT = "a free slot (delegation.max_concurrent_children)"


@dataclass
class Outcome:
    """How one child ended; set once, by whoever settles it."""

    settled: threading.Event = field(default_factory=threading.Event)
    entry: dict[str, Any] = field(default_factory=dict)
    readers: list[Any] = field(default_factory=list)  # waiting children that start with files of its worktree
    tree: Optional[dict[str, Any]] = None  # what became of that worktree, once it was given up
    tree_lock: Any = field(default_factory=threading.RLock)  # over the two above, and while it is given up


@dataclass
class Source:
    label: str  # how the parent named it, and its goal
    outcome: Outcome


@dataclass
class Waiting:
    """What one child waits for (``child._delegate_after``)."""

    sources: list[Source]
    started: bool = False

    def pending(self) -> list[str]:
        return [] if self.started else [s.label for s in self.sources if not s.outcome.settled.is_set()] or [_SLOT]


def of(child: Any) -> Optional[Waiting]:
    waiting = getattr(child, "_delegate_after", None)
    return waiting if isinstance(waiting, Waiting) else None


def sources_key(child: Any) -> tuple:
    waiting = of(child)
    return tuple(sorted(id(s.outcome) for s in waiting.sources)) if waiting else ()


def pending_of(child: Any) -> list[str]:
    """What *child* still waits for; empty when it does not wait (any more)."""
    waiting = of(child)
    return waiting.pending() if waiting else []


def track(child: Any) -> None:
    """Make *child* something a later task can wait for; whoever runs it reports its end with :func:`publish`."""
    if not isinstance(getattr(child, "_delegate_outcome", None), Outcome):
        child._delegate_outcome = Outcome()


def holds_slot(children: tuple) -> bool:
    """Whether a background unit of these children takes a slot: not while all its unfinished ones only wait."""
    left = [c for c in children if not (isinstance(o := getattr(c, "_delegate_outcome", None), Outcome) and o.settled.is_set())]
    return not left or not all(pending_of(c) for c in left)


def _copied(value: Any) -> Any:
    """Own dicts and lists, same leaves: an entry is changed in its containers only, and a leaf may not be copyable."""
    if isinstance(value, dict):
        return {k: _copied(v) for k, v in value.items()}
    return [_copied(v) for v in value] if isinstance(value, list) else value


def publish(child: Any, entry: dict[str, Any]) -> None:
    """Record how *child* ended for the tasks that wait for it. The first report stands, as a copy: the caller's entry
    is cut down for the parent afterwards."""
    outcome = getattr(child, "_delegate_outcome", None)
    if isinstance(outcome, Outcome) and not outcome.settled.is_set():
        outcome.entry = _copied(entry)
        outcome.settled.set()


def _running(subagent_id: str, parent_agent: Any) -> Optional[Source]:
    from agent.subagents.registry import _active_subagents, _active_subagents_lock, _owns_subagent_record
    with _active_subagents_lock:
        record = _active_subagents.get(subagent_id)
    if record is None or not _owns_subagent_record(record, parent_agent):
        return None
    outcome = getattr(record.get("agent"), "_delegate_outcome", None)
    return Source(f"{subagent_id} ({record.get('goal')})", outcome) if isinstance(outcome, Outcome) else None


def _circle(edges: list[list[int]]) -> Optional[list[int]]:
    """Tasks that wait for each other, in order, or None."""
    done: set[int] = set()

    def walk(i: int, path: list[int]) -> Optional[list[int]]:
        if i in path:
            return [*path[path.index(i):], i]
        if i in done:
            return None
        found = next((c for j in edges[i] if (c := walk(j, [*path, i]))), None)
        done.add(i)
        return found

    return next((c for i in range(len(edges)) if (c := walk(i, []))), None)


def resolve(task_list: list[dict[str, Any]], parent_agent: Any) -> tuple[list[list[Any]], Optional[str]]:
    """Each task's sources, a task number (int) or a running :class:`Source`, or an error for the whole call."""
    resolved: list[list[Any]] = []
    for i, task in enumerate(task_list):
        raw = task.get("after")
        raw = [] if raw is None else raw if isinstance(raw, list) else [raw]
        sources: list[Any] = []
        for name in dict.fromkeys(str(v).strip() for v in raw):
            if name.isdecimal() and int(name) < len(task_list):
                sources.append(int(name))
            elif source := _running(name, parent_agent):
                sources.append(source)
            else:
                return [], (f"Task {i} waits for '{name}', which is neither a task of this call (0 to "
                            f"{len(task_list) - 1}) nor a running subagent of yours. No subagent was started. A finished "
                            "subagent's result is already with you: put what matters in the task's context.")
        resolved.append(sources)
    if circle := _circle([[s for s in sources if isinstance(s, int)] for sources in resolved]):
        return [], (f"These tasks wait for each other, so none could start: {' -> '.join(map(str, circle))}. "
                    "No subagent was started.")
    return resolved, None


def attach(resolved: list[list[Any]], task_list: list[dict[str, Any]], children: list[tuple],
           refused: list[dict[str, Any]]) -> None:
    """Give every built child its outcome and, when its task waits, what it waits for. A task its backend refused has
    no child: whatever waits for it learns that at once."""
    outcomes = {i: Outcome() for i, _, _ in children}
    for entry in refused:
        outcome = outcomes[entry["task_index"]] = Outcome(entry=entry)
        outcome.settled.set()
    for i, _, child in children:
        child._delegate_outcome = outcomes[i]
        if resolved[i]:
            child._delegate_after = Waiting([
                Source(f"task {s} ({task_list[s]['goal']})", outcomes[s]) if isinstance(s, int) else s
                for s in resolved[i]])


def _why_not(source: Source) -> Optional[str]:
    """Why a settled source cannot start the next task; None when it completed."""
    from agent.subagents.progress import describe_subagent_failure  # progress -> registry -> this module
    entry = source.outcome.entry
    status, reason = entry.get("status"), entry.get("exit_reason") or "completed"
    if status == "completed" and reason == "completed":
        return None
    label = source.label if len(source.label) <= 120 else source.label[:119] + "…"
    if status in ("interrupted", "cancelled") and not entry.get("not_started"):
        return f"{label} was stopped"
    detail = describe_subagent_failure(entry.get("failure_reason"), entry.get("error"))
    return f"{label} {'did not finish' if status == 'completed' else 'did not succeed'}" + (f": {detail}" if detail else "")


def wait(child: Any) -> Optional[str]:
    """Block until everything *child* waits for completed and its call has a slot, then put the results in its context.
    Returns why it must not start, or None. Nothing to wait for returns at once."""
    from agent.subagents.background import claim_slot  # background -> this module
    from agent.subagents.config import _get_max_async_children
    waiting = of(child)
    if waiting is None:
        return None
    while True:
        if (getattr(child, "_delegate_stop_requested", False) is True
                or getattr(child, "_interrupt_requested", False) is True):
            return "Stopped while it waited for another task; it never started."
        settled = [s for s in waiting.sources if s.outcome.settled.is_set()]
        if why := next(filter(None, map(_why_not, settled)), None):
            return f"Never started, because {why}"
        if len(settled) < len(waiting.sources):
            next(s for s in waiting.sources if not s.outcome.settled.is_set()).outcome.settled.wait(_POLL_S)
        elif claim_slot(child, waiting, _get_max_async_children()):
            break
        else:
            time.sleep(_POLL_S)
    context = getattr(child, "_delegate_context", None)
    child._delegate_context = "\n\n".join(filter(None, [context, _results(waiting.sources, child)]))
    return None


def _results(sources: list[Source], child: Any) -> str:
    """The sources' reports, framed like the ones a parent receives: information, never the user's words."""
    from agent.completion_notices.rendering import _frame_subagent_text
    from agent.subagents.results import _apply_summary_budget
    from agent.subagents.routes import child_profile_scope
    entries = [dict(s.outcome.entry) for s in sources]
    with child_profile_scope(child):  # its limits, and its own copy of a report too long for them
        _apply_summary_budget(entries, child)
    parts = ["RESULTS OF THE TASKS THIS ONE WAITED FOR:"]
    for source, entry in zip(sources, entries):
        facts = {k: entry[k] for k in ("checks", "worktree") if entry.get(k)}
        parts.append(f"{source.label}:\n{_frame_subagent_text(entry.get('summary') or '')}"
                     + (f"\nRecorded by Hermes: {json.dumps(facts, ensure_ascii=False)}" if facts else ""))
    return "\n\n".join(parts)
