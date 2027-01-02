"""Steer, stop or look at many subagents at once: a task ``group``, or every child of one delegate_task call.

The target goes where a single child's id goes (``subagent_id``). An exact child id always wins over a group of the
same name. Each child keeps its own outcome, so "stop the group" never reads as done while one of them was missed."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Optional

from agent.subagents.auto_resume import owed_records
from agent.subagents.progress import _quiet
from agent.subagents.registry import (
    _active_subagents, _active_subagents_lock, _list_payload, _owns_subagent_record, _recent_subagents,
    _stop_requested, control_child, delegation_ids,
)
from tools.registry import tool_error

_FULL_ROWS = 12  # up to here `list` gives every child in full; above, one line each for what needs a look
_LINES = 15  # children named per state in the condensed list
_SILENT_S = 120.0  # no model token, tool step or heartbeat for this long

_UNREAD = ("The session store did not answer: children waiting to resume may be missing here and may still resume. "
           "Stop it again.")
_OUTCOME_NOTES = {
    "queued": "queued: each sees the message after its current tool calls; if it ends first, its result says so.",
    "interrupt_requested": "interrupt_requested: each stops at its next step and its partial result still arrives.",
    "will_not_start": "will_not_start: it had not started and never will.",
    "will_not_resume": "will_not_resume: it was waiting to resume by itself and no longer will; its worktree is no "
                       "longer kept.",
    "waiting_to_resume": "waiting_to_resume: NOT steered. It is stopped and resumes by itself; steer it once it runs.",
    "not_started_yet": "not_started_yet: NOT steered. Steer it once action='list' shows it running.",
    "too_late": "too_late: it was finishing and did not take this.",
    "already_finished": "already_finished: nothing to do; action='continue' gives a finished child a follow-up.",
    "stop_unconfirmed": "stop_unconfirmed: the session store did not answer, so it may still run. Stop it again.",
}


def _matches(record: dict[str, Any], target: str) -> bool:
    return target == record.get("group") or target in delegation_ids(record)


def _members(target: str, parent_agent: Any, owed: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """This conversation's children of *target* in task order: the live ones, the ones in *owed* (waiting to resume:
    only their stored rows know them after a restart), and the finished ones of the same calls. Empty when
    nothing is known under *target*."""
    with _active_subagents_lock:
        live = {sid: r for sid, r in _active_subagents.items() if _matches(r, target)}
        finished = {sid: r for sid, r in _recent_subagents.items() if sid not in live and _matches(r, target)}
    live = {sid: r for sid, r in live.items() if _owns_subagent_record(r, parent_agent)}
    waiting = {sid: r for sid, r in owed.items() if _matches(r, target)}
    calls = {i for r in live.values() for i in delegation_ids(r)}
    # A group name can be used again by a later call: with one of them live, the older call's finished children are
    # not meant. One that still resumes by itself always is.
    finished = {sid: r for sid, r in finished.items()
                if (not live or calls & delegation_ids(r)) and _owns_subagent_record(r, parent_agent)}
    return sorted({**finished, **waiting, **live}.items(), key=lambda m: (str(m[1].get("delegation_id")), m[1].get("task_index") or 0))


def control_group(action: str, target: str, message: Optional[str], parent_agent: Any, *, by: str) -> Optional[str]:
    """Tool result for steering or stopping every child of *target*; None when *target* is not a group."""
    with _active_subagents_lock:  # one child's own id: its stop must not wait for the store read below
        if target in _active_subagents or target in _recent_subagents:
            return None
    # Read before the live map: a child the scheduler starts in between is then in one of the two.
    owed = owed_records(parent_agent, claimed=True)
    members = _members(target, parent_agent, owed or {})
    if not members:
        return None

    def outcome(sid: str) -> str:
        done = control_child(action, sid, message, parent_agent, by=by)[0]
        return "waiting_to_resume" if action == "steer" and done == "already_finished" and sid in (owed or {}) else done
    # The running ones last: each one that stops frees a slot, which a member still waiting for one would start on.
    outcomes = {sid: outcome(sid) for sid, _record in sorted(members, key=lambda m: m[1].get("status") == "running")}
    children = [{"subagent_id": sid, "task_index": record.get("task_index"), "outcome": outcomes[sid]}
                for sid, record in members]
    counts = Counter(str(child["outcome"]) for child in children)
    return json.dumps({"action": action, "target": target, "count": len(children), "outcomes": dict(counts),
                       "children": children, "note": " ".join([*(_OUTCOME_NOTES[o] for o in counts),
                                                           *([_UNREAD] if owed is None and action == "stop" else [])])},
                      ensure_ascii=False)


# ── One-look status ─────────────────────────────────────────────────────────
def _activity(agent: Any) -> dict[str, Any]:
    with _quiet(None):  # a child still being built has no activity to read
        return agent.get_activity_summary()
    return {}


def _state(row: dict[str, Any], record: dict[str, Any]) -> tuple[str, str, Optional[float]]:
    """``(state, doing, silent seconds)`` of one child; state is queued, waiting, stopping, silent or working."""
    if row["status"] == "waiting_to_resume":
        return "waiting", str(row.get("note") or "waiting to resume"), None
    agent = record.get("agent")
    if row["status"] == "queued":
        return "queued", "not started yet", None
    activity = _activity(agent)
    tool, said = str(activity.get("current_tool") or ""), str(activity.get("last_activity_desc") or "")
    silent = activity.get("seconds_since_activity")
    silent = silent if isinstance(silent, (int, float)) else None
    doing = f"{tool}: {said}" if tool and tool not in said else said or "starting"
    if _stop_requested(agent):
        return "stopping", doing, silent
    if tool == "delegate_task":
        return "waiting", "waiting for its own subagents", silent
    if silent is not None and silent >= _SILENT_S:
        return "silent", doing, silent
    return ("waiting" if said.startswith("waiting for user") else "working"), doing, silent


def _line(row: dict[str, Any]) -> str:
    quiet = f", silent {row['silent_seconds']:.0f}s" if (row.get("silent_seconds") or 0) >= _SILENT_S else ""
    goal = " ".join(str(row.get("goal") or "").split())
    return (f"{row['subagent_id']}" + (f" [{row['group']}]" if row.get("group") else "")
            + f" {row['doing'][:80]}{quiet} | {goal[:70]}{'…' if len(goal) > 70 else ''}")


def list_status(parent_agent: Any, target: str = "") -> str:
    """action='list': every child in full while they are few, else counts and the children that need a look."""
    owed = owed_records(parent_agent) or {}
    payload = _list_payload(parent_agent, owed)
    with _active_subagents_lock:
        records = {row["subagent_id"]: _active_subagents.get(row["subagent_id"]) or {} for row in payload["subagents"]}
        groups = {row["subagent_id"]: (records[row["subagent_id"]] or owed.get(row["subagent_id"]) or {})
                  for row in payload["subagents"]}
    rows = []
    for row in payload["subagents"]:
        sid = row["subagent_id"]
        if target and target != sid and not _matches(groups[sid], target):
            continue
        row["state"], row["doing"], row["silent_seconds"] = _state(row, records[sid])
        rows.append({**row, **({"group": groups[sid]["group"]} if groups[sid].get("group") else {})})
    if target and not rows:
        return tool_error(f"No live subagent, group or delegation '{target}' in this conversation. Use action='list' "
                          "without subagent_id to see all live children.")
    if len(rows) <= _FULL_ROWS:
        return json.dumps({**payload, "count": len(rows), "subagents": rows}, ensure_ascii=False)
    out: dict[str, Any] = {"action": "list", "count": len(rows), "states": dict(Counter(r["state"] for r in rows))}
    if any(r.get("group") for r in rows):
        by_group: dict[str, Counter] = {}
        for r in rows:
            by_group.setdefault(r.get("group") or "(no group)", Counter())[r["state"]] += 1
        out["groups"] = {name: dict(states) for name, states in by_group.items()}
    hidden = 0
    for state in ("silent", "waiting", "stopping", "working"):
        named = sorted((r for r in rows if r["state"] == state), key=lambda r: -(r.get("silent_seconds") or 0))
        if named:
            out[state] = [_line(r) for r in named[:_LINES]]
            hidden += max(0, len(named) - _LINES)
    hidden += out["states"].get("queued", 0)
    out["note"] = (f"{hidden} more are only counted. " if hidden else "") + (
        "action='list' with subagent_id set to a child, a group or a delegation id shows only that.")
    return json.dumps(out, ensure_ascii=False)
