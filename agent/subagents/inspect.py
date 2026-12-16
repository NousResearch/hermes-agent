"""Read-only recovery of a conversation's durable delegation result."""

import json

from agent.subagents.background import _LIVE_STATES, get_durable_delegation
from agent.subagents.redaction import redact_child_result
from agent.subagents.registry import _owns_subagent_record
from agent.subagents.worker_ledger import worker_ledger
from tools.registry import tool_error

_GOAL_CHARS = 1000
_SUMMARY_CHARS = 4000
_MAX_DELEGATION_ID_CHARS = 512


def _bounded(value, cap):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= cap else text[:cap - 1] + "…"


def _goal_text(task):
    if task.get("goal"):
        return task["goal"]
    goals = task.get("goals") or []
    indexes = task.get("task_indexes")
    if isinstance(indexes, list) and indexes and isinstance(goals, list):
        selected = [goals[i] for i in indexes if type(i) is int and 0 <= i < len(goals)]
        if selected:
            return "; ".join(str(g) for g in selected)
    return "; ".join(str(g) for g in goals)


def _inspect_results(row):
    result = redact_child_result(row.get("result") or {})
    entries = result.get("results", [result])
    return [{"task_index": entry.get("task_index", index), "status": entry.get("status", row["state"]),
             "summary": _bounded(entry.get("summary") or entry.get("error") or "", _SUMMARY_CHARS)}
            for index, entry in enumerate(entries)]


def inspect_delegation(delegation_id, parent_agent):
    """Recover an owned result without claiming delivery or exposing live output."""
    from gateway.session_context import get_session_env

    if not isinstance(delegation_id, str) or not delegation_id.strip():
        return tool_error("action='inspect' requires delegation_id (from the dispatch response).")
    delegation_id = delegation_id.strip()
    not_found = tool_error("Delegation not found in this conversation.")
    if len(delegation_id) > _MAX_DELEGATION_ID_CHARS:
        return not_found
    if remote := worker_ledger():
        parent_sid = getattr(parent_agent, "session_id", "")
        if not parent_sid or parent_sid != remote.store.scope.get("session_id"):
            return not_found
        row = remote.inspect(delegation_id)
        if row is None:
            return not_found
    else:
        row = get_durable_delegation(delegation_id)
        if row is None:
            return not_found
        ui = get_session_env("HERMES_UI_SESSION_ID", "")
        if not ((ui and row.get("origin_ui_session_id") == ui) or _owns_subagent_record(
                {"owner_agent_session_id": row.get("parent_session_id")}, parent_agent)):
            return not_found
    if row["state"] in _LIVE_STATES:
        return json.dumps({"state": "running"})
    task = row.get("task") or {}
    payload = {"delegation_id": row["delegation_id"], "state": row["state"],
               "goal": _bounded(_goal_text(task), _GOAL_CHARS), "dispatched_at": row.get("dispatched_at"),
               "completed_at": row.get("completed_at"), "delivery_state": row.get("delivery_state"),
               "results": _inspect_results(row)}
    return json.dumps(payload, ensure_ascii=False)
