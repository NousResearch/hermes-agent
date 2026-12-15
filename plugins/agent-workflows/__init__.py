"""agent-workflows: run a declarative graph of subagent stages under one-run, digest-bound approval.

The model writes a spec (stages, toolsets, routes, ordering, selected committed events, spend ceiling);
``action='preview'`` compiles it and shows the plan and digest; ``action='run'`` compiles it again, asks the
user through the standard approval gate with the full plan text, and only then launches children through the
public subagent lifecycle API. The approval is bound to that digest and that single call: a changed stage,
writer, route, event selection or ceiling is a different digest and asks again before anything spawns.
"""

from __future__ import annotations

import json
import secrets
import threading
from typing import Any

from .events import list_events, resolver
from .plan import PlanError, compile_plan, describe, full_text, to_dict
from .runner import run_plan

TOOL = "agent_workflow"
TOOLSET = "agent_workflows"

# (session_id, task_id, digest) -> run nonce, minted by the pre_tool_call hook that routes the call through the
# approval gate and consumed once by the handler. The handler refuses a run with no minted nonce, so a call
# that skipped the gate (hook not run) never spawns.
_GATED: dict[tuple[str, str, str], str] = {}
_GATED_LOCK = threading.Lock()

_SCHEMA = {
    "name": TOOL,
    "description": (
        "Run a bounded multi-stage subagent workflow after the user approves its exact plan. "
        "action='events' lists committed events of this conversation (e.g. kinds=['tool_error']) with ids; "
        "action='preview' compiles a spec and returns the plan and digest without running anything; "
        "action='run' asks the user to approve that plan once, then runs it. Stages are agent tasks only "
        "(no shell fields): each names its toolsets (its write scope), optional model/provider route, the "
        "stages it waits for ('after'), and event ids whose saved, redacted text it receives. Any change to "
        "the spec needs a new approval."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["events", "preview", "run"]},
            "spec": {
                "type": "object",
                "description": (
                    "{name, budget: {max_children, max_cost_usd?}, stages (at most 6): [{id, goal, context?, "
                    "toolsets, model?, provider?, after?: [stage ids], events?: [event ids]}]}. A stage with "
                    "continue: '<earlier stage id>' (and no toolsets/model/provider) gives that stage's subagent "
                    "another turn in its own conversation; receipts: [stage ids] hands it those results."
                ),
            },
            "kinds": {"type": "array", "items": {"type": "string",
                                                 "enum": ["tool_error", "tool_result", "user", "assistant"]}},
            "tools": {"type": "array", "items": {"type": "string"}},
            "after_id": {"type": "integer"},
            "last": {"type": "integer"},
        },
        "required": ["action"],
    },
}


def _ok(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _err(message: str) -> str:
    return json.dumps({"success": False, "error": message}, ensure_ascii=False)


def _gate_key(session_id: Any, task_id: Any, digest: str) -> tuple[str, str, str]:
    return (str(session_id or ""), str(task_id or ""), digest)


def _on_pre_tool_call(tool_name: str = "", args: Any = None, session_id: str = "", task_id: str = "",
                      **_: Any) -> Any:
    """Send every ``run`` to the human approval gate with the compiled plan as the consent text."""
    if tool_name != TOOL or not isinstance(args, dict) or args.get("action") != "run":
        return None
    try:
        plan = compile_plan(args.get("spec"), resolver(session_id or None))
    except PlanError as exc:
        return {"action": "block", "message": f"Workflow not run: {exc}"}
    nonce = secrets.token_hex(8)
    with _GATED_LOCK:
        _GATED[_gate_key(session_id, task_id, plan.digest)] = nonce
    # The nonce in the rule key keeps a session or permanent grant from covering any later run.
    return {"action": "approve", "message": describe(plan), "detail": full_text(plan),
            "rule_key": f"{TOOL}:{plan.digest[:16]}:{nonce}"}


def _handle(args: dict[str, Any], ctx: Any, session_id: Any = None, task_id: Any = None, **_: Any) -> str:
    action = args.get("action")
    try:
        if action == "events":
            return _ok({"success": True, "events": list_events(
                session_id, kinds=args.get("kinds") or (), tools=args.get("tools") or (),
                after_id=args.get("after_id"), last=int(args.get("last") or 20))})
        plan = compile_plan(args.get("spec"), resolver(session_id))
    except PlanError as exc:
        return _err(str(exc))
    if action == "preview":
        return _ok({"success": True, "plan": to_dict(plan), "approval_text": describe(plan)})
    if action != "run":
        return _err("action must be 'events', 'preview' or 'run'.")
    with _GATED_LOCK:
        nonce = _GATED.pop(_gate_key(session_id, task_id, plan.digest), None)
    if nonce is None:
        return _err("This workflow run was not approved: no approval was requested for this exact plan "
                    f"(digest {plan.digest[:16]}). Call action='run' again to ask the user.")
    return _ok(run_plan(ctx.subagent_lifecycle, plan, nonce, stopped=_interrupt_reason))


def _interrupt_reason():
    """Why this tool call was interrupted (/stop, or the tool deadline giving up on it), else None. Read on
    the handler's own thread: that is the bit the executor sets."""
    from tools.context import get_interrupt_reason, is_interrupted
    return (get_interrupt_reason() or "the tool call was interrupted") if is_interrupted() else None


def register(ctx: Any) -> None:
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_tool(TOOL, TOOLSET, _SCHEMA, lambda args, **kw: _handle(args, ctx, **kw),
                      description="Approved multi-stage subagent workflows", emoji="🧭")
