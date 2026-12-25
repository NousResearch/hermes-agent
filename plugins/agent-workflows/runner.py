"""Run an approved plan through the public subagent lifecycle API, wave by wave.

Every child is an ordinary lifecycle launch (same construction, tool approvals, cost rollup and cleanup as
``delegate_task``) with ``exact_toolsets``: it gets the toolsets the user approved and nothing inherited. This
module only orders them, hands each stage its input (``plan.stage_input``, the same builder the plan's budget
check measured), and stops before the next spawn once the spend ceiling is reached or a stage it depends on did
not succeed. When the tool call is interrupted (``/stop``, or the tool deadline giving up on it) every running
child is cancelled and joined, and no later stage starts.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from .plan import RESULT_MAX_CHARS, Plan, Stage, stage_input

POLL_SECONDS = 1.0
CANCEL_JOIN_SECONDS = 30.0


def _launch(service: Any, plan: Plan, stage: Stage, results: dict[str, dict[str, Any]], run_id: str) -> Any:
    return service.launch({
        "goal": stage.goal, "context": stage_input(stage, lambda dep: results[dep].get("summary")) or None,
        "role": "leaf", "model": stage.model, "provider": stage.provider,
        "allowed_toolsets": list(stage.toolsets), "exact_toolsets": True,
        "correlation_id": f"workflow:{plan.digest[:12]}:{run_id}:{stage.id}",
        "metadata": {"workflow": plan.name, "digest": plan.digest, "stage": stage.id},
    })


def _entry(result: Any) -> dict[str, Any]:
    usage = dict(result.usage_metadata or {})
    cost = usage.get("cost_usd")
    return {
        "state": result.terminal_state.value, "subagent_id": result.handle.subagent_id,
        "summary": (result.summary or "")[:RESULT_MAX_CHARS] or None,
        "error": result.error_message, "cost_usd": cost if isinstance(cost, (int, float)) else None,
        "api_calls": usage.get("api_calls"), "provider": usage.get("provider"), "model": usage.get("model"),
        **({"fallback": True} if usage.get("fallback_activated") is True else {}),
    }


def _paused(stage: Stage, result: Any) -> dict[str, Any]:
    """A refused continuation (conversation no longer retained, route now on another endpoint, spawn limits):
    nothing ran; the stage pauses for reassignment and stages after it are skipped."""
    return {"state": "PAUSED", "summary": None, "subagent_id": result.handle.subagent_id,
            "reason": f"could not continue the '{stage.continues}' subagent: {result.error_message}",
            "reassign": "Run a new workflow that gives this review to a fresh stage (it needs a new approval)."}


def _skip(reason: str) -> dict[str, Any]:
    return {"state": "SKIPPED", "summary": None, "reason": reason}


def _join(service: Any, running: list[tuple[str, Any]], stopped: Callable[[], Optional[str]]) -> Optional[str]:
    """Wait for every running child; on an interrupt cancel and join them all and return its reason."""
    for _, handle in running:
        while not service.wait(handle, timeout_seconds=POLL_SECONDS).completed:
            reason = stopped()
            if reason is not None:
                for _, other in running:
                    service.cancel(other, reason=f"workflow cancelled: {reason}")
                for _, other in running:
                    service.wait(other, timeout_seconds=CANCEL_JOIN_SECONDS)
                return reason
    return None


def _blocked_reason(plan: Plan, stage: Stage, results: dict[str, dict[str, Any]], spent: float) -> Optional[str]:
    failed = [d for d in stage.after if results[d]["state"] != "SUCCEEDED"]
    if failed:
        return f"depends on stage(s) that did not succeed: {', '.join(failed)}"
    if plan.max_cost_usd is not None and spent >= plan.max_cost_usd:
        return f"spend ceiling ${plan.max_cost_usd:.2f} reached (${spent:.4f} spent)"
    return None


def _start(service: Any, plan: Plan, stage: Stage, roots: dict[str, Any], results: dict[str, dict[str, Any]],
           run_id: str) -> Any:
    """Start one stage; returns its handle, or the result dict when it ended before running."""
    if stage.continues:  # a later turn of a finished subagent, tracked on that subagent's handle
        message = stage_input(stage, lambda dep: results[dep].get("summary"))
        service.resume(roots[stage.continues], message, wait=False)
        return roots[stage.continues]
    try:
        return _launch(service, plan, stage, results, run_id)
    except ValueError as exc:  # SubagentLifecycleError: a refused route/toolset fails that stage only
        return {"state": "FAILED", "summary": None, "error": f"launch refused: {exc}"}


def run_plan(service: Any, plan: Plan, run_id: str, stopped: Callable[[], Optional[str]] = lambda: None) -> dict[str, Any]:
    results: dict[str, dict[str, Any]] = {}
    roots: dict[str, Any] = {}  # stage id -> the lifecycle handle of the subagent it launched
    spent, launched, cancelled = 0.0, 0, None
    for wave in plan.waves:
        running: list[tuple[str, Any]] = []
        for stage_id in wave:
            stage = plan.stage(stage_id)
            cancelled = cancelled or stopped()
            if cancelled is not None:
                results[stage_id] = _skip(f"workflow cancelled: {cancelled}")
                continue
            reason = _blocked_reason(plan, stage, results, spent)
            if reason is None and launched >= plan.max_children:
                reason = f"subagent ceiling {plan.max_children} reached"
            if reason is not None:
                results[stage_id] = _skip(reason)
                continue
            started = _start(service, plan, stage, roots, results, run_id)
            if isinstance(started, dict):
                results[stage_id] = started
                continue
            launched += 1
            running.append((stage_id, started))
            if stage.continues:  # turns on one subagent run one at a time, in wave order
                cancelled = cancelled or _join(service, running[-1:], stopped)
        cancelled = cancelled or _join(service, [r for r in running if not plan.stage(r[0]).continues], stopped)
        for stage_id, handle in running:
            stage = plan.stage(stage_id)
            if not stage.continues:
                roots[stage_id] = handle
            result = service.result(handle)
            if result.error_classification == "RESUME_REFUSED":
                results[stage_id] = _paused(stage, result)
                continue
            results[stage_id] = _entry(result)
            spent += results[stage_id].get("cost_usd") or 0.0
    ok = all(r["state"] == "SUCCEEDED" for r in results.values())
    return {
        "success": ok, "workflow": plan.name, "digest": plan.digest, "run_id": run_id,
        "subagents_launched": launched, "cost_usd": round(spent, 6), "cancelled": cancelled,
        "answered_by_fallback": [sid for sid, r in results.items() if r.get("fallback") and r["state"] == "SUCCEEDED"],
        "paused": [sid for sid, r in results.items() if r["state"] == "PAUSED"],
        "stages": [{"id": s.id, **results[s.id]} for s in plan.stages],
    }
