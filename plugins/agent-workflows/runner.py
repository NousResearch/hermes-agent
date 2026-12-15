"""Run an approved plan through the public subagent lifecycle API, wave by wave.

Every child is an ordinary lifecycle launch (same construction, tool approvals, cost rollup and cleanup as
``delegate_task``); this module only orders them, threads earlier stages' results and the selected events into
later stages' context, and stops before the next spawn once the spend ceiling is reached or a stage it depends
on did not succeed.
"""

from __future__ import annotations

from typing import Any, Optional

from .plan import Plan, Stage

SUMMARY_MAX_CHARS = 4000
CONTEXT_MAX_CHARS = 30000


def _context(stage: Stage, results: dict[str, dict[str, Any]]) -> Optional[str]:
    parts = [stage.context] if stage.context else []
    for dep in stage.after:
        parts.append(f"Result of earlier stage '{dep}':\n{results[dep].get('summary') or '(no summary)'}")
    if stage.events:
        parts.append("Committed events from the conversation (saved text, secrets redacted):")
        parts.extend(f"[event #{e.id} {e.kind}{' ' + e.tool if e.tool else ''}]\n{e.text}" for e in stage.events)
    text = "\n\n".join(parts)
    return text[:CONTEXT_MAX_CHARS] or None


def _continue_message(stage: Stage, results: dict[str, dict[str, Any]]) -> str:
    parts = [stage.goal]
    if stage.receipts:
        parts.append("Receipts from the stages since your last turn:")
        parts.extend(f"[{r}] {results[r].get('summary') or '(no summary)'}" for r in stage.receipts)
    extra = _context(Stage(stage.id, "", stage.context, (), None, None, (), stage.events), {})
    if extra:
        parts.append(extra)
    return "\n\n".join(parts)[:CONTEXT_MAX_CHARS]


def _resume(service: Any, stage: Stage, handles: dict[str, Any], results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run the continuation on the subagent its root stage launched. A refusal (that conversation is no longer
    retained, its route now resolves to another endpoint, the spawn limits) pauses this stage for reassignment:
    nothing runs, and stages after it are skipped."""
    result = service.resume(handles[stage.continues], _continue_message(stage, results))
    if not result.ready:
        return {"state": "PAUSED", "summary": None, "subagent_id": result.handle.subagent_id,
                "reason": f"could not continue the '{stage.continues}' subagent: {result.error_message}",
                "reassign": "Run a new workflow that gives this review to a fresh stage (it needs a new approval)."}
    return _entry(result)


def _skip(reason: str) -> dict[str, Any]:
    return {"state": "SKIPPED", "summary": None, "reason": reason}


def _launch(service: Any, plan: Plan, stage: Stage, results: dict[str, dict[str, Any]], run_id: str) -> Any:
    return service.launch({
        "goal": stage.goal, "context": _context(stage, results), "role": "leaf",
        "model": stage.model, "provider": stage.provider, "allowed_toolsets": list(stage.toolsets),
        "correlation_id": f"workflow:{plan.digest[:12]}:{run_id}:{stage.id}",
        "metadata": {"workflow": plan.name, "digest": plan.digest, "stage": stage.id},
    })


def _collect(service: Any, handle: Any) -> dict[str, Any]:
    service.wait(handle)
    return _entry(service.result(handle))


def _entry(result: Any) -> dict[str, Any]:
    usage = dict(result.usage_metadata or {})
    cost = usage.get("cost_usd")
    return {
        "state": result.terminal_state.value, "subagent_id": result.handle.subagent_id,
        "summary": (result.summary or "")[:SUMMARY_MAX_CHARS] or None,
        "error": result.error_message, "cost_usd": cost if isinstance(cost, (int, float)) else None,
        "api_calls": usage.get("api_calls"),
    }


def _blocked_reason(plan: Plan, stage: Stage, results: dict[str, dict[str, Any]], spent: float) -> Optional[str]:
    failed = [d for d in stage.after if results[d]["state"] != "SUCCEEDED"]
    if failed:
        return f"depends on stage(s) that did not succeed: {', '.join(failed)}"
    if plan.max_cost_usd is not None and spent >= plan.max_cost_usd:
        return f"spend ceiling ${plan.max_cost_usd:.2f} reached (${spent:.4f} spent)"
    return None


def run_plan(service: Any, plan: Plan, run_id: str) -> dict[str, Any]:
    results: dict[str, dict[str, Any]] = {}
    roots: dict[str, Any] = {}  # stage id -> the lifecycle handle of the subagent it launched
    spent, launched = 0.0, 0
    for wave in plan.waves:
        handles = []
        for stage_id in wave:
            stage = plan.stage(stage_id)
            reason = _blocked_reason(plan, stage, results, spent)
            if reason is None and launched >= plan.max_children:
                reason = f"subagent ceiling {plan.max_children} reached"
            if reason is not None:
                results[stage_id] = _skip(reason)
                continue
            if stage.continues:  # a later turn of a finished subagent: runs here, in wave order
                results[stage_id] = _resume(service, stage, roots, results)
                launched += 1
                spent += results[stage_id].get("cost_usd") or 0.0
                continue
            try:
                handles.append((stage_id, _launch(service, plan, stage, results, run_id)))
                launched += 1
            except ValueError as exc:  # SubagentLifecycleError: a refused route/toolset fails that stage only
                results[stage_id] = {"state": "FAILED", "summary": None, "error": f"launch refused: {exc}"}
        for stage_id, handle in handles:
            roots[stage_id] = handle
            results[stage_id] = _collect(service, handle)
            spent += results[stage_id].get("cost_usd") or 0.0
    ok = all(r["state"] == "SUCCEEDED" for r in results.values())
    return {
        "success": ok, "workflow": plan.name, "digest": plan.digest, "run_id": run_id,
        "subagents_launched": launched, "cost_usd": round(spent, 6),
        "paused": [sid for sid, r in results.items() if r["state"] == "PAUSED"],
        "stages": [{"id": s.id, **results[s.id]} for s in plan.stages],
    }
