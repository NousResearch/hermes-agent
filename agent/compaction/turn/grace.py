"""One elective inline attempt per pressure episode, never a new request."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from agent.compaction.persistence.locks import configured_output_reserve, request_exceeds_model_window
from agent.compaction.route_plan import RouteCompactionPlan, route_plan_for_agent
from agent.compaction.turn.provider import capabilities
from agent.route_verdicts import route_visit


def fits(agent: Any, pressure: int, output: int = 0) -> bool:
    if type(pressure) is not int or pressure <= 0:
        return False
    reserve = max(4096, configured_output_reserve(agent), output)
    return request_exceeds_model_window(agent, pressure + reserve + 1024) is False


@dataclass(frozen=True)
class NativeGrace:
    session: str
    visit: int
    model: str
    pressure: int
    limit: int
    server_trigger: int
    anchor: dict | None = None

    def admits(self, agent: Any, body: dict, output: int) -> bool:
        policy = capabilities(agent)
        if (agent.session_id != self.session or route_visit(agent) != self.visit
                or self.anchor is not None and self.anchor != getattr(agent, "_usage_anchor", None)
                or automatic_plan(agent) is None or agent.model != self.model
                or policy.threshold != self.server_trigger or not policy.accepts or not policy.accepts(body)):
            return False
        wire = wire_tokens(body)
        return 0 < wire <= self.limit and fits(agent, max(self.pressure, wire), output)


def wire_tokens(body: dict) -> int:
    """Price the middleware result, not the original schemas or the durable transcript."""
    from agent.model_metadata import estimate_messages_tokens_rough, estimate_tokens_rough

    key = "input" if "input" in body else "messages"
    rows = body.get(key)
    if not isinstance(rows, list) or not rows:
        return 0
    fixed = {k: v for k, v in body.items() if k != key}
    return estimate_messages_tokens_rough(rows) + estimate_tokens_rough(json.dumps(fixed, ensure_ascii=False, default=str))


def automatic_plan(agent: Any, plan: RouteCompactionPlan | None = None) -> RouteCompactionPlan | None:
    """Transport assistance only on routes with the stock local safety net."""
    from agent.context_compressor import ContextCompressor

    compressor = getattr(agent, "context_compressor", None)
    if (type(compressor) is not ContextCompressor or compressor.threshold_tokens_cap
            or getattr(compressor, "_aux_context_ceiling", None)
            or getattr(agent, "compression_checkpoint_required", False)
            or getattr(agent, "_interrupt_requested", False)):
        return None
    plan = plan or route_plan_for_agent(agent, compressor=compressor)
    return plan if plan.compacts_locally else None


def guard_wire(agent: Any) -> bool:
    """Late middleware and output changes can overflow even below the trigger."""
    from agent.compaction.context_accounting import is_fallback_context_length

    plan = automatic_plan(agent)
    return (plan is not None and capabilities(agent).prefix is not None
            and not is_fallback_context_length(plan.context_window, model=agent.model, base_url=agent.base_url))


def proposal(agent: Any, pressure: int, messages: list, plan: RouteCompactionPlan | None = None) -> NativeGrace | None:
    """Prologue and tool gates only nominate. The assembled request gate spends the chance."""
    if not getattr(agent, "session_id", None):
        return None
    plan = automatic_plan(agent, plan)
    if plan is None or type(pressure) is not int or pressure < plan.threshold_tokens:
        return None
    policy = capabilities(agent)
    if not policy.accepts or not policy.threshold or spent(agent) or not fits(agent, pressure):
        return None
    from agent.compaction.context_accounting import is_fallback_context_length, anchored_reading

    if is_fallback_context_length(plan.context_window, model=agent.model, base_url=agent.base_url):
        return None
    from hermes_cli.middleware import llm_execution_middleware_active
    if llm_execution_middleware_active():
        return None
    trigger = plan.threshold_tokens
    # Only an unverified estimate needs a percentage ceiling. Even a
    # small delta can cross it when the previous prompt was already high.
    anchor = getattr(agent, "_usage_anchor", None)
    reading = anchored_reading(messages, anchor)
    priced = reading is not None and reading[0] == pressure
    limit = plan.context_window if priced else trigger + trigger // 10
    if pressure > limit:
        return None
    return NativeGrace(agent.session_id, route_visit(agent), agent.model, pressure, limit,
                       policy.threshold, dict(anchor) if priced and anchor is not None else None)


def spent(agent: Any) -> bool:
    session = getattr(agent, "_native_grace_spent", None)
    if not isinstance(session, str) or session != agent.session_id:
        return False
    from agent.context_compressor import ContextCompressor
    return type(agent.context_compressor) is ContextCompressor


def admit(agent: Any, guard: Any, verdict: Any, pressure: int, forced: bool, plan: RouteCompactionPlan) -> bool:
    if guard is None:
        return False
    guard.grace = None
    if forced or verdict._preflight_compression_blocked or verdict.compression_attempts:
        return False
    candidate = proposal(agent, pressure, verdict.messages, plan)
    if candidate is None:
        # Don't let the generic unanchored-estimate deferral reopen a
        # declined attempt (large unpriced history or insufficient room).
        if pressure >= plan.threshold_tokens and automatic_plan(agent, plan) is not None:
            policy = capabilities(agent)
            if policy.accepts or (policy.prefix and not fits(agent, pressure)):
                agent._native_grace_spent = agent.session_id
        return False
    agent._native_grace_spent = agent.session_id
    guard.grace = candidate
    agent._deferred_prepared_pass = None
    return True


def note_usage(agent: Any, anchor: dict, trigger: int) -> None:
    """Only a newly accepted, priced response can close a pressure episode.

    Never rearm from a stale anchor after cancellation, or just because the
    provider supplied a checkpoint. Its first actual replay may still be large.
    """
    if spent(agent) and 0 < anchor["prompt_tokens"] + anchor["completion_tokens"] < trigger:
        agent._native_grace_spent = None
