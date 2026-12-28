"""One elective Responses attempt per pressure episode, never a new request."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from agent.compaction.persistence.locks import configured_output_reserve, request_exceeds_model_window
from agent.route_verdicts import route_visit


def _limit(trigger: int, pressure: int, previous: int) -> int:
    # One tenth of the effective local trigger, or the actual growth since
    # the last priced prompt if this batch crossed the entire band at once.
    growth = pressure - previous if 0 < previous < trigger else 0
    return trigger + max(trigger // 10, growth)


def fits(agent: Any, pressure: int, output: int = 0) -> bool:
    if type(pressure) is not int or pressure <= 0:
        return False
    reserve = max(4096, configured_output_reserve(agent), output)
    return request_exceeds_model_window(agent, pressure + reserve + 1024) is False


def _management(agent: Any):
    from agent.codex_responses_adapter import classify_responses_route
    from agent.compaction.modes.native import native_compaction_context_management

    return native_compaction_context_management(agent, **classify_responses_route(agent)._asdict())


@dataclass(frozen=True)
class NativeGrace:
    session: str
    visit: int
    model: str
    pressure: int
    limit: int
    server_trigger: int

    def admits(self, agent: Any, body: dict, output: int) -> bool:
        from agent.model_metadata import strip_codex_context_variant_suffix

        expected = [{"type": "compaction", "compact_threshold": self.server_trigger}]
        if (agent.session_id != self.session or route_visit(agent) != self.visit
                or not _automatic(agent, agent.context_compressor)
                or agent.api_mode != "codex_responses" or agent.model != self.model
                or body.get("model") != strip_codex_context_variant_suffix(self.model)
                or body.get("context_management") != expected or _management(agent) != expected):
            return False
        wire = wire_tokens(body)
        return 0 < wire <= self.limit and fits(agent, max(self.pressure, wire), output)


def wire_tokens(body: dict) -> int:
    """Price the middleware result, not the original schemas or the durable transcript."""
    from agent.model_metadata import estimate_messages_tokens_rough, estimate_tokens_rough

    rows = body.get("input")
    if not isinstance(rows, list) or not rows:
        return 0
    fixed = {k: body[k] for k in ("instructions", "tools", "text", "tool_choice") if k in body}
    return estimate_messages_tokens_rough(rows) + estimate_tokens_rough(json.dumps(fixed, ensure_ascii=False, default=str))


def _automatic(agent: Any, compressor: Any) -> bool:
    from agent.context_compressor import ContextCompressor

    return (type(compressor) is ContextCompressor and agent.compression_enabled
            and not compressor.threshold_tokens_cap and not getattr(compressor, "_aux_context_ceiling", None)
            and not getattr(agent, "codex_responses_compact_threshold", None)
            and getattr(agent, "_codex_reasoning_replay_enabled", True)
            and not getattr(agent, "_interrupt_requested", False))


def proposal(agent: Any, pressure: int, messages: list) -> NativeGrace | None:
    """Prologue and tool gates only nominate. The assembled request gate spends the chance."""
    if getattr(agent, "api_mode", None) != "codex_responses" or not getattr(agent, "session_id", None):
        return None
    compressor = agent.context_compressor
    if not _automatic(agent, compressor) or type(pressure) is not int or pressure < compressor.threshold_tokens:
        return None
    if spent(agent) or not fits(agent, pressure):
        return None
    from agent.compaction.context_accounting import is_fallback_context_length, anchored_context_tokens

    if is_fallback_context_length(compressor.context_length, model=agent.model, base_url=agent.base_url):
        return None
    from hermes_cli.middleware import llm_execution_middleware_active
    management = _management(agent)
    if not management or llm_execution_middleware_active():
        return None
    trigger = compressor.threshold_tokens
    previous = 0
    if pressure > trigger + trigger // 10:
        anchor = getattr(agent, "_usage_anchor", None)
        if anchored_context_tokens(messages, anchor) == pressure:
            previous = anchor["prompt_tokens"]
    limit = _limit(trigger, pressure, previous)
    if pressure > limit:
        return None
    return NativeGrace(agent.session_id, route_visit(agent), agent.model, pressure, limit,
                       management[0]["compact_threshold"])


def spent(agent: Any) -> bool:
    session = getattr(agent, "_native_grace_spent", None)
    if not isinstance(session, str) or session != agent.session_id:
        return False
    from agent.context_compressor import ContextCompressor
    return type(agent.context_compressor) is ContextCompressor


def admit(agent: Any, guard: Any, verdict: Any, pressure: int, forced: bool) -> bool:
    if guard is None:
        return False
    guard.grace = None
    if forced or verdict._preflight_compression_blocked or verdict.compression_attempts:
        return False
    candidate = proposal(agent, pressure, verdict.messages)
    if candidate is None:
        # Don't let the generic unanchored-estimate deferral reopen a
        # declined attempt (large unpriced history or insufficient room).
        if (getattr(agent, "api_mode", None) == "codex_responses"
                and pressure >= agent.context_compressor.threshold_tokens
                and _automatic(agent, agent.context_compressor) and _management(agent)):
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
