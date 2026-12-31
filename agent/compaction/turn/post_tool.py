"""Compaction after a round of tool results, before the next model call."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agent.compaction.turn import preflight_flow as flow
from agent.compaction.turn.preflight_flow import TurnCompactionGuard, logger
from agent.compaction.turn.projection import _project_instead_of_summary, _unstamped_request_context

if TYPE_CHECKING:
    from agent.compaction.guard import GuardDecision
    from agent.compaction.turn.admission import EngineAdmission


@dataclass
class PostToolCompressionVerdict:
    """``end_turn`` True → a reference-only compaction handoff would be the sole active
    user turn: stop without another model call (``final_response`` /
    ``turn_exit_reason`` set)."""

    end_turn: bool
    messages: list[dict[str, Any]]
    active_system_prompt: Any
    conversation_history: Any
    compression_attempts: int
    final_response: Any
    turn_exit_reason: Any
    current_turn_user_idx: int


def compress_after_tool_results(
    agent: Any, *, messages: list[dict[str, Any]], system_message: Any, user_message: Any,
    active_system_prompt: Any, conversation_history: Any, compression_attempts: int,
    max_compression_attempts: int, effective_task_id: Any, final_response: Any,
    turn_exit_reason: Any, current_turn_user_idx: int, turn_compaction_guard: TurnCompactionGuard,
    plugin_user_context: Any = "", ext_prefetch_cache: Any = "", recall_state: Any = None,
) -> PostToolCompressionVerdict:
    """Post-tool-call compression decision. Over threshold but blocked → deduped warning plus the
    deterministic tool-result-only prune, committed only when the engine returns a NEW
    list (never rebuild ``conversation_history`` for it). Elective, so ``turn_compaction_guard``
    can pause it for the rest of the turn (#163542)."""
    from agent.compaction._feasibility import ensure_compression_feasibility_checked
    from agent.compaction.modes.prepared import defer_for_running_prepared
    from agent.compaction.route_plan import route_plan_for_agent
    from agent.compaction.turn.admission import RequestFacts
    from agent.encrypted_content import has_oversized_latest_checkpoint

    v = PostToolCompressionVerdict(
        end_turn=False, messages=messages, active_system_prompt=active_system_prompt,
        conversation_history=conversation_history, compression_attempts=compression_attempts,
        final_response=final_response, turn_exit_reason=turn_exit_reason, current_turn_user_idx=current_turn_user_idx,
    )
    agent._deferred_prepared_pass = None
    compressor = agent.context_compressor
    # A new checkpoint must reach the provider before stale usage can trigger
    # local compression, overflow warnings, or destructive tool-result pruning.
    if flow._awaiting_real_usage(compressor) or has_oversized_latest_checkpoint(agent, messages):
        return v
    tokens = _pressure_after_tools(agent, compressor, messages, active_system_prompt)
    if agent.compression_enabled and compression_attempts < max_compression_attempts:
        ensure_compression_feasibility_checked(agent, tokens)
        # A mid-turn model switch or fallback re-derives a plugin engine's trigger: resolving the plan has
        # an over-window one adopt the plan's again before the session asks the engine below.
        route_plan_for_agent(agent, compressor=compressor)
    decision, reading = flow._request_verdict(agent, compressor, tokens, facts=RequestFacts(
        attempts_remaining=max_compression_attempts - compression_attempts,
        awaiting_real_usage=flow._awaiting_real_usage(compressor),
        turn_guard_paused=turn_compaction_guard.admits_skip(agent, tokens),
    ))
    if not decision.allow:
        if decision.reason != "disabled":
            _warn_and_prune(agent, v, tokens, _blocked_reason(decision, reading, turn_compaction_guard, v), effective_task_id)
        return v
    if defer_for_running_prepared(agent, messages, tokens, active_system_prompt=active_system_prompt):
        return v
    v.messages = _project_instead_of_summary(
        agent, compressor, messages, active_system_prompt, current_turn_user_idx, effective_task_id,
        current_pressure_tokens=tokens,
        request_context=_unstamped_request_context(
            messages, current_turn_user_idx, ext_prefetch_cache or "", plugin_user_context or "",
            agent=agent, recall_state=recall_state,
        ))
    if v.messages is messages:
        _compact(agent, v, tokens, system_message, user_message, effective_task_id, turn_compaction_guard)
    return v


def _pressure_after_tools(agent: Any, compressor: Any, messages: list[dict[str, Any]], system_prompt: Any) -> int:
    """Real usage decides: the provider's last prompt count plus a rough delta for ONLY the tool results appended
    since; without that anchor, the last prompt count alone (never completion tokens, which thinking models
    inflate with reasoning that uses no context, #12026). Right after a compaction (-1 sentinel) there is no real
    count yet: 0, never the schema-heavy rough figure. The whole-request rough estimate is the last resort
    (usage-less provider, post-disconnect, gateway restart), kept route-aware (#96995/#97602)."""
    from agent.conversation_loop import _midturn_request_pressure_tokens
    from agent.model_metadata import estimate_request_tokens_rough
    from agent.turn_surface_tools import request_tools

    anchored = flow._anchored_tokens(agent, messages)
    if anchored is not None:
        return anchored
    if compressor.last_prompt_tokens > 0:
        return compressor.last_prompt_tokens
    if compressor.last_prompt_tokens == -1:
        return 0
    return _midturn_request_pressure_tokens(
        agent, messages, system_prompt or "",
        estimate_request_tokens_rough(messages, tools=request_tools(agent, agent.tools) or None),
    )


def _compact(
    agent: Any, v: PostToolCompressionVerdict, tokens: int, system_message: Any, user_message: Any,
    effective_task_id: Any, guard: TurnCompactionGuard,
) -> None:
    """One elective pass over the turn's rows. A pass skipped on a held lock refunds its attempt."""
    from agent.compaction.conversation_compression import compression_skipped_due_to_lock
    from agent.compaction.transcript_anchors import conversation_history_after_compression
    from agent.conversation_loop import _HANDOFF_SKIP_FINAL_RESPONSE, _should_skip_model_call_for_reference_handoff
    from agent.interrupt_control import detach_undispatched_steer_rows, reattach_undispatched_steer_rows

    agent._deferred_prepared_pass = None
    v.compression_attempts += 1
    flow._clear_overflow_warn(agent)
    agent._safe_print("  ⟳ compacting context…")
    before = v.messages
    steers = detach_undispatched_steer_rows(agent, before)
    try:
        # The overhead-aware size, not last_prompt_tokens (0 in the no-usage fallback), so the overflow guard
        # sees the true request.
        v.messages, v.active_system_prompt = agent._compress_context(
            before, system_message, approx_tokens=tokens, task_id=effective_task_id, trigger="post_tool",
        )
        if v.messages is before and compression_skipped_due_to_lock(agent):
            v.compression_attempts -= 1
            return
        # Re-baseline BEFORE reattaching unpersisted staged steer rows so in-place
        # compaction does not treat them as already durable in SQLite.
        v.conversation_history = conversation_history_after_compression(agent, v.messages, v.conversation_history)
    finally:
        reattach_undispatched_steer_rows(v.messages, steers)
    guard.note_compaction(agent, elective=True, committed=flow._compaction_committed(agent, v.messages, before))
    if _should_skip_model_call_for_reference_handoff(v.messages, user_message):
        logger.info(
            "Skipping post-tool compaction model call: reference-only handoff would be the sole active user turn (#80622)"
        )
        v.final_response = v.final_response or _HANDOFF_SKIP_FINAL_RESPONSE
        v.turn_exit_reason = "compaction_handoff_not_actionable"
        v.end_turn = True
        return
    v.current_turn_user_idx = flow._reanchor(agent, v.messages, user_message)


def _blocked_reason(
    decision: GuardDecision, reading: EngineAdmission, guard: TurnCompactionGuard, v: PostToolCompressionVerdict,
) -> str | None:
    """What the overflow warning names: the latch, or ``attempts_exhausted:<n>`` when only the per-turn budget
    stops an engine that would otherwise run (#101889). A turn-paused guard already warned once, so it makes no
    attempts claim."""
    from agent.compaction.turn.admission import ATTEMPTS_EXHAUSTED, TURN_GUARD_PAUSED, is_latch_block

    if decision.reason not in (ATTEMPTS_EXHAUSTED, TURN_GUARD_PAUSED):
        return decision.reason if is_latch_block(decision) else None
    engine_allows, engine_reason = reading()
    if engine_allows and decision.reason == ATTEMPTS_EXHAUSTED and not guard.paused:
        return f"attempts_exhausted:{v.compression_attempts}"
    return engine_reason


def _warn_and_prune(
    agent: Any, v: PostToolCompressionVerdict, tokens: int, blocked: str | None, effective_task_id: Any,
) -> None:
    from agent.interrupt_control import detach_undispatched_steer_rows, reattach_undispatched_steer_rows

    compressor = agent.context_compressor
    if blocked:
        agent._warn_context_overflow_blocked(blocked, tokens, int(compressor.threshold_tokens or 0))
    steers = detach_undispatched_steer_rows(agent, v.messages)
    try:
        v.messages = flow._proactive_tool_result_prune(
            agent, compressor, v.messages, tokens, turn_start=v.current_turn_user_idx, effective_task_id=effective_task_id)
    finally:
        reattach_undispatched_steer_rows(v.messages, steers)
