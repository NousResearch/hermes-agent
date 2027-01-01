"""The compaction gate before each API request: the Ollama context floor, the re-check after a provider overflow, the
insufficient-progress blocker, then grow a managed window, project, compact or send."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, assert_never

from agent.compaction.turn import preflight_flow as flow
from agent.compaction.turn.overflow_holds import (
    deferral_reason, note_cooldown_resend, overflow_hold, rebuilt_request_fits_window,
)
from agent.compaction.turn.preflight_flow import PreflightGateVerdict, TurnCompactionGuard, logger
from agent.compaction.turn.projection import _project_instead_of_summary
from agent.compaction.types import (
    Committed, CompactionOutcome, Deferred, Failed, Proceed, Refuse, SkippedNoOp, WaitInFlight,
)

if TYPE_CHECKING:
    from agent.compaction.guard import GuardDecision
    from agent.compaction.turn.admission import EngineAdmission


@dataclass(frozen=True, slots=True)
class _Request:
    """One fully assembled request at the gate. ``v`` holds the loop locals the gate rebinds."""

    agent: Any
    v: PreflightGateVerdict
    compressor: Any
    tokens: int
    overflow: bool  # the provider already rejected this turn's request as too long
    moa_request: Any
    system_message: Any
    user_message: Any
    max_attempts: int
    task_id: Any
    guard: TurnCompactionGuard
    turn_start: int | None

    def refund_call(self) -> None:
        """The pass never reached the provider, so it must not cost a call or an iteration."""
        self.v.api_call_count = flow._refund_api_call(self.agent, self.v.api_call_count)

    def refund_attempt(self) -> None:
        """The pass proved nothing about the transcript: leave the attempt budget and progress blocker alone."""
        self.v.compression_attempts -= 1
        self.v._last_preflight_pressure = None

    def rebaseline(self) -> None:
        from agent.compaction.transcript_anchors import conversation_history_after_compression

        self.v.conversation_history = conversation_history_after_compression(
            self.agent, self.v.messages, self.v.conversation_history,
        )


def run_preflight_compression(
    agent: Any, v: PreflightGateVerdict, *, compressor: Any, request_pressure_tokens: int,
    provider_overflow_preflight: bool, defer_preflight: Callable[[int], Any], moa_prepared_request: Any,
    system_message: Any, user_message: Any, max_compression_attempts: int, effective_task_id: Any,
    turn_compaction_guard: TurnCompactionGuard, turn_start: int | None = None,
) -> PreflightGateVerdict:
    """The pre-API decision, asked of the agent's ``CompactionSession.before_request`` (host holds: attempt
    budget, review fork, progress latch, noisy estimate, failure cooldown; then the engine's latches), rebinding
    the loop locals on ``v`` and setting ``v.action``. A compression pass that never reaches the provider refunds
    the call/budget in every branch (skip, re-run, timeout) so ``api_call_count`` never over-reports; a
    lock/transient skip, or a proactive pass that timed out on a request that fits the window (sent
    uncompressed), refunds the attempt and leaves the progress blocker unarmed. A lock skip above a
    known window lets the turn wait for the other pass before sending. A forced provider-overflow
    preflight that any gate blocks fails closed while still over the window (llama.cpp may silently truncate).
    ``turn_compaction_guard`` may pause the elective pass for the rest of the turn (#163542); a provider-proven
    overflow pass never consults it."""
    from agent.compaction._feasibility import ensure_compression_feasibility_checked
    from agent.compaction.modes.prepared import defer_for_running_prepared
    from agent.compaction.persistence.locks import request_exceeds_model_window
    from agent.compaction.turn.admission import RequestFacts, is_latch_block
    from agent.turn_context import _review_fork_first_request_pending

    r = _Request(
        agent, v, compressor, request_pressure_tokens, provider_overflow_preflight, moa_prepared_request,
        system_message, user_message, max_compression_attempts, effective_task_id, turn_compaction_guard, turn_start,
    )
    agent._deferred_prepared_pass = None
    many = len(v.messages) > 1  # one message has nothing to summarize
    if many and agent.compression_enabled and v.compression_attempts < r.max_attempts:
        # Aux clamp must land before the first compaction fires on the main-window threshold (#114707).
        # Before the cooldown read: a moved compression route clears the previous summariser's cooldown.
        ensure_compression_feasibility_checked(agent, r.tokens)
    cooldown = flow._active_cooldown(compressor)
    cooldown_reason = flow._cooldown_block_reason(cooldown)
    facts = RequestFacts(
        attempts_remaining=r.max_attempts - v.compression_attempts,
        cooldown=cooldown_reason,
        review_fork_pending=_review_fork_first_request_pending(agent),
        preflight_blocked=bool(v._preflight_compression_blocked),
        defer_to_real_usage=bool(defer_preflight(r.tokens)),
    )
    v.action, v.result = "fallthrough", None
    held = None  # why the request is still this large: what the pass reported, else what declined it
    if many:
        # The session decides; a provider-proven overflow is re-checked past the elective holds and cooldown latch.
        verdict, reading = flow._request_verdict(agent, compressor, r.tokens, overflow=r.overflow, facts=facts)
        if not verdict.allow:
            _warn_uncompacted(r, verdict, reading, cooldown_reason)
            held = verdict.reason if is_latch_block(verdict) else None
        elif not defer_for_running_prepared(
            agent, v.messages, r.tokens, provider_overflow=r.overflow, active_system_prompt=v.active_system_prompt,
        ):
            deferred = _compact_before_send(r)
            if deferred is None:
                return v
            held = deferred.reason
            if not r.overflow and held == "lock" and request_exceeds_model_window(agent, r.tokens) is True:
                # Keep the provisional iteration and staged corrections until the turn knows whether it can resume.
                v.action = "defer_unsent"
    if r.overflow:
        _settle_overflow(r, held or cooldown_reason, cooldown)
    return v


def _compact_before_send(r: _Request) -> Deferred | None:
    """Relieve or compact the admitted request. None: ``v.action`` says what the loop does next. ``Deferred``: no
    summary was committed and the caller decides whether the unchanged request can go ahead."""
    from agent.interrupt_control import detach_undispatched_steer_rows, reattach_undispatched_steer_rows

    agent, v = r.agent, r.v
    relief = _relief_before_summary(r)
    if relief != "fallthrough" and r.moa_request is not None:
        v.pending_moa_prepared_request = r.moa_request
    if relief is not None:
        v.action = relief
        return None
    agent._deferred_prepared_pass = None
    v.compression_attempts += 1
    flow._clear_overflow_warn(agent)
    _announce_pass(r)
    v._last_preflight_pressure = r.tokens
    before = v.messages
    steers = detach_undispatched_steer_rows(agent, v.messages)
    try:
        v.messages, v.active_system_prompt = agent._compress_context(
            v.messages, r.system_message, approx_tokens=r.tokens, task_id=r.task_id, trigger="pre_api",
            **({"bypass_cooldown": True} if r.overflow else {}),
        )
        outcome = _pass_outcome(r, before)
        match outcome:
            case Failed(transient=True):  # Stop: begin_iteration breaks as interrupted
                r.refund_attempt()
                r.refund_call()
                r.rebaseline()
                v.action = "continue"
            case Failed():
                _end_timed_out_turn(r)
            case Deferred():
                r.refund_attempt()
                if v.pending_moa_prepared_request is r.moa_request:
                    v.pending_moa_prepared_request = None
                return outcome
            case Committed() | SkippedNoOp():
                flow._reset_retry_state_after_compaction(agent)
                r.guard.note_compaction(agent, elective=not r.overflow, committed=isinstance(outcome, Committed))
                # Re-baseline the flush cursor BEFORE reattaching unpersisted staged steer rows: in-place
                # compaction returns list(messages), so including staged rows here would mark them already
                # durable and drop them from SQLite on the next flush.
                r.rebaseline()
                reattach_undispatched_steer_rows(v.messages, steers)
                steers = []
                r.refund_call()
                _reenter_or_end(r)
            case _:
                assert_never(outcome)
        return None
    finally:
        reattach_undispatched_steer_rows(v.messages, steers)


def _pass_outcome(r: _Request, before: Any) -> CompactionOutcome:
    """What the pass did, by the first fact that decides it."""
    from agent.compaction.persistence.locks import context_compression_timed_out
    from agent.turn_context import timed_out_request_fits_window
    from agent.turn_interrupt_exit import is_interrupt_requested

    if is_interrupt_requested(r.agent):
        # Stop wins: a pass it cut short proves nothing, even if a timeout raced the unwind.
        return Failed("interrupted", transient=True)
    timed_out = context_compression_timed_out(r.agent)
    # A provider-proven overflow is not refuted by the local estimate fitting the window.
    if timed_out and (r.overflow or not timed_out_request_fits_window(r.agent, r.tokens)):
        return Failed("timed_out", transient=False)
    signal = flow._pass_noop_signal(r.agent, unchanged=r.v.messages is before)
    if timed_out or signal:
        return Deferred(signal or "timed_out")
    if flow._compaction_committed(r.agent, r.v.messages, before):
        return Committed(before_tokens=r.tokens, after_tokens=None)
    return SkippedNoOp("not_committed")


def _relief_before_summary(r: _Request) -> Literal["fallthrough", "continue"] | None:
    """The one pre-summary admission decision, cheapest first: grow a managed local window
    (``continue``); else, elective only, a paused guard (#163542) that admits sending as-is because the request
    plus output reserve fits the window (``fallthrough``: no prefix rewrite at all); else the recoverable
    tool-result projection when it alone re-measures under the threshold (``continue``: re-enter and re-measure,
    the send-side fit check still runs). ``None`` = summarize. Provider-proven overflow only ever takes growth or
    the summary."""
    from agent.conversation_loop import _maybe_grow_local_window

    grown = _maybe_grow_local_window(r.agent, r.compressor, r.tokens)
    if grown:
        flow._apply_grown_window(r.agent, r.compressor, grown)
    elif r.overflow:
        return None
    elif r.guard.admits_skip(r.agent, r.tokens):
        return "fallthrough"
    else:
        projected = _project_instead_of_summary(
            r.agent, r.compressor, r.v.messages, r.v.active_system_prompt, r.turn_start, r.task_id,
            current_pressure_tokens=r.tokens)
        if projected is r.v.messages:
            return None
        r.v.messages = projected
    r.refund_call()
    return "continue"


def _announce_pass(r: _Request) -> None:
    from agent.compaction.conversation_compression import PRE_API_COMPRESSION_STATUS_TEMPLATE
    from agent.compaction.route_plan import route_plan_for_agent

    # After the relief ladder: a grown local window is part of the route this pass reports.
    plan = route_plan_for_agent(r.agent, compressor=r.compressor)
    logger.info(
        "Pre-API compression: ~%s request tokens >= %s threshold (context=%s, attempt=%s/%s)",
        f"{r.tokens:,}", f"{plan.threshold_tokens:,}", f"{plan.context_window:,}" if plan.context_window else "unknown",
        r.v.compression_attempts, r.max_attempts,
    )
    flow._announce(
        r.agent, r.compressor, "pre_api", PRE_API_COMPRESSION_STATUS_TEMPLATE.format(tokens=r.tokens), r.tokens,
        threshold_tokens=plan.threshold_tokens, context_length=plan.context_window, attempt=r.v.compression_attempts,
        max_attempts=r.max_attempts,
    )


def _end_timed_out_turn(r: _Request) -> None:
    """The unchanged oversized request must not reach the provider: its overflow error would only compress the same
    transcript again with the wait budget already spent (#98722)."""
    from agent.conversation_loop import _COMPRESSION_TIMEOUT_FINAL_RESPONSE

    r.refund_call()
    v = r.v
    v.final_response, v.failed = _COMPRESSION_TIMEOUT_FINAL_RESPONSE, True
    v._compression_timeout_exhausted = True
    v._turn_exit_reason = "context_compression_timeout"
    v.action = "break"


def _reenter_or_end(r: _Request) -> None:
    """Re-measure the compacted request, unless only a reference handoff is left to answer: that must not become
    the active turn after a completed assistant response."""
    from agent.conversation_loop import _HANDOFF_SKIP_FINAL_RESPONSE, _should_skip_model_call_for_reference_handoff

    v = r.v
    if not _should_skip_model_call_for_reference_handoff(v.messages, r.user_message):
        v.action = "continue"
        return
    logger.info("Skipping post-compaction model call: reference-only handoff would be the sole active user turn (#80622)")
    v.final_response = v.final_response or _HANDOFF_SKIP_FINAL_RESPONSE
    v._turn_exit_reason = "compaction_handoff_not_actionable"
    v.action = "break"


def _warn_uncompacted(
    r: _Request, verdict: GuardDecision, reading: EngineAdmission, cooldown_reason: str | None,
) -> None:
    """The deduped overflow warnings of a request sent uncompacted."""
    from agent.compaction.protocols import NoticeSink
    from agent.compaction.route_plan import route_plan_for_agent

    if verdict.reason == "disabled":
        # The turn-context preflight re-arms it once the session is back under the window.
        window = r.compressor.context_length
        if isinstance(window, int) and 0 < window < r.tokens and isinstance(r.agent, NoticeSink):
            r.agent._warn_uncompressed_context_overflow(r.tokens, window)
    elif not r.overflow and cooldown_reason and verdict.reason == cooldown_reason and (reason := reading()[1]):
        # The engine names a block reason only when the request is over its threshold.
        threshold = route_plan_for_agent(r.agent, compressor=r.compressor).threshold_tokens
        r.agent._warn_context_overflow_blocked(reason, r.tokens, threshold)


def _settle_overflow(r: _Request, held: str | None, cooldown: Any) -> None:
    """Recovery passes are spent, or another gate blocks the forced preflight (e.g. an uncompressible one-message
    request). Fit is checked first: a rebuilt request the model can read is sent, though still over the
    threshold (exhausting would reset the chat; a second rejection finds the attempts spent). Over the window it
    fails closed, since llama.cpp may silently truncate the retry: deferred while *held* only has to be waited
    out (a held lock, a lapsing guard, a summary cooldown that a pass would buy its way through), else exhausted."""
    from agent.compaction.persistence.locks import request_fits_with_output_reserve
    from agent.conversation_loop import _compression_deferred_result, _provider_overflow_exhausted_result

    agent, v = r.agent, r.v
    admission = (
        Proceed() if request_fits_with_output_reserve(agent, r.tokens) else overflow_hold(agent, r.tokens, held)
    )
    match admission:
        case Proceed():
            if cooldown:
                # Sent on a local estimate: a second rejection while the cooldown holds defers rather than
                # compressing through it (``cooldown_resend_deferral``).
                note_cooldown_resend(agent, cooldown)
            v._provider_overflow_recovery_pending = False
        case WaitInFlight() | Refuse():
            reason = deferral_reason(admission)
            if reason is None:
                v.result = _provider_overflow_exhausted_result(
                    agent, v.messages, v.conversation_history, v.api_call_count, r.tokens, r.max_attempts,
                )
            else:
                agent._persist_session(v.messages, v.conversation_history)
                v.result = _compression_deferred_result(agent, v.messages, v.api_call_count, reason=reason)
            v.action = "return"
        case _:
            assert_never(admission)


def run_preflight_gate(
    agent: Any, *, request_pressure_tokens: Any, _moa_prepared_request: Any,
    pending_moa_prepared_request: Any, messages: Any, system_message: Any, user_message: Any,
    active_system_prompt: Any, conversation_history: Any, api_call_count: Any,
    compression_attempts: Any, max_compression_attempts: Any, effective_task_id: Any,
    final_response: Any, failed: Any, _turn_exit_reason: Any, _compression_timeout_exhausted: Any,
    _preflight_compression_blocked: Any, _provider_overflow_recovery_pending: Any,
    _last_preflight_pressure: Any, turn_compaction_guard: Any, current_turn_user_idx: Any = None,
) -> PreflightGateVerdict:
    """Run the pre-API guard chain in the original order. ``_last_preflight_pressure`` is
    consumed here (set to None) and re-armed only by a compression pass, so a blocked
    preflight never compares against a stale figure."""
    from agent.compaction.route_plan import route_plan_for_agent
    from agent.compaction.turn.admission import decision_session, overflow_needs_pass
    from agent.conversation_loop import _ollama_context_limit_error

    v = PreflightGateVerdict(
        action="fallthrough", pending_moa_prepared_request=pending_moa_prepared_request,
        messages=messages, active_system_prompt=active_system_prompt,
        conversation_history=conversation_history, api_call_count=api_call_count,
        compression_attempts=compression_attempts, final_response=final_response, failed=failed,
        _turn_exit_reason=_turn_exit_reason,
        _compression_timeout_exhausted=_compression_timeout_exhausted,
        _preflight_compression_blocked=_preflight_compression_blocked,
        _provider_overflow_recovery_pending=_provider_overflow_recovery_pending,
        _last_preflight_pressure=None,
    )
    if error := _ollama_context_limit_error(agent, request_pressure_tokens):
        return _end_on_ollama_context(agent, v, error)
    compressor = agent.context_compressor
    threshold = route_plan_for_agent(agent, compressor=compressor).threshold_tokens
    # Post-truncation re-check: a rebuilt request already under the threshold needs no forced pass. The rebuild
    # includes system prompt, request-only injections and tool schemas.
    overflow = bool(_provider_overflow_recovery_pending) and overflow_needs_pass(
        decision_session(agent), request_pressure_tokens,
    )
    if overflow and rebuilt_request_fits_window(agent, request_pressure_tokens):
        # Over the threshold but inside the window the provider just vouched for: no forced pass.
        overflow = False
        if cooldown := flow._active_cooldown(compressor):
            note_cooldown_resend(agent, cooldown)
    if _provider_overflow_recovery_pending and not overflow:
        v._provider_overflow_recovery_pending = False
    if _made_too_little_progress(_last_preflight_pressure, request_pressure_tokens, threshold):
        # Stop proactive retries this turn without consuming the shared overflow-
        # recovery budget; the provider's error handler may still compact.
        v._preflight_compression_blocked = True
    return run_preflight_compression(
        agent, v, compressor=compressor, request_pressure_tokens=request_pressure_tokens,
        provider_overflow_preflight=overflow,
        defer_preflight=lambda tokens: flow._defers_to_real_usage(agent, compressor, tokens),
        moa_prepared_request=_moa_prepared_request, system_message=system_message,
        user_message=user_message, max_compression_attempts=max_compression_attempts,
        effective_task_id=effective_task_id, turn_compaction_guard=turn_compaction_guard,
        turn_start=current_turn_user_idx if isinstance(current_turn_user_idx, int) else None,
    )


def _end_on_ollama_context(agent: Any, v: PreflightGateVerdict, error: str) -> PreflightGateVerdict:
    from agent.message_metadata import append_message

    v.final_response, v.failed = error, True
    v._turn_exit_reason = "ollama_runtime_context_too_small"
    append_message(v.messages, {"role": "assistant", "content": error})
    agent._emit_diagnostic_status("❌ Ollama runtime context is too small for Hermes tool use")
    v.api_call_count -= 1
    agent._api_call_count = v.api_call_count
    with suppress(Exception):
        agent.iteration_budget.refund()
    v.action = "break"
    return v


def _made_too_little_progress(last_pressure: int | None, pressure: int, threshold: int) -> bool:
    """Whether the last pass left the request over *threshold* and barely smaller. Compares fully assembled
    requests, not raw ``messages`` (which omit api_content, plugin injections, prefills, MoA context, ephemeral
    system text)."""
    from agent.turn_context import _compression_warrants_another_preflight_pass

    if last_pressure is None or pressure < threshold or _compression_warrants_another_preflight_pass(
        last_pressure, pressure, threshold,
    ):
        return False
    logger.warning(
        "Pre-API compression made insufficient progress: ~%s -> ~%s request tokens; skipping additional preflight passes",
        f"{last_pressure:,}", f"{pressure:,}",
    )
    return True
