"""Pre-API preflight compression gate and post-tool compression for the turn loop.

Runs once per API call after the request pressure is measured: grow a managed llama.cpp
window (last resort), or compress when over threshold (deferring on noisy estimates, in
failure cooldown, or while the review fork's first request is pending), handle the
provider-proven overflow re-check fail-closed, and emit the deduped blocked/uncompressed
overflow warnings. Nothing here imports ``agent.conversation_loop`` at module level
(cycle); loop-internal helpers resolve lazily."""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

from agent.compaction.summary import accepts_keyword_argument
from agent.context_compressor import ContextCompressor
from agent.context_engine import automatic_compaction_status_message
from agent.conversation_compression import (
    PRE_API_COMPRESSION_STATUS_TEMPLATE, _reset_read_dedup_caches, compression_blocked_transiently,
    compression_skipped_due_to_lock, context_compression_timed_out, conversation_history_after_compression,
    request_exceeds_model_window,
)
from agent.compaction.conversation_compression_feasibility import ensure_compression_feasibility_checked
from agent.compaction.prepared_compaction import defer_for_running_prepared
from agent.turn_context import (
    _review_fork_first_request_pending, compose_multimodal_context_part, timed_out_request_fits_window,
)
from agent.compaction.turn.context_compaction import (
    _apply_grown_window, _blocked_compress_reason, _clear_overflow_warn, _refund_api_call,
    _reanchor, _reset_retry_state_after_compaction,
)
from agent.compaction.turn.compaction_guard import TurnCompactionGuard
from agent.turn_interrupt_exit import is_interrupt_requested

logger = logging.getLogger("agent.conversation_loop")


@dataclass
class PreflightGateVerdict:
    """``action``: ``"fallthrough"`` (make the API call), ``"continue"`` (window grown or
    history compacted — the call/budget was refunded, re-enter the turn loop and
    re-measure), ``"break"`` (turn ends: compression timeout or non-actionable compaction
    handoff — ``final_response``/``failed``/``_turn_exit_reason`` set) or ``"return"``
    (``result`` is the turn's result dict). The other fields are the loop locals the gate
    rebinds; ``_last_preflight_pressure`` is re-armed only by a compression pass."""

    action: str
    pending_moa_prepared_request: Any
    messages: Any
    active_system_prompt: Any
    conversation_history: Any
    api_call_count: Any
    compression_attempts: Any
    final_response: Any
    failed: Any
    _turn_exit_reason: Any
    _compression_timeout_exhausted: Any
    _preflight_compression_blocked: Any
    _provider_overflow_recovery_pending: Any
    _last_preflight_pressure: Any
    result: Optional[dict[str, Any]] = None


def _refund_skipped_compression(v: PreflightGateVerdict, moa_prepared_request: Any) -> None:
    """No summary committed: refund the attempt and leave the progress blocker unarmed."""
    v.compression_attempts -= 1
    v._last_preflight_pressure = None
    if v.pending_moa_prepared_request is moa_prepared_request:
        v.pending_moa_prepared_request = None


def _compaction_committed(agent: Any, result_messages: Any, input_messages: Any) -> bool:
    """True iff ``_compress_context`` committed a summary (not aborted/unchanged)."""
    try:
        status = agent._last_compression_outcome.status
    except AttributeError:
        status = None
    if isinstance(status, str):
        return status == "committed"
    return result_messages is not input_messages


def _relief_before_summary(
    agent: Any, v: PreflightGateVerdict, compressor: Any, request_pressure_tokens: int,
    provider_overflow_preflight: bool, turn_compaction_guard: Any, turn_start: Optional[int],
    effective_task_id: Any, grow_fn: Any,
) -> Optional[str]:
    """The one pre-summary admission decision, cheapest first: grow a managed local window
    (``continue``); else, elective only, a paused guard (#163542) that admits sending as-is because
    the request plus output reserve fits the window (``fallthrough``: no prefix rewrite at all); else
    the recoverable tool-result projection when it alone re-measures under the threshold
    (``continue``: re-enter and re-measure, the send-side fit check still runs). ``None`` = summarize.
    Provider-proven overflow only ever takes growth or the summary."""
    grown = grow_fn(agent, compressor, request_pressure_tokens)
    if grown:
        # Never reached the provider: refund like the compression path does.
        _apply_grown_window(agent, compressor, grown)
        v.api_call_count = _refund_api_call(agent, v.api_call_count)
        return "continue"
    if provider_overflow_preflight:
        return None
    if turn_compaction_guard.admits_skip(agent, request_pressure_tokens):
        return "fallthrough"
    projected = _project_instead_of_summary(
        agent, compressor, v.messages, v.active_system_prompt, turn_start, effective_task_id,
        current_pressure_tokens=request_pressure_tokens)
    if projected is v.messages:
        return None
    v.messages = projected
    v.api_call_count = _refund_api_call(agent, v.api_call_count)
    return "continue"


def _compressor_window_budget(compressor: Any) -> tuple[int, int]:
    """Read ``(threshold, context_length)`` from ``CompactionPolicy`` on ``ContextCompressor``, else fallback attrs."""
    if isinstance(compressor, ContextCompressor):
        pol = compressor.policy
        return pol.threshold, pol.context_length
    return int(getattr(compressor, "threshold_tokens", 0) or 0), int(getattr(compressor, "context_length", 0) or 0)


def run_preflight_compression(
    agent: Any, v: PreflightGateVerdict, *, compressor: Any, request_pressure_tokens: int,
    provider_overflow_preflight: bool, defer_preflight: Any, moa_prepared_request: Any,
    system_message: Any, user_message: Any, max_compression_attempts: int, effective_task_id: Any,
    turn_compaction_guard: TurnCompactionGuard, turn_start: Optional[int] = None,
) -> PreflightGateVerdict:
    """Mirror of the turn-prologue guard chain (defer on noisy estimate → skip in failure
    cooldown → ``should_compress``), rebinding the loop locals on ``v`` and setting
    ``v.action``. A compression pass that never reaches the provider refunds the
    call/budget in every branch (skip, re-run, timeout) so ``api_call_count`` never
    over-reports; a lock/transient skip, or a proactive pass that timed out on a request
    that fits the window (sent uncompressed), refunds the attempt and leaves the progress
    blocker unarmed. A lock skip above a known window asks the user to retry once the
    other pass finishes. A forced provider-overflow preflight that any gate blocks fails
    closed (llama.cpp may silently truncate). ``turn_compaction_guard`` may pause the elective
    pass for the rest of the turn (#163542); a provider-proven overflow pass never consults it."""
    from agent.conversation_loop import (
        _COMPRESSION_TIMEOUT_FINAL_RESPONSE, _HANDOFF_SKIP_FINAL_RESPONSE,
        _compression_deferred_result, _maybe_grow_local_window, _provider_overflow_exhausted_result,
        _should_skip_model_call_for_reference_handoff,
    )

    def _done(action: str, result: Optional[dict[str, Any]] = None) -> PreflightGateVerdict:
        v.action, v.result = action, result
        return v

    def _exhausted_result() -> dict[str, Any]:
        return _provider_overflow_exhausted_result(
            agent, v.messages, v.conversation_history, v.api_call_count, request_pressure_tokens,
            max_compression_attempts,
        )

    agent._deferred_prepared_pass = None
    _eligible = (
        agent.compression_enabled
        and len(v.messages) > 1
        and v.compression_attempts < max_compression_attempts
    )
    if _eligible:
        # Aux clamp must land before the first compaction fires on the main-window threshold (#114707).
        # Before the cooldown read: a moved compression route clears the previous summariser's cooldown.
        ensure_compression_feasibility_checked(agent, request_pressure_tokens)
    _compression_cooldown = getattr(
        compressor, "get_active_compression_failure_cooldown", lambda: None
    )()
    if (
        _eligible
        and not _review_fork_first_request_pending(agent)
        and (not v._preflight_compression_blocked or provider_overflow_preflight)
        and (not defer_preflight(request_pressure_tokens) or provider_overflow_preflight)
        and not _compression_cooldown
        and (
            compressor.should_compress(request_pressure_tokens, ignore_cooldown=True)
            if provider_overflow_preflight and accepts_keyword_argument(compressor.should_compress, "ignore_cooldown")
            else compressor.should_compress(request_pressure_tokens)
        )
        and not defer_for_running_prepared(
            agent, v.messages, request_pressure_tokens, provider_overflow=provider_overflow_preflight
        )
    ):
        _pre_action = _relief_before_summary(
            agent, v, compressor, request_pressure_tokens, provider_overflow_preflight,
            turn_compaction_guard, turn_start, effective_task_id, _maybe_grow_local_window,
        )
        if _pre_action != "fallthrough" and moa_prepared_request is not None:
            v.pending_moa_prepared_request = moa_prepared_request
        if _pre_action is not None:
            return _done(_pre_action)
        agent._deferred_prepared_pass = None
        v.compression_attempts += 1
        # Compression is running: reset the blocked-overflow warning dedup so a
        # later blocked turn warns again.
        _clear_overflow_warn(agent)
        _threshold, _context_length = _compressor_window_budget(compressor)
        logger.info(
            "Pre-API compression: ~%s request tokens >= %s threshold "
            "(context=%s, attempt=%s/%s)",
            f"{request_pressure_tokens:,}",
            f"{_threshold:,}",
            f"{_context_length:,}" if getattr(compressor, "context_length", 0) else "unknown",
            v.compression_attempts,
            max_compression_attempts,
        )
        _pre_api_status = automatic_compaction_status_message(
            compressor,
            phase="pre_api",
            default_message=PRE_API_COMPRESSION_STATUS_TEMPLATE.format(
                tokens=request_pressure_tokens
            ),
            approx_tokens=request_pressure_tokens,
            threshold_tokens=_threshold,
            context_length=_context_length,
            model=agent.model,
            attempt=v.compression_attempts,
            max_attempts=max_compression_attempts,
        )
        if _pre_api_status:
            agent._emit_status(_pre_api_status)
        v._last_preflight_pressure = request_pressure_tokens
        _pre_api_input = v.messages
        from agent.interrupt_control import (
            detach_undispatched_steer_rows,
            reattach_undispatched_steer_rows,
            take_back_undispatched_steers,
        )
        _detached_steers = detach_undispatched_steer_rows(agent, v.messages)
        try:
            v.messages, v.active_system_prompt = agent._compress_context(
                v.messages, system_message, approx_tokens=request_pressure_tokens,
                task_id=effective_task_id, trigger="pre_api",
                **({"bypass_cooldown": True} if provider_overflow_preflight else {}),
            )
            if is_interrupt_requested(agent):
                # Stop wins: a pass cut short by Stop proves nothing (even if a timeout raced
                # the unwind), so never mark _compression_timeout_exhausted or fail closed.
                # begin_iteration then breaks as interrupted.
                v.compression_attempts -= 1
                v._last_preflight_pressure = None
                v.api_call_count = _refund_api_call(agent, v.api_call_count)
                v.conversation_history = conversation_history_after_compression(
                    agent, v.messages, v.conversation_history
                )
                return _done("continue")
            _timed_out = context_compression_timed_out(agent)
            # A provider-proven overflow is not refuted by the local estimate fitting the window.
            _send_uncompressed = (
                _timed_out and not provider_overflow_preflight
                and timed_out_request_fits_window(agent, request_pressure_tokens)
            )
            if _timed_out and not _send_uncompressed:
                # Progress-aware timeout: never reached the provider — refund the
                # call/budget and stop; an overflow retry would only re-compress.
                v.api_call_count = _refund_api_call(agent, v.api_call_count)
                v.final_response = _COMPRESSION_TIMEOUT_FINAL_RESPONSE
                v.failed = True
                v._compression_timeout_exhausted = True
                v._turn_exit_reason = "context_compression_timeout"
                return _done("break")
            _unchanged = v.messages is _pre_api_input
            _lock_skipped = _unchanged and compression_skipped_due_to_lock(agent)
            if _send_uncompressed or _lock_skipped or (_unchanged and compression_blocked_transiently(agent)):
                _refund_skipped_compression(v, moa_prepared_request)
            else:
                _reset_retry_state_after_compaction(agent)
                turn_compaction_guard.note_compaction(
                    agent,
                    elective=not provider_overflow_preflight,
                    committed=_compaction_committed(agent, v.messages, _pre_api_input),
                )
                # Re-baseline the flush cursor BEFORE reattaching unpersisted staged steer rows:
                # in-place compaction returns list(messages), so including staged rows here would
                # mark them already durable and drop them from SQLite on the next flush.
                v.conversation_history = conversation_history_after_compression(
                    agent, v.messages, v.conversation_history
                )
                reattach_undispatched_steer_rows(v.messages, _detached_steers)
                _detached_steers = []
                # Never reaches the provider on skip or re-run — refund the call/budget
                # in BOTH cases, else budget leaks and api_call_count over-reports.
                v.api_call_count = _refund_api_call(agent, v.api_call_count)
                if _should_skip_model_call_for_reference_handoff(v.messages, user_message):
                    # Reference-only handoff must not become the active turn after a
                    # completed assistant response.
                    logger.info(
                        "Skipping post-compaction model call: reference-only "
                        "handoff would be the sole active user turn (#80622)"
                    )
                    if not v.final_response:
                        v.final_response = _HANDOFF_SKIP_FINAL_RESPONSE
                    v._turn_exit_reason = "compaction_handoff_not_actionable"
                    return _done("break")
                return _done("continue")
        finally:
            reattach_undispatched_steer_rows(v.messages, _detached_steers)
        if _lock_skipped and request_exceeds_model_window(agent, request_pressure_tokens) is True:
            # This return bypasses finalize_turn. Hand back any staged correction
            # before persisting the turn that never reached the provider.
            from agent.turn_finalizer import _settle_leftover_steer

            take_back_undispatched_steers(agent, v.messages)
            v.api_call_count = _refund_api_call(agent, v.api_call_count)
            agent._persist_session(v.messages, v.conversation_history)
            result = _compression_deferred_result(agent, v.messages, v.api_call_count)
            _settle_leftover_steer(agent, result)
            return _done("return", result)
    elif provider_overflow_preflight and _compression_cooldown:
        # Provider proved the request cannot fit and the compressor is unavailable:
        # don't resend; let the next user turn retry after cooldown.
        agent._persist_session(v.messages, v.conversation_history)
        return _done("return", _compression_deferred_result(
            agent, v.messages, v.api_call_count, reason="transient_block"
        ))
    elif provider_overflow_preflight and v.compression_attempts >= max_compression_attempts:
        # All recovery passes consumed and still over threshold: fail closed —
        # llama.cpp may silently truncate an oversized retry.
        return _done("return", _exhausted_result())
    elif _eligible and not defer_preflight(request_pressure_tokens) and _compression_cooldown:
        # Summary-LLM cooldown blocks compression: deduped warning only when over
        # threshold (should_compress_info reason is None below it).
        _block_reason = _blocked_compress_reason(compressor, request_pressure_tokens)
        if _block_reason:
            agent._warn_context_overflow_blocked(
                _block_reason, request_pressure_tokens,
                int(getattr(compressor, "threshold_tokens", 0) or 0),
            )
    elif not agent.compression_enabled and len(v.messages) > 1:
        # Uncompressed session guard: compression is disabled, so warn (deduped) when
        # the request exceeds the context window; the turn-context preflight re-arms.
        _ctx_len = getattr(getattr(agent, "context_compressor", None), "context_length", None)
        if isinstance(_ctx_len, int) and _ctx_len > 0 and request_pressure_tokens > _ctx_len:
            _warn_fn = getattr(agent, "_warn_uncompressed_context_overflow", None)
            if callable(_warn_fn):
                _warn_fn(request_pressure_tokens, _ctx_len)

    if provider_overflow_preflight:
        # Any other gate blocking the forced preflight (e.g. uncompressible one-
        # message request) must fail closed: the request is proven not to fit.
        return _done("return", _exhausted_result())
    return _done("fallthrough")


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
    plugin_user_context: Any = "", ext_prefetch_cache: Any = "",
) -> PostToolCompressionVerdict:
    """Post-tool-call compression decision. Pressure comes from API-reported
    ``prompt_tokens`` (a tight lower bound; thinking models inflate completion tokens),
    ``0`` right after compression (no real count yet), else the route-aware
    overhead-inclusive estimate. Over threshold but blocked → deduped warning plus the
    deterministic tool-result-only prune, committed only when the engine returns a NEW
    list (never rebuild ``conversation_history`` for it). Elective, so ``turn_compaction_guard``
    can pause it for the rest of the turn (#163542)."""
    from agent.conversation_loop import (
        _HANDOFF_SKIP_FINAL_RESPONSE, _midturn_request_pressure_tokens,
        _should_skip_model_call_for_reference_handoff,
    )
    from agent.model_metadata import estimate_request_tokens_rough

    def _verdict(end_turn: bool) -> PostToolCompressionVerdict:
        return PostToolCompressionVerdict(
            end_turn=end_turn, messages=messages, active_system_prompt=active_system_prompt,
            conversation_history=conversation_history, compression_attempts=compression_attempts,
            final_response=final_response, turn_exit_reason=turn_exit_reason,
            current_turn_user_idx=current_turn_user_idx,
        )

    agent._deferred_prepared_pass = None
    _compressor = agent.context_compressor
    # A new checkpoint must reach the provider before stale usage can trigger
    # local compression, overflow warnings, or destructive tool-result pruning.
    if bool(getattr(_compressor, "awaiting_real_usage_after_compression", False)):
        return _verdict(False)
    # Real usage decides: the anchor is the provider's last prompt count plus a rough delta for
    # ONLY the tool results appended since (the raw last_prompt_tokens ignores them). Right after
    # a compaction (-1 sentinel) there is no real count yet: never treat the schema-heavy rough
    # figure as pressure. The whole-request rough estimate is the last resort (usage-less
    # provider, post-disconnect, gateway restart), kept route-aware (#96995/#97602).
    from agent.compaction.usage_anchor import anchored_context_tokens

    _anchored = anchored_context_tokens(messages, getattr(agent, "_usage_anchor", None))
    if _anchored is not None:
        _real_tokens = _anchored
    elif _compressor.last_prompt_tokens > 0:
        # Only prompt_tokens: thinking models inflate completion_tokens with
        # reasoning that uses no context → premature compression. (#12026)
        _real_tokens = _compressor.last_prompt_tokens
    elif _compressor.last_prompt_tokens == -1:
        _real_tokens = 0
    else:
        _real_tokens = _midturn_request_pressure_tokens(
            agent, messages, active_system_prompt or "",
            estimate_request_tokens_rough(messages, tools=agent.tools or None),
        )

    if agent.compression_enabled and compression_attempts < max_compression_attempts:
        ensure_compression_feasibility_checked(agent, _real_tokens)
    if (
        agent.compression_enabled
        and compression_attempts < max_compression_attempts
        and not bool(
            getattr(_compressor, "awaiting_real_usage_after_compression", False)
        )
        and not turn_compaction_guard.admits_skip(agent, _real_tokens)
        and _compressor.should_compress(_real_tokens)
    ):
        if defer_for_running_prepared(agent, messages, _real_tokens):
            return _verdict(False)
        _projected = _project_instead_of_summary(
            agent, _compressor, messages, active_system_prompt, current_turn_user_idx, effective_task_id,
            current_pressure_tokens=_real_tokens,
            request_context=_unstamped_request_context(
                messages, current_turn_user_idx, ext_prefetch_cache or "", plugin_user_context or "",
            ))
        if _projected is not messages:
            messages = _projected
            return _verdict(False)
        # Only a real tool-result jump that local projection couldn't absorb needs a new worker.
        if _anchored is not None and not turn_compaction_guard.paused and defer_for_running_prepared(
            agent, messages, _real_tokens, start_after_jump=True,
        ):
            return _verdict(False)
        agent._deferred_prepared_pass = None
        compression_attempts += 1
        # Compression is running: reset blocked-overflow warning dedup so a
        # future blocked turn can warn again.
        _clear_overflow_warn(agent)
        agent._safe_print("  ⟳ compacting context…")
        _post_tool_input = messages
        # Pass overhead-aware _real_tokens, not last_prompt_tokens (0 in the
        # no-usage fallback), so the overflow guard sees the true size.
        from agent.interrupt_control import (
            detach_undispatched_steer_rows,
            reattach_undispatched_steer_rows,
        )
        _detached_steers = detach_undispatched_steer_rows(agent, messages)
        _post_tool_committed = False
        try:
            messages, active_system_prompt = agent._compress_context(
                messages, system_message, approx_tokens=_real_tokens, task_id=effective_task_id, trigger="post_tool",
            )
            if messages is _post_tool_input and compression_skipped_due_to_lock(agent):
                compression_attempts -= 1
            else:
                # Re-baseline BEFORE reattaching unpersisted staged steer rows so in-place
                # compaction does not treat them as already durable in SQLite.
                conversation_history = conversation_history_after_compression(
                    agent, messages, conversation_history
                )
                _post_tool_committed = True
        finally:
            reattach_undispatched_steer_rows(messages, _detached_steers)
        if _post_tool_committed:
            turn_compaction_guard.note_compaction(
                agent, elective=True, committed=_compaction_committed(agent, messages, _post_tool_input)
            )
            if _should_skip_model_call_for_reference_handoff(messages, user_message):
                logger.info(
                    "Skipping post-tool compaction model call: "
                    "reference-only handoff would be the sole "
                    "active user turn (#80622)"
                )
                if not final_response:
                    final_response = _HANDOFF_SKIP_FINAL_RESPONSE
                turn_exit_reason = "compaction_handoff_not_actionable"
                return _verdict(True)
            current_turn_user_idx = _reanchor(agent, messages, user_message)
    elif agent.compression_enabled:
        # Over threshold but compression blocked (cooldown/anti-thrash): deduped
        # warning so context can't silently overflow. ``attempts_spent`` names the
        # attempts_exhausted lockout when the engine says RUN but the per-turn
        # budget is spent (#101889). A turn-paused guard already warned once: no attempts claim.
        _block_reason = _blocked_compress_reason(
            _compressor, _real_tokens,
            attempts_spent=None if turn_compaction_guard.paused else compression_attempts,
        )
        if _block_reason:
            agent._warn_context_overflow_blocked(
                _block_reason, _real_tokens, int(getattr(_compressor, "threshold_tokens", 0) or 0)
            )
        from agent.interrupt_control import (
            detach_undispatched_steer_rows,
            reattach_undispatched_steer_rows,
        )
        _detached_steers = detach_undispatched_steer_rows(agent, messages)
        try:
            messages = _proactive_tool_result_prune(
                agent, _compressor, messages, _real_tokens, turn_start=current_turn_user_idx,
                effective_task_id=effective_task_id)
        finally:
            reattach_undispatched_steer_rows(messages, _detached_steers)
    return _verdict(False)


def _project_instead_of_summary(
    agent: Any, compressor: Any, messages: list, system_prompt: Any, turn_start: int | None, effective_task_id: Any,
    *, current_pressure_tokens: int = 0, request_context: str = "",
) -> list:
    """Before an elective summary: the recoverable tool-result prune (byte-exact archive + pointer stub,
    running turn kept), committed only when the projected request re-measures under the threshold. Returns
    the projected list, else the same ``messages`` object (summary proceeds on untouched rows, so the
    summarizer still reads the originals). The summary would rewrite the prefix anyway, so the prune enters
    on its cold-cache gate; its runway/credit accounting follows the real cache state.

    Fit: the projected rows rewrite the anchored prefix, so they are re-measured rough. Everything the caller's
    pressure carried beyond the rough rows (the provider-vs-rough gap of an anchored reading, request-only
    prefill/system/turn context, the assembled extras) is kept as one overhead, or the request-only part
    alone when the caller measured less (``request_context``: the turn's plugin/memory context the next
    request adds). Under a usage anchor that prices the rows, the projected request is read through the anchor
    re-priced for the rewrite (the provider count less the removed rough size: the whole gap kept), which is
    installed on commit, so the next request assembly reads the same anchored figure; it is never floored at
    the pre-projection real reading, which priced the bodies being stubbed. Without such an anchor the next
    assembly floors at the last real reading, so the fit does too. A MoA route is never projected: its advisor
    guidance is request-only, absent from the anchor and unknown post-tool. The rewrite holds the session
    compression lock (skipped while another holder has it) and releases it before any fallback summary.
    Engines without explicit ``accept`` are not projected."""
    if _prune_hook(compressor, explicit_accept=True) is None or agent.provider == "moa":
        return messages
    from agent import turn_context as _tc
    from agent.codex_responses_adapter import has_replayable_native_compaction_checkpoint
    from agent.conversation_loop import _pressure_with_real_floor
    from agent.interrupt_control import detach_undispatched_steer_rows, reattach_undispatched_steer_rows
    from agent.prompt_cache_clock import prompt_cache_is_cold
    from agent.compaction.usage_anchor import anchored_context_tokens, repriced_usage_anchor

    if has_replayable_native_compaction_checkpoint(agent, messages):
        # Rows before a replayable native Responses checkpoint are excluded from the wire request,
        # so stubbing them removes zero wire bytes while repricing would falsely drop prompt_tokens.
        return messages

    pressure = int(current_pressure_tokens or 0)
    rough_before = _tc._preflight_request_tokens(agent, messages, system_prompt or "", anchored=False)
    request_only = _request_only_tokens(agent, request_context)
    overhead = max(pressure - rough_before, request_only)
    anchor = agent._usage_anchor
    anchored_before = anchored_context_tokens(messages, anchor)
    carried = max(pressure - anchored_before, 0) if anchored_before is not None else 0
    with _session_compression_lock(agent) as locked:
        if not locked:
            return messages
        detached = detach_undispatched_steer_rows(agent, messages)
        result, repriced = messages, None
        try:
            def _projected_pressure(projected: list) -> int:
                measured = [*projected, *detached] if detached else projected
                rough = _tc._preflight_request_tokens(agent, measured, system_prompt or "", anchored=False)
                anchor_after = repriced_usage_anchor(anchor, messages, projected) if anchored_before is not None else None
                reading = anchored_context_tokens(measured, anchor_after) if anchor_after is not None else None
                if reading is None:
                    return _pressure_with_real_floor(compressor, rough + overhead)
                return max(reading + carried, rough + request_only)

            result = _proactive_tool_result_prune(
                agent, compressor, messages, 0, turn_start=turn_start, effective_task_id=effective_task_id,
                cold_cache=True, account_as_cold=prompt_cache_is_cold(agent),
                accept=lambda projected: not compressor.should_compress(_projected_pressure(projected)))
            if result is not messages:
                # Re-priced on the rows without staged steers, before they are reattached.
                repriced = _repriced_anchors(agent, anchor if anchored_before is not None else None, messages, result)
        finally:
            reattach_undispatched_steer_rows(result, detached)
        if repriced is not None:
            _commit_projected_sizes(agent, compressor, anchor, *repriced)
    return result


def _repriced_anchors(agent: Any, anchor: Any, before: list, after: list) -> tuple[Optional[dict], Any]:
    """``(usage anchor, turn-base anchor)`` re-priced for a committed projection. The usage anchor is None when
    none priced *before*. The turn base is the same re-priced object when it was the same anchor (identity is
    what ``release_discarded_reply`` compares), else re-priced on its own, else left as it was."""
    from agent.compaction.usage_anchor import repriced_usage_anchor

    usage = repriced_usage_anchor(anchor, before, after) if anchor is not None else None
    turn_base = agent._turn_base_usage_anchor
    if turn_base is anchor and usage is not None:
        return usage, usage
    if isinstance(turn_base, dict) and turn_base is not anchor:
        return usage, repriced_usage_anchor(turn_base, before, after) or turn_base
    return usage, turn_base


def _commit_projected_sizes(agent: Any, compressor: Any, anchor: Any, usage: Optional[dict], turn_base: Any) -> None:
    """After a committed projection no recorded context size may still describe the pre-projection rows:
    install the re-priced anchors, let the engine roll back a speculative seed and credit its real readings by
    the provider count the anchor lost (the gap kept), and move the interrupted-turn display snapshot along so
    a Stop before any response cannot restore a pre-projection count."""
    from agent.compaction.stubs import ProactivePruneMixin
    from agent.compaction.usage_anchor import set_usage_anchor

    credit = 0
    if usage is not None:
        credit = int(anchor["prompt_tokens"]) - int(usage["prompt_tokens"])
        set_usage_anchor(agent, usage, turn_base=turn_base is usage, reading=False)
    if turn_base is not usage:
        agent._turn_base_usage_anchor = turn_base
    if not isinstance(compressor, ProactivePruneMixin):
        return
    compressor.note_projection_committed(credit)
    snapshot = agent._turn_preflight_display_snapshot
    if isinstance(snapshot, int) and not isinstance(snapshot, bool):
        agent._turn_preflight_display_snapshot = compressor.last_prompt_tokens


def _unstamped_request_context(
    messages: list[dict[str, Any]], current_turn_user_idx: int,
    ext_prefetch_cache: str, plugin_user_context: str,
) -> str:
    """Return turn-injected context only when not already stamped onto the measured user row."""
    ctx = compose_multimodal_context_part(ext_prefetch_cache, plugin_user_context) or ""
    if not ctx or not (0 <= current_turn_user_idx < len(messages)):
        return ctx
    row = messages[current_turn_user_idx]
    if not isinstance(row, dict):
        return ctx
    api_content = row.get("api_content")
    if isinstance(api_content, str) and ctx in api_content:
        return ""
    content = row.get("content")
    if isinstance(content, list) and any(
        isinstance(part, dict) and isinstance(part.get("text"), str) and ctx in part["text"]
        for part in content
    ):
        return ""
    return ctx


def _request_only_tokens(agent: Any, request_context: str) -> int:
    """Rough tokens the next request adds outside the transcript and the active system prompt: prefill
    messages, the ephemeral system prompt and the turn's injected plugin/memory context."""
    from agent.model_metadata import estimate_messages_tokens_rough, estimate_tokens_rough

    prefill, ephemeral = agent.prefill_messages, agent.ephemeral_system_prompt
    return (
        (estimate_messages_tokens_rough(prefill) if isinstance(prefill, list) and prefill else 0)
        + (estimate_tokens_rough(ephemeral) if isinstance(ephemeral, str) and ephemeral else 0)
        + (estimate_tokens_rough(request_context) if request_context else 0)
    )


@contextlib.contextmanager
def _session_compression_lock(agent: Any) -> Iterator[bool]:
    """Hold the durable session compression lock for an elective history rewrite. Yields ``False`` (skip)
    while another holder has it or the lock lookup/acquire fails; ``True`` without a lock only where the
    summary path also runs unlocked (no store or session, or a store without the lock API)."""
    from agent.agent_init_session import agent_interface
    from agent.conversation_compression import _compression_lock_holder, _resolve_lock_api

    db, sid, store = agent._session_db, agent.session_id or "", agent_interface(agent)
    try_acquire, lookup_error = _resolve_lock_api(db, store)
    if lookup_error is None and (try_acquire is None or not sid):
        yield True
        return
    holder = _compression_lock_holder(agent)
    try:
        acquired = lookup_error is None and bool(try_acquire(sid, holder, ttl_seconds=300.0))
    except Exception:  # health: allow BLE001 -- a failed acquire skips the elective rewrite (fail closed)
        logger.debug("projection compression lock acquire failed; skipping", exc_info=True)
        acquired = False
    if not acquired:
        yield False
        return
    try:
        yield True
    finally:
        try:
            if store is not None:
                store.coordination.release_compression_lock(session_id=sid, holder=holder)
            elif db is not None:
                db.release_compression_lock(sid, holder)
        except Exception:  # health: allow BLE001 -- the holder-scoped lease expires on its TTL
            logger.warning("projection compression lock release failed (session=%s)", sid, exc_info=True)


def _prune_hook(compressor: Any, *, explicit_accept: bool = False) -> Any:
    """The engine's ``prune_tool_results_only`` hook, or None. ``explicit_accept``: only an engine that
    declares ``accept`` by name (a ``**kwargs`` hook would ignore the fit check and commit anyway)."""
    prune = getattr(compressor, "prune_tool_results_only", None)
    if not callable(prune) or (explicit_accept and not accepts_keyword_argument(prune, "accept", explicit=True)):
        return None
    return prune


def _proactive_tool_result_prune(
    agent: Any, compressor: Any, messages: list, current_tokens: int, *, turn_start: int | None = None,
    effective_task_id: Any = None, cold_cache: bool | None = None, accept: Any = None,
    account_as_cold: bool | None = None,
) -> list:
    """Proactive tool-result prune (deterministic, no LLM, keeps tail): the pruned list when one
    committed, else the same ``messages`` object. No-op unless proactive_prune_tokens is exceeded;
    commits only past proactive_prune_min_reclaim_tokens so cache breaks stay episodic.

    Withheld while compression.checkpoint_required is armed: the prune rewrites the durable
    transcript between compactions, so no checkpoint precedes it. Gating here, not in the
    compressor, also covers engines that override the hook. Suppression, not refusal (it runs per
    tool iteration); the material stays in context for the checkpointed threshold compaction.
    """
    if getattr(agent, "compression_checkpoint_required", False) is True:
        from agent.compaction.conversation_compression_checkpoint import (
            _prune_would_have_run, _record_checkpoint_gate_suppression,
        )

        if _prune_would_have_run(compressor, current_tokens):
            _record_checkpoint_gate_suppression(agent, "the proactive tool-result prune")
        return messages
    prune = _prune_hook(compressor, explicit_accept=accept is not None)
    if prune is None:
        return messages
    # The built-in prunes only a session with a store row; it opts in to that gate, so a plugin engine
    # that keeps its own originals is never held to the built-in's private fields.
    if getattr(compressor, "prune_needs_session_store", False) and not (
            getattr(compressor, "_session_db", None) is not None and getattr(compressor, "_session_id", "")):
        return messages
    kwargs: dict[str, Any] = {"current_tokens": current_tokens}
    if accept is not None:
        kwargs["accept"] = accept
    if accepts_keyword_argument(prune, "cold_cache"):  # older plugin engines keep their signature
        from agent.prompt_cache_clock import prompt_cache_is_cold

        kwargs["cold_cache"] = prompt_cache_is_cold(agent) if cold_cache is None else cold_cache
    if account_as_cold is not None and accepts_keyword_argument(prune, "account_as_cold"):
        kwargs["account_as_cold"] = account_as_cold
    if isinstance(turn_start, int) and accepts_keyword_argument(prune, "turn_start"):
        kwargs["turn_start"] = turn_start  # the running turn is never shortened
    try:
        pruned_msgs, pruned_n = prune(messages, **kwargs)
    except Exception:
        logger.debug("proactive tool-result prune failed; skipping", exc_info=True)
        return messages
    # Standard no-op caller contract: only commit when the engine returned a NEW list object
    # with a non-zero count. Do NOT rebuild conversation_history: rows already carry
    # _DB_PERSISTED_MARKER, and on a stale in-place flag the helper could seed unpersisted rows.
    if not pruned_n or pruned_msgs is messages:
        return messages
    from agent.compaction.compaction_events import publish_prune

    publish_prune(agent, messages, pruned_msgs, pruned_n)
    if effective_task_id is not None:
        # A committed prune is a content-loss boundary like compaction: demoted skill_view / read_file
        # bodies survive only as one-line markers, so the repeat-read dedup must stop answering
        # "unchanged" for them or the reload the marker asks for is refused.
        _reset_read_dedup_caches(effective_task_id, session_id=agent.session_id or "")
    return pruned_msgs
