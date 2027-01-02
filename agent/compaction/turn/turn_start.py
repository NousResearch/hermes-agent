"""Turn-start compaction for ``build_turn_context``, in order: idle-triggered compaction (opt-in, wall-clock gap),
preflight compression (token threshold) or the uncompressed-session warning re-arm, then the cold-cache prune."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agent.compaction.turn import preflight_flow as flow
from agent.compaction.turn.preflight_flow import CompactionOutcome, _turn_context_logger
from agent.compaction.turn.projection import _project_instead_of_summary

if TYPE_CHECKING:
    from agent.compaction.guard import GuardDecision


def run_turn_start_compaction(
    agent: Any, *, messages: list[dict[str, Any]], system_message: str | None,
    active_system_prompt: str | None, conversation_history: list[dict[str, Any]] | None,
    current_turn_user_idx: int, user_message: Any, effective_task_id: str, plugin_user_context: str = "",
) -> CompactionOutcome:
    """Idle compaction, preflight compression (or the uncompressed guard), then the cold-cache prune.
    ``plugin_user_context``: this turn's ``pre_llm_call`` context, which the next request adds."""
    from agent.compaction.stubs import turn_start_cold_prune

    out = CompactionOutcome(
        messages=messages, active_system_prompt=active_system_prompt,
        conversation_history=conversation_history, current_turn_user_idx=current_turn_user_idx,
    )
    # A Stop during the idle pass skips preflight; the loop's first iteration ends the turn interrupted.
    if not _idle_compaction(agent, out, system_message, user_message, effective_task_id):
        _preflight_compression(agent, out, system_message, user_message, effective_task_id, plugin_user_context)
        turn_start_cold_prune(agent, out, effective_task_id)
    return out


def _compress(
    agent: Any, out: CompactionOutcome, system_message: str | None, effective_task_id: str, tokens: int, trigger: str,
) -> bool:
    """One pass over ``out``. True when it rebuilt the rows: every skip path returns the INPUT list object."""
    before = out.messages
    out.messages, out.active_system_prompt = agent._compress_context(
        before, system_message, approx_tokens=tokens, task_id=effective_task_id, trigger=trigger,
    )
    return out.messages is not before


def _rebaseline(agent: Any, out: CompactionOutcome) -> None:
    from agent.compaction.transcript_anchors import conversation_history_after_compression

    out.conversation_history = conversation_history_after_compression(agent, out.messages, out.conversation_history)


# ── Idle compaction ──


def idle_reference_timestamp(messages: list[Any], current_turn_user_idx: int | None) -> float | None:
    """Newest ``timestamp`` among the transcript rows that precede this turn's user message.

    This is the idle reference for idle compaction (#79357). The in-memory ``_last_activity_ts``
    cannot serve: every turn entry re-stamps it before the idle check runs (the durable turn
    lease's ``start()``, the gateway's cached-agent reset), and a rebuilt agent (cache eviction,
    restart) starts with it set to construction time — so the measured gap was always ~0. The
    transcript's own timestamps survive all three. Returns ``None`` when no prior row carries a
    usable timestamp, so the caller can fall back to the in-memory clock.
    """
    end = current_turn_user_idx if isinstance(current_turn_user_idx, int) and current_turn_user_idx >= 0 else len(messages)
    stamps = (msg.get("timestamp") for msg in messages[:end] if isinstance(msg, dict))
    return max(
        (float(ts) for ts in stamps if isinstance(ts, (int, float)) and not (isinstance(ts, bool) or ts <= 0)), default=None,
    )


@dataclass(frozen=True)
class IdleAdmission:
    """What the idle gates measured when they admitted a compaction."""

    tokens: int
    floor_tokens: int
    last_compaction_tokens: int


def idle_compaction_admission(
    agent: Any, messages: list[Any], system_prompt: str, idle_gap: float,
) -> IdleAdmission | None:
    """The idle gates (``_should_idle_compact``) for *messages* after *idle_gap* seconds, shared by the
    turn-start trigger and the gateway's background run: None when they refuse."""
    from agent import turn_context as _tc
    from agent.compaction.route_plan import summary_floor_tokens
    from agent.compaction.turn.admission import compaction_config

    compressor = agent.context_compressor
    # A live or restored native checkpoint must reach its issuer once so real usage, rather than an opaque
    # ciphertext estimate, decides whether local compression is still needed.
    if flow._awaiting_real_usage(compressor):
        return None
    # Route-aware pressure: on compacted native-Codex sessions the durable figure
    # overstates the wire, so reuse the preflight estimator.
    admission = IdleAdmission(
        tokens=_tc._preflight_request_tokens(agent, messages, system_prompt),
        # The post-compression target size (0 for an engine without the built-in compressor's ratio), and what
        # the previous pass actually produced: a thread below either is not worth summarising.
        floor_tokens=summary_floor_tokens(compressor),
        last_compaction_tokens=flow._last_compaction_tokens(compressor),
    )
    admitted = _tc._should_idle_compact(
        enabled=agent.compression_enabled,
        idle_after_seconds=compaction_config(agent).compression_idle_compact_after_seconds,
        idle_gap_seconds=idle_gap, tokens=admission.tokens, floor_tokens=admission.floor_tokens,
        cooldown_active=bool(flow._active_cooldown(compressor)), last_compaction_tokens=admission.last_compaction_tokens,
    )
    return admission if admitted else None


def _idle_compaction(
    agent: Any, out: CompactionOutcome, system_message: str | None, user_message: Any, effective_task_id: str,
) -> bool:
    """Idle-triggered compaction (opt-in; ``idle_compact_after_seconds``): fires on the
    wall-clock gap since the newest pre-turn transcript row (``idle_reference_timestamp``;
    ``_last_activity_ts`` only as a fallback); a cheap gap check gates the estimate.
    Returns True when a compaction pass ran and an interrupt is pending after it."""
    from agent.compaction.conversation_compression import IDLE_COMPACTION_STATUS_TEMPLATE
    from agent.compaction.turn.admission import compaction_config
    from agent.turn_context import save_input_before_compaction
    from agent.turn_interrupt_exit import is_interrupt_requested

    idle_after = compaction_config(agent).compression_idle_compact_after_seconds
    if not (agent.compression_enabled and idle_after > 0 and out.messages):
        return False
    now = time.time()
    reference = idle_reference_timestamp(out.messages, out.current_turn_user_idx)
    if reference is None:
        # Stamped by the activity tracker once the agent did anything; a fresh agent has no stamp yet.
        reference = vars(agent).get("_last_activity_ts", now)
    gap = now - reference
    if gap < idle_after:
        return False
    admitted = idle_compaction_admission(agent, out.messages, out.active_system_prompt or "", gap)
    if admitted is None or not save_input_before_compaction(agent, out.messages, out.conversation_history):
        return False
    last = admitted.last_compaction_tokens
    _turn_context_logger.info(
        "Idle compaction: %ss idle >= %ss, ~%s tokens > %s floor (last compaction produced ~%s) (session %s)",
        int(gap), idle_after, f"{admitted.tokens:,}", f"{admitted.floor_tokens:,}", f"{last:,}" if last > 0 else "n/a",
        agent.session_id or "none",
    )
    flow._announce(
        agent, agent.context_compressor, "idle",
        IDLE_COMPACTION_STATUS_TEMPLATE.format(idle_seconds=int(gap), tokens=admitted.tokens),
        admitted.tokens, idle_seconds=int(gap),
    )
    if _compress(agent, out, system_message, effective_task_id, admitted.tokens, "idle"):
        _rebaseline(agent, out)
        out.current_turn_user_idx = flow._reanchor(agent, out.messages, user_message)
    return is_interrupt_requested(agent)


# ── Preflight compression ──


def _codex_native_auto_compaction(agent: Any) -> bool:
    """Codex app-server threads are compacted by the codex agent itself; Hermes only
    initiates compaction in "hermes" mode."""
    from agent.compaction.route_plan import codex_app_server_owns_compaction
    from agent.compaction.turn.admission import compaction_config

    return codex_app_server_owns_compaction(agent.api_mode, compaction_config(agent).codex_app_server_auto_compaction)


def _measured_prompt_tokens(compressor: Any) -> int:
    """The engine's own count for the last request (``RealUsageLedger``), 0 when it keeps no such ledger:
    the one figure that sees a system prompt and tool schemas carrying a short transcript over the trigger."""
    from agent.compaction.host_views import last_real_prompt_tokens

    return int(last_real_prompt_tokens(compressor) or 0)


def _needs_assembled_check(agent: Any, tokens: int, measured: int) -> bool:
    """A rewind invalidated the anchor, or the new input grew into the previous request's output reserve.

    Either way the turn-start figure is not a priced reading of the request about to be sent: the assembled
    pre-API pass re-measures it (with the provider's usage behind it) and owns that decision."""
    from agent.compaction.persistence.locks import request_exceeds_model_window, request_fits_with_output_reserve

    if not vars(agent).get("_request_pressure_anchored"):
        return vars(agent).get("_usage_anchor") is not None
    return (
        # The previous response priced the input, not this turn's output cap.
        request_exceeds_model_window(agent, measured) is False
        and request_exceeds_model_window(agent, tokens) is False
        and not request_fits_with_output_reserve(agent, tokens)
    )


def _preflight_compression(
    agent: Any, out: CompactionOutcome, system_message: str | None, user_message: Any,
    effective_task_id: str, plugin_user_context: str = "",
) -> None:
    """Preflight context compression; the cheap pre-check gates the full estimate
    (see ``_should_run_preflight_estimate`` for the OR semantics). The trigger, the protected rows
    and whether Hermes compacts this route at all come from the route plan."""
    from agent import turn_context as _tc
    from agent.compaction.route_plan import route_plan_for_agent
    from agent.compaction.turn.admission import RequestFacts

    agent._turn_received_provider_response = False
    agent._turn_preflight_display_snapshot = None
    if not agent.compression_enabled:
        _rearm_uncompressed_overflow_warn(agent, out.messages, out.active_system_prompt)
        return
    compressor = agent.context_compressor
    flow._lift_structural_backoff(compressor, len(out.messages))
    plan = route_plan_for_agent(agent, compressor=compressor)
    if _tc._review_fork_first_request_pending(agent) or not _tc._should_run_preflight_estimate(
        out.messages, plan.protect_first_n, plan.protect_last_n, plan.threshold_tokens,
        real_prompt_tokens=(measured := _measured_prompt_tokens(compressor)),
    ):
        return
    tokens = _tc._preflight_request_tokens(agent, out.messages, out.active_system_prompt or "")
    if (
        measured >= plan.threshold_tokens
        and _needs_assembled_check(agent, tokens, measured)
        and not _tc._should_run_preflight_estimate(
            out.messages, plan.protect_first_n, plan.protect_last_n, plan.threshold_tokens,
        )
    ):
        # When only the previous prompt opened the gate and its fit no longer holds,
        # keep the assembled pre-API pass rather than judging a rebuild on rough usage.
        return
    agent._turn_preflight_display_snapshot = flow._display_snapshot(compressor)
    deferred = flow._defers_to_real_usage(agent, compressor, tokens)
    if not deferred:
        flow._seed_display(compressor, tokens)
    cooldown = flow._active_cooldown(compressor)
    facts = RequestFacts(
        cooldown=flow._cooldown_block_reason(cooldown), defer_to_real_usage=deferred,
        host_owns_compaction=plan.strategy == "native_codex",
    )
    verdict, _ = flow._request_verdict(agent, compressor, tokens, facts=facts)
    allow = verdict.allow
    if allow and _grow_window(agent, compressor, tokens):
        route_plan_for_agent(agent, compressor=compressor)  # the grown window re-resolves the route
        allow = flow._request_verdict(agent, compressor, tokens, facts=facts)[0].allow
    if allow:
        _run_preflight_passes(
            agent, out, compressor, tokens, system_message, effective_task_id, plugin_user_context=plugin_user_context,
        )
    elif blocked := _held_reason(agent, compressor, verdict, facts.cooldown, cooldown, tokens, plan.threshold_tokens):
        # Over threshold but compression blocked: surface a deduped warning so the
        # user can /new or /compress instead of a silent provider limit.
        agent._warn_context_overflow_blocked(blocked, tokens, plan.threshold_tokens)
    else:
        flow._clear_overflow_warn(agent)
        # Engine maintenance only when no hold applies: a cooldown, a deferred estimate or a codex-native
        # route keeps the engine hook unconsulted.
        if not (cooldown or deferred or facts.host_owns_compaction):
            _engine_preflight_maintenance(agent, out, compressor, tokens, system_message, effective_task_id)
    if out.compressed:
        # Compression rebuilt the list, so the pre-compression user index is stale.
        # Exact-content match first so a todo-snapshot can't steal it.
        out.current_turn_user_idx = flow._reanchor(agent, out.messages, user_message)


def _held_reason(
    agent: Any, compressor: Any, verdict: GuardDecision, cooldown_reason: str | None, cooldown: Any, tokens: int,
    threshold: int,
) -> str | None:
    """Log why the request is not compacted; the latch to warn about, or None when nothing worth a warning
    blocks it (a cooldown under the threshold included)."""
    from agent.compaction.turn.admission import (
        DEFER_TO_REAL_USAGE, HOST_OWNS_COMPACTION, compaction_config, is_latch_block,
    )

    in_cooldown = cooldown_reason is not None and verdict.reason == cooldown_reason
    if verdict.reason == DEFER_TO_REAL_USAGE:
        _turn_context_logger.info(
            "Skipping preflight compression: rough estimate ~%s >= %s is not anchored on "
            "real usage (last real provider prompt %s); deferring to the next response",
            f"{tokens:,}", f"{threshold:,}", f"{compressor.last_real_prompt_tokens:,}",
        )
    elif in_cooldown:
        _turn_context_logger.info(
            "Skipping preflight compression: same-session cooldown active (~%s seconds remaining, session %s)",
            int(cooldown.get("remaining_seconds", 0.0)), agent.session_id or "none",
        )
    elif verdict.reason == HOST_OWNS_COMPACTION:
        _turn_context_logger.info(
            "Skipping Hermes preflight compression for codex app-server "
            "(mode=%s); Hermes will not start thread compaction here.",
            compaction_config(agent).codex_app_server_auto_compaction,
        )
    if not is_latch_block(verdict) or (in_cooldown and tokens < threshold):
        return None
    return verdict.reason


def _grow_window(agent: Any, compressor: Any, tokens: int) -> bool:
    """Managed local runtime: growing the window beats compressing."""
    try:
        from agent.conversation_loop import _maybe_grow_local_window

        grown = _maybe_grow_local_window(agent, compressor, tokens)
    except Exception:  # health: allow BLE001 -- growth is optional; the pass still compresses
        _turn_context_logger.debug("local window growth failed; compressing instead", exc_info=True)
        return False
    if grown:
        flow._apply_grown_window(agent, compressor, grown)
    return bool(grown)


def _run_preflight_passes(
    agent: Any, out: CompactionOutcome, compressor: Any, tokens: int,
    system_message: str | None, effective_task_id: str, *, plugin_user_context: str = "",
) -> None:
    """Threshold-triggered preflight passes (honor ``compression.max_attempts`` like
    the loop's sites, default 3), after the recoverable projection when it alone fits."""
    from agent.compaction.conversation_compression import PREFLIGHT_COMPRESSION_STATUS_TEMPLATE
    from agent.compaction.modes.prepared import defer_for_running_prepared
    from agent.compaction.turn.admission import compaction_config
    from agent.turn_context import save_input_before_compaction

    if defer_for_running_prepared(agent, out.messages, tokens, active_system_prompt=out.active_system_prompt):
        _turn_context_logger.info(
            "Preflight compression deferred: matching prepared pass still running and request fits "
            "(~%s tokens, ctx %s, session %s)",
            f"{tokens:,}", f"{compressor.context_length:,}", agent.session_id or "none",
        )
        return
    agent._deferred_prepared_pass = None
    if not save_input_before_compaction(agent, out.messages, out.conversation_history):
        return  # a deferral, like a held compression lock: later passes this turn stay available
    projected = _project_before_summary(agent, out, compressor, tokens, effective_task_id, plugin_user_context)
    flow._clear_overflow_warn(agent)
    if projected:
        return
    out.compressed = True
    threshold, window = compressor.threshold_tokens, compressor.context_length
    _turn_context_logger.info(
        "Preflight compression: ~%s tokens >= %s threshold (model %s, ctx %s)",
        f"{tokens:,}", f"{threshold:,}", agent.model, f"{window:,}",
    )
    flow._announce(
        agent, compressor, "preflight", PREFLIGHT_COMPRESSION_STATUS_TEMPLATE.format(tokens=tokens, threshold=threshold),
        tokens, threshold_tokens=threshold, context_length=window,
    )
    for _ in range(compaction_config(agent).max_compression_attempts):
        remaining = _preflight_pass(agent, out, compressor, tokens, system_message, effective_task_id)
        if remaining is None:
            return
        tokens = remaining


def _rough_overflow_after_commit(agent: Any, compressor: Any, before: int, after: int) -> bool:
    """Whether *after* is a rough count that cannot prove the rebuilt request is unsendable.

    A committed pass drops the usage anchor, so the re-estimate charges the system prompt and every tool
    schema at heuristic rates. On a short, schema-heavy turn that rough figure can pass the model window
    while the priced request that just fit did not: the provider is the one that can refute it."""
    from agent.compaction.persistence.locks import request_exceeds_model_window, request_fits_with_output_reserve

    return (
        not vars(agent).get("_request_pressure_anchored")
        and flow._awaiting_real_usage(compressor)
        and request_fits_with_output_reserve(agent, before)
        and request_exceeds_model_window(agent, after) is True
    )


def _preflight_pass(
    agent: Any, out: CompactionOutcome, compressor: Any, tokens: int, system_message: str | None, effective_task_id: str,
) -> int | None:
    """One threshold pass: the request's new size when another pass is due and likely to help, else None."""
    from agent import turn_context as _tc
    from agent.compaction.conversation_compression import compression_skipped_due_to_lock
    from agent.turn_interrupt_exit import is_interrupt_requested

    rows = len(out.messages)
    anchored = vars(agent).get("_request_pressure_anchored") is True
    rebuilt = _compress(agent, out, system_message, effective_task_id, tokens, "turn_start_threshold")
    if is_interrupt_requested(agent):
        # A pass that Stop cut short proves nothing; never fail closed on it.
        _rebaseline(agent, out)
        return None
    if not rebuilt and compression_skipped_due_to_lock(agent):
        # A temporary DEFER, not proof the transcript cannot compress: the insufficient-progress blocker stays
        # unarmed (the loop's error handlers keep their provider-proven retry budget) and the lock winner is
        # shrinking the same session concurrently (#69870).
        _turn_context_logger.info(
            "Preflight compression deferred: compression lock held by another path (session %s)",
            agent.session_id or "none",
        )
        return None
    # Re-estimate so size-only compression (same rows, fewer tokens) counts as progress.
    after = _tc._preflight_request_tokens(agent, out.messages, out.active_system_prompt or "")
    if anchored and rebuilt and _rough_overflow_after_commit(agent, compressor, tokens, after):
        # The pass succeeded and the request it produced still fits the window: send it to the provider
        # instead of failing closed on a rough overcount the commit itself created.
        _rebaseline(agent, out)
        flow._reset_retry_state_after_compaction(agent)
        return None
    if not _tc.compression_made_progress(rows, len(out.messages), tokens, after):
        _tc._fail_closed_after_preflight_timeout(agent, after)
        _tc._fail_closed_on_insufficient_progress(agent, after)
        out.blocked = True
        return None
    _rebaseline(agent, out)
    flow._reset_retry_state_after_compaction(agent)
    if not flow._request_verdict(agent, compressor, after)[0].allow:
        return None
    if _tc._compression_warrants_another_preflight_pass(tokens, after, compressor.threshold_tokens):
        return after
    out.blocked = True
    _turn_context_logger.warning(
        "Preflight compression made insufficient progress: ~%s -> ~%s request tokens; skipping additional passes",
        f"{tokens:,}", f"{after:,}",
    )
    # Sub-5% progress on a request still above the window: no further pass will get under it.
    _tc._fail_closed_on_insufficient_progress(agent, after)
    return None


def _project_before_summary(
    agent: Any, out: CompactionOutcome, compressor: Any, preflight_tokens: int, effective_task_id: str,
    plugin_user_context: str,
) -> bool:
    """The pre-API/post-tool projection owner at turn start, after the input is saved: True when it committed
    (no summary this turn start; the loop's pre-API gate re-measures the assembled request). The turn-start
    reading predates this turn's ``pre_llm_call`` context (stamped after compaction), so it is added to the
    pressure handed over; an anchored reading already carries the provider gap and prefill/ephemeral. External
    memory prefetch also lands after compaction, at an unknown size: with a memory manager, summarize as before."""
    from agent.model_metadata import estimate_tokens_rough

    if flow._prune_hook(compressor, explicit_accept=True) is None or agent._memory_manager:
        return False
    projected = _project_instead_of_summary(
        agent, compressor, out.messages, out.active_system_prompt, out.current_turn_user_idx, effective_task_id,
        current_pressure_tokens=preflight_tokens + estimate_tokens_rough(plugin_user_context),
        request_context=plugin_user_context)
    if projected is out.messages:
        return False
    out.messages = projected
    return True


def _engine_preflight_maintenance(
    agent: Any, out: CompactionOutcome, compressor: Any, tokens: int, system_message: str | None, effective_task_id: str,
) -> None:
    """Engine-driven sub-threshold preflight maintenance: engines overriding
    ``should_compress_preflight()`` get exactly ONE ``compress()`` pass; a no-op never
    touches ``blocked``."""
    from agent.compaction.transcript_anchors import conversation_history_after_compression
    from agent.context_engine.contract import ContextEngine
    from agent.turn_context import save_input_before_compaction

    if not flow._wants_maintenance(compressor, out.messages):
        return
    contract = isinstance(compressor, ContextEngine)
    _turn_context_logger.info(
        "Engine-driven preflight maintenance: %s requested compress() at ~%s tokens (below %s threshold)",
        compressor.name if contract else type(compressor).__name__, f"{tokens:,}",
        f"{compressor.threshold_tokens if contract else 0:,}",
    )
    if save_input_before_compaction(agent, out.messages, out.conversation_history) and _compress(
        agent, out, system_message, effective_task_id, tokens, "engine_preflight",
    ):
        out.compressed = True
        out.conversation_history = conversation_history_after_compression(agent, out.messages)
        flow._reset_retry_state_after_compaction(agent)


def _raw_text_exceeds(messages: list[Any], limit: int) -> bool:
    """Whether the rows' raw text alone is longer than *limit* characters. Multimodal content defeats a char
    count, so any counts as exceeding it."""
    chars = 0
    for content in (m.get("content") for m in messages if isinstance(m, dict)):
        if content and not isinstance(content, str):
            return True
        chars += len(content or "")
    return chars > limit


def _rearm_uncompressed_overflow_warn(agent: Any, messages: list[Any], active_system_prompt: str | None) -> None:
    """Uncompressed session guard: the warning fires from the loop's pre-API site;
    here we only RE-ARM the dedup once back under the window."""
    from agent import turn_context as _tc

    window = flow._known_window(agent.context_compressor)
    if not window:
        return
    # Cheap gate: raw text under ~1/4 of the window (4 chars/token) cannot be over it. Past it, measure the same
    # route-aware (checkpoint-pruned wire) figure the warn site does, else a compacted session never clears the
    # dedup and genuine overflow warnings stay suppressed.
    if not _raw_text_exceeds(messages, window) or (
        _tc._preflight_request_tokens(agent, messages, active_system_prompt or "") <= window
    ):
        flow._clear_overflow_warn(agent)
