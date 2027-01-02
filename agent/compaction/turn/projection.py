"""The recoverable tool-result prune: tried alone before an elective summary, and run between compactions.

Old tool results become a byte-exact archive plus a pointer stub. ``_project_instead_of_summary`` commits that only
when the pruned request re-measures under the threshold; ``_proactive_tool_result_prune`` is the prune itself.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from agent.compaction.turn import preflight_flow as flow
from agent.compaction.turn.preflight_flow import logger


def _project_instead_of_summary(
    agent: Any, compressor: Any, messages: list, system_prompt: Any, turn_start: int | None, effective_task_id: Any,
    *, current_pressure_tokens: int = 0, request_context: str = "",
) -> list:
    """Before an elective summary: the recoverable tool-result prune (byte-exact archive + pointer stub,
    running turn kept), committed only when the projected request re-measures under the threshold. Returns
    the projected list, else the same ``messages`` object (summary proceeds on untouched rows, so the
    summarizer still reads the originals). The summary would rewrite the prefix anyway, so the prune enters
    on its cold-cache gate; its runway/credit accounting follows the real cache state.

    Room: while the provider still holds the prefix, the prune makes it read almost the whole prompt again. One that
    lands just under the threshold only adds that cost to the summary due a few calls later, so there it must also
    leave the headroom a compaction needs not to count as marginal (``MARGINAL_HEADROOM_FRACTION``). A request already
    over the model's window is exempt: it cannot be sent as it is, and a summary that times out would end the turn.

    Fit: the projected rows rewrite the anchored prefix, so they are re-measured rough. Everything the caller's
    pressure carried beyond the rough rows (the provider-vs-rough gap of an anchored reading, request-only
    prefill/system/turn context, the assembled extras) is kept as one overhead, or the request-only part
    alone when the caller measured less (``request_context``: the turn's plugin/memory context the next
    request adds). Under a usage anchor that prices the rows, the projected request is read through the anchor
    re-priced for the rewrite (the provider count less the removed rough size: the whole gap kept), which is
    installed on commit, so the next request assembly reads the same anchored figure; it is never floored at
    the pre-projection real reading, which priced the bodies being stubbed. Without such an anchor the next
    assembly floors at the last real reading, so the fit does too; the room is read without that floor, which still
    counts the results being removed. A MoA route is never projected: its advisor
    guidance is request-only, absent from the anchor and unknown post-tool. The rewrite holds the session
    compression lock (skipped while another holder has it) and releases it before any fallback summary.
    Engines without explicit ``accept`` are not projected."""
    if flow._prune_hook(compressor, explicit_accept=True) is None or agent.provider == "moa":
        return messages
    from agent import turn_context as _tc
    from agent.codex_responses_adapter import has_replayable_native_compaction_checkpoint
    from agent.conversation_loop import _pressure_with_real_floor
    from agent.interrupt_control import detach_undispatched_steer_rows, reattach_undispatched_steer_rows
    from agent.prompt_cache_clock import prompt_cache_is_cold
    from agent.compaction.context_accounting import anchored_context_tokens, repriced_usage_anchor
    from agent.compaction.persistence.locks import request_exceeds_model_window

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
    cold = prompt_cache_is_cold(agent)
    ceiling = None if cold or request_exceeds_model_window(agent, pressure) else _warm_prefix_ceiling(agent, compressor)
    with _session_compression_lock(agent) as locked:
        if not locked:
            return messages
        detached = detach_undispatched_steer_rows(agent, messages)
        result, repriced = messages, None
        try:
            def _projected_pressure(projected: list) -> tuple[int, int]:
                """``(request size for the fit, request size for the room it leaves)``."""
                measured = [*projected, *detached] if detached else projected
                rough = _tc._preflight_request_tokens(agent, measured, system_prompt or "", anchored=False)
                anchor_after = repriced_usage_anchor(anchor, messages, projected) if anchored_before is not None else None
                reading = anchored_context_tokens(measured, anchor_after) if anchor_after is not None else None
                if reading is None:
                    return _pressure_with_real_floor(compressor, rough + overhead), rough + overhead
                after = max(reading + carried, rough + request_only)
                return after, after

            def _worth_committing(projected: list) -> bool:
                fit, after = _projected_pressure(projected)
                if flow._request_verdict(agent, compressor, fit)[0].allow:
                    return False
                if ceiling is None or after <= ceiling:
                    return True
                logger.info("Tool-result prune not kept: ~%s tokens would leave too little room before the next summary "
                            "to be worth a new prompt cache (session=%s)", f"{after:,}", agent.session_id or "none")
                return False

            result = flow._proactive_tool_result_prune(
                agent, compressor, messages, 0, turn_start=turn_start, effective_task_id=effective_task_id,
                cold_cache=True, account_as_cold=cold, accept=_worth_committing)
            if result is not messages:
                logger.info("Tool-result prune kept instead of a summary (session=%s, prompt cache %s)",
                            agent.session_id or "none", "expired" if cold else "rewritten")
                # Re-priced on the rows without staged steers, before they are reattached.
                repriced = _repriced_anchors(agent, anchor if anchored_before is not None else None, messages, result)
        finally:
            reattach_undispatched_steer_rows(result, detached)
        if repriced is not None:
            _commit_projected_sizes(agent, compressor, anchor, *repriced)
    return result


def _warm_prefix_ceiling(agent: Any, compressor: Any) -> int | None:
    """The largest request a prune may leave behind while the provider holds this chat's prefix; None when no cached
    prefix is known (no cache reported, or already rewritten since the last reply), so there is nothing to lose."""
    from agent.compaction.attempt import MARGINAL_HEADROOM_FRACTION
    from agent.compaction.route_plan import route_plan_for_agent
    from agent.prompt_cache_clock import UNKNOWN, cache_window

    window = cache_window(agent)
    if window is None or window.confidence == UNKNOWN:
        return None
    return int(route_plan_for_agent(agent, compressor=compressor).threshold_tokens * (1 - MARGINAL_HEADROOM_FRACTION))


def _repriced_anchors(agent: Any, anchor: Any, before: list, after: list) -> tuple[dict | None, Any]:
    """``(usage anchor, turn-base anchor)`` re-priced for a committed projection. The usage anchor is None when
    none priced *before*. The turn base is the same re-priced object when it was the same anchor (identity is
    what ``release_discarded_reply`` compares), else re-priced on its own, else left as it was."""
    from agent.compaction.context_accounting import repriced_usage_anchor

    usage = repriced_usage_anchor(anchor, before, after) if anchor is not None else None
    turn_base = agent._turn_base_usage_anchor
    if turn_base is anchor and usage is not None:
        return usage, usage
    if isinstance(turn_base, dict) and turn_base is not anchor:
        return usage, repriced_usage_anchor(turn_base, before, after) or turn_base
    return usage, turn_base


def _commit_projected_sizes(agent: Any, compressor: Any, anchor: Any, usage: dict | None, turn_base: Any) -> None:
    """After a committed projection no recorded context size may still describe the pre-projection rows:
    install the re-priced anchors, let the engine roll back a speculative seed and credit its real readings by
    the provider count the anchor lost (the gap kept), and move the interrupted-turn display snapshot along so
    a Stop before any response cannot restore a pre-projection count."""
    from agent.compaction.stubs import ProactivePruneMixin
    from agent.compaction.context_accounting import set_usage_anchor

    credit = 0
    if usage is not None:
        credit = int(anchor["prompt_tokens"]) - int(usage["prompt_tokens"])
        set_usage_anchor(agent, usage, turn_base=turn_base is usage, reading=False)
    if turn_base is not usage:
        agent._turn_base_usage_anchor = turn_base
    if not isinstance(compressor, ProactivePruneMixin):
        return
    compressor.note_projection_committed(credit)
    if flow._real_int(agent._turn_preflight_display_snapshot) is not None:
        agent._turn_preflight_display_snapshot = compressor.last_prompt_tokens


def _unstamped_request_context(
    messages: list[dict[str, Any]], current_turn_user_idx: int,
    ext_prefetch_cache: str, plugin_user_context: str, *, agent: Any = None, recall_state: Any = None,
) -> str:
    """Return turn-injected context only when not already stamped onto the measured user row. A stamp that is not the full
    composition (recall the model can already see left out of it) is still what the next request sends: with the turn's
    ``recall_state`` the measured row adds exactly ``request_context_increment`` (the recall a stamped string row still lacks,
    else nothing); when that is undecidable (an unstamped row that composes live) or without the state, the whole composition
    is counted as before."""
    from agent.memory_context import compose_multimodal_context_part, request_context_increment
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
    if agent is not None and recall_state is not None:
        increment = request_context_increment(agent, recall_state, messages, current_turn_user_idx, ext_prefetch_cache,
                                              plugin_user_context)
        if increment is not None:
            return increment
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


@contextmanager
def _session_compression_lock(agent: Any) -> Iterator[bool]:
    """Hold the durable session compression lock for an elective history rewrite. Yields ``False`` (skip)
    while another holder has it or the lock lookup/acquire fails; ``True`` without a lock only where the
    summary path also runs unlocked (no store or session, or a store without the lock API)."""
    from agent.agent_init_session import agent_interface
    from agent.compaction.conversation_compression import _compression_lock_holder, _resolve_lock_api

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


def _prune_arguments(
    agent: Any, prune: Any, *, turn_start: int | None, cold_cache: bool | None, accept: Any, account_as_cold: bool | None,
) -> dict[str, Any]:
    """The options *prune* takes: older plugin engines keep their signature."""
    from agent.compaction.summary import accepts_keyword_argument
    from agent.prompt_cache_clock import prompt_cache_is_cold

    options: dict[str, Any] = {} if accept is None else {"accept": accept}
    if accepts_keyword_argument(prune, "cold_cache"):
        options["cold_cache"] = prompt_cache_is_cold(agent) if cold_cache is None else cold_cache
    if account_as_cold is not None and accepts_keyword_argument(prune, "account_as_cold"):
        options["account_as_cold"] = account_as_cold
    if isinstance(turn_start, int) and accepts_keyword_argument(prune, "turn_start"):
        options["turn_start"] = turn_start  # the running turn is never shortened
    return options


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
    from agent.compaction.turn.admission import compaction_config

    if compaction_config(agent).compression_checkpoint_required:
        from agent.compaction.persistence.store import (
            _prune_would_have_run, _record_checkpoint_gate_suppression,
        )

        if _prune_would_have_run(compressor, current_tokens):
            _record_checkpoint_gate_suppression(agent, "the proactive tool-result prune")
        return messages
    prune = flow._prune_hook(compressor, explicit_accept=accept is not None)
    if prune is None or flow._lacks_session_store(compressor):
        return messages
    options = _prune_arguments(
        agent, prune, turn_start=turn_start, cold_cache=cold_cache, accept=accept, account_as_cold=account_as_cold)
    try:
        pruned_msgs, pruned_n = prune(messages, current_tokens=current_tokens, **options)
    except Exception:  # health: allow BLE001 -- a buggy engine hook only skips the optional prune
        logger.debug("proactive tool-result prune failed; skipping", exc_info=True)
        return messages
    # Standard no-op caller contract: only commit when the engine returned a NEW list object
    # with a non-zero count. Do NOT rebuild conversation_history: rows already carry
    # _DB_PERSISTED_MARKER, and on a stale in-place flag the helper could seed unpersisted rows.
    if not pruned_n or pruned_msgs is messages:
        return messages
    return publish_committed_prune(agent, messages, pruned_msgs, pruned_n, effective_task_id)


def publish_committed_prune(
    agent: Any, messages: list, pruned_msgs: list, pruned_n: int, effective_task_id: Any, *,
    overflow_reason: str | None = None,
) -> list:
    """After a tool-result prune committed (proactive, or provider-overflow recovery with ``overflow_reason``):
    publish it and reset the repeat-read dedup. Returns ``pruned_msgs``."""
    from agent.tool_guardrails import _reset_read_dedup_caches
    from agent.compaction.ui.display import publish_prune

    # The proactive prune keeps the four-argument call: ``ui.display`` loads with the agent, so a process that
    # outlived ``hermes update`` may hold a copy without ``overflow_reason`` while this module loads fresh.
    reason = {} if overflow_reason is None else {"overflow_reason": overflow_reason}
    publish_prune(agent, messages, pruned_msgs, pruned_n, **reason)
    if effective_task_id is not None:
        # A committed prune is a content-loss boundary like compaction: demoted skill_view / read_file
        # bodies survive only as one-line markers, so the repeat-read dedup must stop answering
        # "unchanged" for them or the reload the marker asks for is refused.
        _reset_read_dedup_caches(
            effective_task_id, session_id=agent.session_id or "", agent=agent, messages=pruned_msgs)
    return pruned_msgs
