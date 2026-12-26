"""The proactive tool-result prune's two call sites: after a tool round (every iteration where full
compression stands down) and at turn start (cold provider cache only, where most expiries happen:
a person comes back after a pause). Both share the safety gates and the commit contract.
Nothing here imports ``agent.conversation_loop`` at module level (cycle)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from agent.context_compressor import _DB_PERSISTED_MARKER
from agent.prompt_cache_clock import cache_window, prompt_cache_is_cold

logger = logging.getLogger("agent.conversation_loop")


def run_proactive_prune(
    agent: Any, messages: list[dict[str, Any]], current_tokens: int, effective_task_id: Any,
) -> list[dict[str, Any]]:
    """Run the post-tool prune helper once (same gates, suppression accounting and commit contract);
    the read dedup resets on a commit. Returns the list the loop continues with."""
    from agent.compaction.turn_preflight import _proactive_tool_result_prune

    return _proactive_tool_result_prune(agent, agent.context_compressor, messages, current_tokens,
                                        effective_task_id=effective_task_id)


def prune_for_overflow(agent: Any, messages: list, request_tokens: int, effective_task_id: Any) -> list:
    """Retry with the same rows when archived tool results bring the request below preflight."""
    from agent.context_compressor import ContextCompressor, _estimate_msg_budget_tokens
    from agent.model_metadata import estimate_messages_tokens_rough
    from agent.turn_interrupt_exit import is_interrupt_requested
    from agent.compaction.turn_preflight import _publish_tool_result_prune

    engine = agent.context_compressor
    if (type(engine) is not ContextCompressor or getattr(agent, "compression_checkpoint_required", False)
            or "read_file" not in (getattr(agent, "valid_tool_names", None) or ())
            or not engine._session_id or engine._session_id != agent.session_id
            or engine._session_db is None or is_interrupt_requested(agent)):
        return messages
    # Carry over system, tool schemas and request-only injections. The outer preflight checks
    # the rebuilt request again, including any changes since the provider rejected it.
    original = estimate_messages_tokens_rough(messages)
    overhead = max(0, request_tokens - original)
    # The threshold already reserves output. Honor a tighter per-request cap separately.
    input_limit = engine.context_length - max(0, int(getattr(agent, "max_tokens", 0) or 0))
    budget = min(min(engine.threshold_tokens, input_limit) - overhead - 1, int(original * 0.95))
    if budget <= 0:
        return messages
    try:
        plan, count = engine._prune_old_tool_results(
            messages, protect_tail_count=engine.protect_last_n, protect_tail_tokens=engine.tail_token_budget,
        )
        if not count or estimate_messages_tokens_rough(plan) > budget:
            return messages
        pruned, count = engine._archive_and_commit_prune(
            messages, plan, count, request_tokens, sum(map(_estimate_msg_budget_tokens, messages)), 1,
            accept=lambda rows: estimate_messages_tokens_rough(rows) <= budget,
        )
    except Exception:  # health: allow BLE001 -- optional recovery, fall back to the regular fenced compaction
        logger.debug("Overflow archive unavailable, falling back to compaction", exc_info=True)
        return messages
    if not count:
        return messages
    return _publish_tool_result_prune(agent, messages, pruned, count, effective_task_id, overflow_reason="context_overflow")


def turn_start_cold_prune(agent: Any, out: Any, effective_task_id: Any) -> None:
    """Turn-start prune, only on an already-expired provider cache (the rewrite then costs no cache break).

    Runs on the history BEFORE this turn's user row and only while that row (and everything after it) is
    still unwritten: the commit then cannot touch it, so the turn-start persist and ``api_content`` stamp
    handle it exactly as on an unpruned turn. A row the TUI/Desktop already wrote at submit is skipped: the
    commit would clone it under a new id while the live dict keeps the old ``_row_id``. The prune replaces
    bodies in place and never drops rows, so ``current_turn_user_idx`` stays valid.
    """
    idx = out.current_turn_user_idx
    if (out.compressed or out.blocked or not agent.compression_enabled
            or not isinstance(idx, int) or not 0 < idx < len(out.messages)
            or any(isinstance(m, dict) and (m.get("_row_id") or m.get(_DB_PERSISTED_MARKER))
                   for m in out.messages[idx:])
            or not prompt_cache_is_cold(agent)):
        return
    from agent import turn_context as _tc

    prefix = out.messages[:idx]
    tokens = _tc._preflight_request_tokens(agent, out.messages, out.active_system_prompt or "")
    pruned = run_proactive_prune(agent, prefix, tokens, effective_task_id)
    if pruned is not prefix and len(pruned) == len(prefix):
        out.messages = pruned + out.messages[idx:]


@dataclass
class RouteOffloadVerdict:
    action: str
    messages: Any


def route_change_offload(
    agent: Any, *, messages: Any, current_turn_user_idx: Any, active_system_prompt: Any, effective_task_id: Any,
) -> RouteOffloadVerdict:
    """Before every request: the cold offload on a route that has not answered this prefix yet.

    A fallback switches provider/model inside the turn and its restart never reaches the turn-start prune,
    so without this the new route's first request writes all the old tool output and marks it warm. Only
    ``route_changed`` counts here (an expiry is the turn-start job). The running turn is never shortened
    (``turn_start``), so this is safe on any iteration. Each clock event is checked once per route: a retry
    on the same route before a response does not redo the estimate, and a commit makes the window
    ``compacted`` so the next iteration stands down."""
    from agent.prompt_cache_clock import _display_route

    window = cache_window(agent)
    if window is None or window.reason != "route_changed" or not agent.compression_enabled:
        return RouteOffloadVerdict("fallthrough", messages)
    seen = (getattr(agent, "_prompt_cache_clock", None), _display_route(agent))
    previous = getattr(agent, "_route_offload_checked", None)
    if previous is not None and previous[0] is seen[0] and previous[1] == seen[1]:
        return RouteOffloadVerdict("fallthrough", messages)
    agent._route_offload_checked = seen
    from agent import turn_context as _tc
    from agent.compaction.turn_preflight import _proactive_tool_result_prune

    tokens = _tc._preflight_request_tokens(agent, messages, active_system_prompt or "")
    pruned = _proactive_tool_result_prune(agent, agent.context_compressor, messages, tokens,
                                          turn_start=current_turn_user_idx, effective_task_id=effective_task_id)
    return RouteOffloadVerdict("fallthrough", pruned)


def offload_cold_history(agent: Any, messages: list[dict[str, Any]], task_id: Any = None) -> list[dict[str, Any]]:
    """Step 3's offload on an idle chat whose cache is over (``PromptCacheWarmer.claim_edge`` answered
    ``"offload"``):
    the same cold prune a return after expiry runs (byte-exact archive + pointer, protected tail, the
    16k reclaim gate), run by the surface that owns the chat so it is already small when the person comes
    back. Returns the history to keep (the input object when nothing committed)."""
    if not messages or not agent.compression_enabled or not prompt_cache_is_cold(agent):
        return messages
    from agent.compaction.conversation_compression_manual import estimate_request_tokens

    pruned = run_proactive_prune(agent, messages, estimate_request_tokens(agent, messages),
                                 task_id or getattr(agent, "session_id", None) or "default")
    return pruned if pruned is not messages and len(pruned) == len(messages) else messages
