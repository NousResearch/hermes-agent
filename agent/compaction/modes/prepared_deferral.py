"""Whether a request may go out now and wait for the prepared pass already running, instead of compacting first.

Loaded at call time: a process updated in place may hold an older copy of every module that existed before this one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from agent.compaction.modes.prepared import PreparedCompaction, _PendingPass


def next_request_fits(agent: Any, messages: list[dict[str, Any]], request_tokens: Any, active_system_prompt: Optional[str]) -> bool:
    """The rebuilt request fits the model window with the output cap it will carry (False when either is unknown)."""
    from agent.compaction.modes.prepared import _next_output_reserve
    from agent.turn_api_request import projected_request_fits

    if isinstance(request_tokens, bool) or not isinstance(request_tokens, int) or request_tokens < 0:
        return False
    reserve = _next_output_reserve(agent)
    return reserve is not None and projected_request_fits(
        agent, messages, active_system_prompt, request_tokens, reserve)


def grants_wait(compressor: Any, request_tokens: int) -> bool:
    """The shared verdict owner's answer (``evaluate_compaction_decision``) on waiting (``prepare_bg``) for the
    pending pass of a request that fits."""
    from agent.compaction.decision import CompactionGuard, CompactionSnapshot, evaluate_compaction_decision
    from agent.context_engine import ContextEngine

    sized = isinstance(compressor, ContextEngine)
    return evaluate_compaction_decision(
        CompactionSnapshot(
            prompt_tokens=request_tokens, threshold_tokens=int(compressor.threshold_tokens or 0) if sized else 0,
            context_window=int(compressor.context_length or 0) if sized else 0, strategy="prepared",
            prepared_enabled=True, lock_held=False, turn_fits_window=True, has_pending_prepared=True,
            is_overflow=False, new_messages_since_last_compaction=0,
        ),
        CompactionGuard(),
    ).action == "prepare_bg"


def matching_running_pass(
    compressor: Any, prepared: PreparedCompaction, messages: list[dict[str, Any]], session_id: str, route: Optional[str],
) -> Optional[_PendingPass]:
    """The running pass whose window still splices into *messages*: at the tail cut compress() would take, or,
    with the chat's *route*, a checkpoint pass that fits it."""
    if route is not None:
        return prepared.matching_running_pass(messages, session_id, 0, route)
    # ``prepared`` came off this compressor, so it is a ``PreparedEngine``.
    working, _pruned, start, _end = compressor._plan_compaction_window(messages)
    pending = prepared.matching_running_pass(working, session_id, start)
    if pending is None:
        return None
    end = pending.window.compress_end
    return pending if compressor._user_leading_tail_cut(working, start, end) == end else None
