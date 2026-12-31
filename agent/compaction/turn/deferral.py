"""A turn that had to stop for another path's running compaction waits for it and then goes on.

A request over the model window cannot be sent while something else is summarising the same chat: session hygiene the
turn was released from, a prepare-ahead pass of this very turn, or another process. Ending the turn there asks the user
to send the message again, and loses the run of a turn nobody follows up (cron, #178242). The holder is bounded by its
own time limit, so the turn waits it out. The next request's own compaction pass then adopts what the holder saved
(``release_to_committed_history``), splices the finished summary, or, when the holder saved nothing, summarises itself.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

_POLL_SECONDS = 0.25
# A turn overtaken by this many holders in a row ends deferred after all.
_MAX_WAITS = 3


def _other_compaction_runs(agent: Any, store: Any) -> bool:
    from agent.compaction.modes.prepared import is_deferred_prepared_active
    from agent.compaction.persistence.locks import deferred_session

    marker = deferred_session.get()
    if marker is not None and marker.session_id == agent.session_id and marker.active():
        return True
    if is_deferred_prepared_active(agent):
        return True
    return store is not None and store.coordination.get_compression_lock_holder(session_id=agent.session_id) is not None


def _take_back_iteration(agent: Any, state: Any) -> None:
    """The next iteration makes the call this one got no answer for: undo what ``begin_iteration`` took, or a wait on
    the last allowed call ends in the iteration-limit wrap-up. A refused unsent request has its charge back already."""
    calls, was_grace = state._iteration_start
    state.api_call_count = agent._api_call_count = calls
    if state._iteration_budget_charged:
        agent.iteration_budget.refund()
        state._iteration_budget_charged = False
    elif was_grace:
        agent._budget_grace_call = True


def resume_after_compaction(agent: Any, state: Any, result: dict[str, Any]) -> bool:
    """True when the turn that ended with *result* should run its next iteration instead: it deferred to another
    path's compaction, and that one has finished (or the user pressed Stop, which the iteration start handles)."""
    guard = state.turn_compaction_guard
    if result.get("compression_deferred_reason") in (None, "transient_block") or guard.waits >= _MAX_WAITS:
        return False
    guard.waits += 1
    from agent.agent_init_session import agent_interface
    from agent.compaction.conversation_compression import (
        COMPACTION_STATUS, _emit_compaction_done, resolve_context_compression_timeouts,
    )
    from agent.compaction.persistence.locks import _CompressionActivityHeartbeat
    from agent.turn_api_call import stop_thinking_spinner
    from agent.turn_interrupt_exit import is_interrupt_requested
    from persistence.core.errors import PersistenceError

    store = agent_interface(agent)
    if store is None and not _other_compaction_runs(agent, None):
        return False  # a lost lock with no store to read it from: nothing shows when its holder ends
    state.thinking_spinner = stop_thinking_spinner(agent, state.thinking_spinner)
    started = time.monotonic()
    deadline = started + resolve_context_compression_timeouts()[1]
    agent._emit_status(COMPACTION_STATUS)
    # The gateway and cron end a turn that shows no activity; a summary can take minutes.
    heartbeat = _CompressionActivityHeartbeat(agent, emit_client_status=True).start()
    try:
        while _other_compaction_runs(agent, store) and not is_interrupt_requested(agent):
            if time.monotonic() >= deadline:
                logger.warning("turn still deferred: another compaction of session %s runs after %.0fs",
                               agent.session_id, time.monotonic() - started)
                return False
            time.sleep(_POLL_SECONDS)
    except PersistenceError as exc:
        logger.warning("compaction lock of session %s could not be read (%s)", agent.session_id, type(exc).__name__)
        return False
    finally:
        heartbeat.stop("finished waiting for the running compaction")
    _emit_compaction_done(agent)
    _take_back_iteration(agent, state)
    logger.info("turn resumed after waiting %.1fs for another compaction (session=%s)",
                time.monotonic() - started, agent.session_id)
    return True


def resume_deferred_preflight(agent: Any, state: Any, verdict: Any) -> Any:
    """The preflight *verdict*, turned into ``continue`` when the turn it ended may go on."""
    if verdict.action == "defer_unsent":
        if resume_after_compaction(agent, state, {"compression_deferred_reason": "lock"}):
            verdict.action = "continue"
            return verdict

        # No retry left. Only now hand back the corrections the model never saw.
        from agent.conversation_loop import _compression_deferred_result
        from agent.interrupt_control import take_back_undispatched_steers
        from agent.turn_finalizer import _settle_leftover_steer

        _take_back_iteration(agent, state)
        take_back_undispatched_steers(agent, state.messages)
        agent._persist_session(state.messages, state.conversation_history)
        verdict.action = "return"
        verdict.result = _compression_deferred_result(agent, state.messages, state.api_call_count)
        _settle_leftover_steer(agent, verdict.result)
    elif verdict.action == "return" and resume_after_compaction(agent, state, verdict.result):
        verdict.action, verdict.result = "continue", None
    return verdict
