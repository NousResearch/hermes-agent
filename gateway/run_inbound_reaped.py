"""Reaped-session eviction: drop the in-memory turn slot of a route whose durable row was ended
while the gateway lived (#99106, the live-gateway variant of #54878)."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

logger = logging.getLogger("gateway.run")


def reaped_session_id(runner: Any, session_key: str) -> Optional[str]:
    """The routed session id when state.db says it is ended, else None. Waits on
    ``SessionStore._lock`` and reads state.db, so the event loop calls it in a worker thread.
    Stubbed stores in bare test runners answer non-str / non-True, so the isinstance() /
    ``is True`` gates keep this inert unless a real SessionStore answers."""
    try:
        store = getattr(runner, "session_store", None)
        peek = getattr(store, "peek_session_id", None)
        is_ended = getattr(store, "_is_session_ended_in_db", None)
        sid = peek(session_key) if callable(peek) else None
        if isinstance(sid, str) and sid and callable(is_ended) and is_ended(sid) is True:
            return sid
    except Exception:
        logger.debug("reaped-session staleness check failed", exc_info=True)
    return None


def evict_if_reaped(runner: Any, session_key: str, reaped_sid: Optional[str]) -> None:
    if not reaped_sid:
        return
    try:
        logger.warning(
            "Evicting stale _running_agents entry for %s — durable session %s is ended (reaped) "
            "in state.db; healing routing on next message (#99106)", session_key, reaped_sid)
        runner._hm_evict_running_agent(session_key, "reaped_session_eviction")
    except Exception:
        logger.debug("reaped-session eviction failed", exc_info=True)


async def evict_reaped_agent_off_loop(runner: Any, session_key: str) -> None:
    """``_hm_evict_reaped_agent`` for a coroutine on the event loop. The check ran inline there, so
    a structural session save holding ``SessionStore._lock`` stalled the loop past the liveness
    watchdog (#153063). A slot that changed hands during the await (released, or claimed by a new
    turn) is left alone: the verdict was about the turn that held it before. Pending turns share one
    sentinel, so the slot must also keep its run generation (bumped by claims and invalidations)."""
    state = runner._peek_session_state(session_key)
    if state is None or state.turn.agent is None:
        return
    agent, generation = state.turn.agent, runner._current_session_run_generation(session_key)
    reaped = await asyncio.to_thread(reaped_session_id, runner, session_key)
    if (reaped and runner._peek_session_state(session_key) is state and state.turn.agent is agent
            and runner._is_session_run_current(session_key, generation)):
        evict_if_reaped(runner, session_key, reaped)
