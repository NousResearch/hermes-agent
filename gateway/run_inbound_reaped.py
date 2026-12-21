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
            if _live_agent_continues_route(runner, store, session_key, sid):
                return None
            return sid
    except Exception:
        logger.debug("reaped-session staleness check failed", exc_info=True)
    return None


def _live_agent_continues_route(runner: Any, store: Any, session_key: str, routed_sid: str) -> bool:
    """True when the running agent already rotated onto an unended compression descendant of the
    routed (compression-ended) session: the route adopts it after the turn, so the ended parent is
    not a reaped session (#172021)."""
    check = getattr(store, "_is_live_compression_descendant", None)
    if not callable(check):
        return False
    state = runner._peek_session_state(session_key)
    agent = getattr(getattr(state, "turn", None), "agent", None)
    live_sid = getattr(agent, "session_id", None)
    if isinstance(live_sid, str) and check(routed_sid, live_sid, session_key) is True:
        return True
    # If the compression thread swapped ``agent.session_id`` and released the parent lease after
    # ``live_sid`` was read above, re-check the updated ``session_id`` before calling it reaped.
    fresh_sid = getattr(agent, "session_id", None)
    return (isinstance(fresh_sid, str) and fresh_sid != live_sid
            and check(routed_sid, fresh_sid, session_key) is True)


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
    reaped: Optional[str] = None
    for _ in range(3):
        observed_sid = getattr(agent, "session_id", None)
        reaped = await asyncio.to_thread(reaped_session_id, runner, session_key)
        if not reaped or getattr(agent, "session_id", None) == observed_sid:
            break
    if (reaped and runner._peek_session_state(session_key) is state and state.turn.agent is agent
            and runner._is_session_run_current(session_key, generation)):
        evict_if_reaped(runner, session_key, reaped)
