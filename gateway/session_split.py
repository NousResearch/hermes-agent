"""The check shared by the two places a turn moves its route onto a new session (a compression split).

``_sync_session_after_run`` (right after ``run_conversation``) and the agent-result sync in
``_hmwa_shape_agent_response`` both move ``SessionEntry.session_id`` when the agent comes back on
another id. Only a compression continuation of the turn's session may move the route: another
session (an async subagent's, #154994) is outside the conversation's lineage, and a route saved
onto it is refused ``admission_conflict`` on every later lookup, resume and delivery.

A publication that fails after the route moved is undone with ``adopt_compression_child`` run
backwards (published id → the turn's id): the same lock-held compare-and-swap, so a concurrent
``/new`` or ``/resume`` that took the key in between wins.
"""
from __future__ import annotations

import logging

from persistence.core.identity import SessionId

logger = logging.getLogger("gateway.run")


def is_compression_continuation(store, session_key, session_id, new_session_id) -> bool:
    """Whether *new_session_id* continues *session_id* by compression in *session_key*'s store.

    Both compression rotations publish the parent→child chain before the agent's id moves, so a
    real split is on the session's compression chain, or, for a ``tool``-sourced run (whose
    continuations the chain step skips), in the same tool rotation. A row the store holds that is
    neither is another conversation. Anything unverifiable (no store for the key, no row yet, a
    read error) keeps the previous behaviour and allows the move."""
    try:
        persistence = store._persistence_for_key(session_key)
        new_id = SessionId(new_session_id)
        if persistence is None or persistence.sessions.get(new_id) is None:
            return True
        lineage = persistence.lineage
        if new_id in lineage.chain(SessionId(session_id)):
            return True
        return _continues_tool_rotation(persistence, SessionId(session_id), new_id)
    except Exception:
        logger.warning("Could not verify session split %s → %s; allowing it as before",
                       session_id, new_session_id, exc_info=True)
        return True


def _continues_tool_rotation(persistence, session_id: SessionId, new_id: SessionId) -> bool:
    """Whether *new_id* descends from *session_id* within one ``tool`` rotation: every hop from it up to
    the rotation root is a compression continuation, so *session_id* must be one of its ancestors there."""
    root = persistence.lineage.tool_rotation_root(new_id)
    current = new_id
    while current != root:
        current = SessionId(persistence.sessions.get(current).parent_session_id)
        if current == session_id:
            return True
    return False
