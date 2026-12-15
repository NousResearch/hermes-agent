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
    real split is on the session's compression chain. A row the store holds that is not on the
    chain is another conversation. Anything unverifiable (no store for the key, no row yet, a read
    error) keeps the previous behaviour and allows the move."""
    try:
        persistence = store._persistence_for_key(session_key)
        if persistence is None or persistence.sessions.get(SessionId(new_session_id)) is None:
            return True
        return SessionId(new_session_id) in persistence.lineage.chain(SessionId(session_id))
    except Exception:
        logger.warning("Could not verify session split %s → %s; allowing it as before",
                       session_id, new_session_id, exc_info=True)
        return True
