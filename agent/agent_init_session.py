"""Session plumbing an agent sets up at construction: publishing its session id, and naming the storage
interface handle it writes its own store through."""

import logging
import os
import sys

logger = logging.getLogger(__name__)


def _publish_session_id(session_id: str) -> None:
    """Expose the session ID to tools via ContextVar (+ legacy os.environ fallback).

    If the ContextVar bridge fails to import, keep the root-agent env fallback but never let
    delegated construction publish a child ID process-wide.
    """
    try:
        from gateway.session_context import set_current_session_id
        set_current_session_id(session_id)
    except Exception:
        try:
            from agent.delegation_context import is_delegated_child_context
            delegated_child = is_delegated_child_context()
        except Exception:
            delegated_child = False
        if not delegated_child:
            os.environ["HERMES_SESSION_ID"] = session_id


def writer_interface(persistence, store):
    """``persistence`` when it is a writer's handle beside ``store``, else None: no store, no handle, or a reader
    beside a store that is a client of the file's owner (a managed worker's, the classic CLI's), whose calls stay
    on that store."""
    return persistence if store is not None and persistence is not None and not persistence.read_only else None


def stand_in_interface(session_db):
    """The storage interface handle a writable ``hermes_state.SessionDB`` forwards to, when ``session_db`` is one, else
    None. The stand-in carries only the plugin guide's methods, so an agent given it alone writes through the handle;
    no stand-in exists before ``hermes_state`` is imported. The agent borrows the handle the SessionDB holds when the
    agent is built, so the caller keeps that SessionDB open for the agent's life: its close() releases the handle, and
    its reopen after close() gives the agent no new one."""
    stand_in = sys.modules.get("hermes_state")
    if stand_in is None or not isinstance(session_db, stand_in._SessionDB) or session_db.read_only:
        return None
    return session_db._store


def release_closed_store(agent) -> None:
    """Release the store a closed agent owns, once: from ``close()``, or from the end of the turn that was still
    running then (``DurableTurnLease.release``). The pop lets exactly one of the two do it."""
    if not vars(agent).pop("_store_close_pending", False):
        return
    agent._owns_session_db = False
    # A registry-lent store's close() releases one reference, so the registry closes on the last caller.
    # See #90837.
    session_db = agent._session_db
    persistence, agent.persistence = getattr(agent, "persistence", None), None
    try:
        if session_db is not persistence:
            session_db.close()
    finally:
        if persistence is not None:
            try:
                persistence.close()
            except Exception:
                logger.debug("closing the agent's storage handle failed", exc_info=True)


def agent_interface(agent):
    """The agent's storage interface handle for its own store (:func:`writer_interface`), or None."""
    return writer_interface(getattr(agent, "persistence", None), getattr(agent, "_session_db", None))
