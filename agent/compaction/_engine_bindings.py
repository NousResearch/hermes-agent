"""Context-engine bindings for ``agent.compaction.conversation_compression``.

The ``session_db`` / ``persistence`` a context engine hook binds, and the compaction-boundary notification
(immediate, or deferred for an outer host transaction). Split from the facade (FILE_LINES cap), which
re-exports every name, including the pinned ``finalize_context_engine_compression_notification``. Names tests
patch on ``agent.compaction.conversation_compression`` are read through :func:`_facade` at call time.

Kept in its own module, re-exported by ``agent.compaction.session``: a process updated in place may
already hold its pre-update ``session`` in ``sys.modules``, without these names, so every caller imports
them from here, a module no older release had, which such a process loads fresh from disk.
The summary and context-engine host modules are imported at call time,
so that re-export keeps ``session`` (which the turn loop imports) light.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("agent.compaction.conversation_compression")


def _facade():
    """The facade module, imported lazily: it imports this module at load time."""
    import agent.compaction.conversation_compression as facade
    return facade


def context_engine_persistence(hook, persistence):
    """``{"persistence": persistence}`` for a context engine hook that accepts that keyword, else ``{}``."""
    from agent.compaction.summary import accepts_keyword_argument

    return {"persistence": persistence} if accepts_keyword_argument(hook, "persistence") else {}


def context_engine_session_db(agent, session_db):
    """The ``session_db`` the agent's context engine binds. The built-in compressor takes the agent's store; a plugin
    engine is outside code written against ``SessionDB``, so over a storage interface handle it takes the deprecated
    ``hermes_state.SessionDB`` on the same profile's store, one per agent (``close_context_engine_session_db``)."""
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.host_defaults import engine_session_db
    from persistence_assembly import Persistence

    if type(agent.context_compressor) is ContextCompressor or not isinstance(session_db, Persistence):
        return session_db
    plugin_db = engine_session_db(agent)
    if plugin_db is None:
        import hermes_state

        plugin_db = agent._context_engine_session_db = hermes_state._engine_session_db(
            agent.context_compressor, session_db.scope.profile_dir / "state.db", read_only=session_db.read_only)
    return plugin_db


def close_context_engine_session_db(agent):
    """Close the plugin context engine's ``SessionDB`` this agent opened, if any."""
    from agent.compaction.host_defaults import engine_session_db

    plugin_db = engine_session_db(agent)
    if plugin_db is not None:
        agent._context_engine_session_db = None
        plugin_db.close()


def _notify_context_engine_compression_complete(agent: Any, *, new_session_id: str, old_session_id: str) -> bool:
    """Notify observers after durable compression; relay failure must not undo the commit."""
    with _facade()._swallow('relay segment rotation notification failed', exc_info=True):
        from agent import relay_runtime
        relay_runtime.SESSION_COORDINATOR.notify_session_compacted(
            profile_key=relay_runtime.current_profile_key(), session_id=new_session_id, old_session_id=old_session_id
        )
    from agent.context_engine import ContextEngine

    engine = agent.context_compressor
    # An engine may opt out of the session hook by setting it to None.
    callback = engine.on_session_start if isinstance(engine, ContextEngine) else None
    if not callable(callback):
        return False
    try:
        callback(
            new_session_id, boundary_reason="compression", old_session_id=old_session_id,
            platform=agent.platform or "cli", conversation_id=agent._gateway_session_key,
        )
        return True
    except Exception:
        # Context-engine hooks are observers. A callback failure must not undo
        # history that the core or an outer host transaction already committed.
        logger.debug("context engine on_session_start (compression) failed", exc_info=True)
        return False


def arm_plugin_verdict(compressor: Any, before: list, after: list) -> None:
    """Let the next real prompt count give the attempt budget back after a plugin engine shrank the chat. A plugin
    reports no progress of its own, so the sizes decide; the built-in compressor arms its own verdict."""
    from agent.compaction.context_compressor import ContextCompressor
    from agent.model_metadata import estimate_messages_tokens_rough

    if not isinstance(compressor, ContextCompressor):
        compressor._verify_compaction_cleared_threshold = (
            estimate_messages_tokens_rough(after) < estimate_messages_tokens_rough(before))


def _queue_context_engine_compression_notification(agent: Any, *, new_session_id: str, old_session_id: str) -> None:
    """Stage exactly one existing hook call for an outer host transaction."""
    from agent.compaction.host_defaults import pending_engine_notice
    from agent.context_engine.host import DeferredEngineNotice

    # The slot ``agent.context_engine.host.PENDING_CONTEXT_ENGINE_NOTIFICATION`` names (declared on
    # ``CompactionHostDefaults``).
    if isinstance(pending_engine_notice(agent), DeferredEngineNotice):
        raise RuntimeError("a compression notification is already pending")
    agent._pending_context_engine_compression_notification = DeferredEngineNotice(
        agent, lambda: _facade()._notify_context_engine_compression_complete(
            agent, new_session_id=new_session_id, old_session_id=old_session_id))


def finalize_context_engine_compression_notification(agent: Any, *, committed: bool) -> bool:
    """Emit or discard a deferred notification; repeated calls are no-ops."""
    from agent.compaction.host_defaults import pending_engine_notice
    from agent.context_engine.host import DeferredEngineNotice

    pending = pending_engine_notice(agent)
    if pending is not None:
        agent._pending_context_engine_compression_notification = None
    return pending.settle(committed) if isinstance(pending, DeferredEngineNotice) else False
