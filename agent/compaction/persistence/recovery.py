"""Recovery of a session that compression rotated in another process."""

from __future__ import annotations

import contextlib
import logging
import os
import time
from typing import TYPE_CHECKING, Any, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from agent.compaction.persistence.locks import _CompressionLease
    from agent.compaction.conversation_compression import _Attempt


# --- conversation_compression_recovery ------------------------------------------------------------
# Read-side recovery for sessions an older build already rotated, for ``agent.compaction.conversation_compression``.
#
# Compaction no longer publishes continuation sessions, but a ``state.db`` written by an older release (or a
# mixed-version worker that still sends ``compression.publish``) can hold a parent ended with
# ``end_reason='compression'``. An agent still bound to such a parent must move onto the live continuation before it
# builds context or compacts, or reopen the parent when it is an orphan (no continuation, no live compression lease).
# Nothing here creates a session. Split from the facade (FILE_LINES cap), which re-exports every name; names tests
# patch on ``agent.compaction.conversation_compression`` are read through :func:`_facade` at call time.

logger = logging.getLogger("agent.compaction.conversation_compression")

# Polls of a parent whose lease is still held (an older writer mid-publication) before giving up: ~1s.
_LEASED_PARENT_POLLS = 20
_LEASED_PARENT_POLL_SECONDS = 0.05


@runtime_checkable
class _SessionStateBinder(Protocol):
    """An engine that rebinds to a session without the ``on_session_start`` hook (``bind_session_state``)."""

    def bind_session_state(self, session_db: Any = None, session_id: str = "", *, persistence: Any = None) -> None: ...


def _facade():
    """The facade module, imported lazily: it imports this module at load time."""
    import agent.compaction.conversation_compression as facade
    return facade


def _rebind_session_context(session_id: str) -> None:
    """Point the worker thread's session ContextVar and log context at ``session_id``."""
    try:
        from gateway.session_context import set_current_session_id
        set_current_session_id(session_id)
    except Exception:  # health: allow BLE001 -- best-effort: the env fallback still names the session
        os.environ["HERMES_SESSION_ID"] = session_id
    with contextlib.suppress(Exception):
        from hermes_logging import set_session_context
        set_session_context(session_id)


def _session_was_rotated_by_compression(session_db: Any, session_id: str, store: Any = None) -> bool:
    """Whether ``session_id`` is a parent an older build closed by compression (read through ``store``, the
    writer handle beside ``session_db``, when given). A plain row read: normal turns open no write transaction."""
    if store is not None:
        record = store.sessions.list_row(session_id)  # every turn start: no usage flush, no prompt JOIN
        return bool(record and record.ended_at is not None and record.end_reason == "compression")
    from agent.compaction.protocols import SessionRowReader, class_provides
    if not class_provides(session_db, SessionRowReader):
        return False
    session = type(session_db).get_session(session_db, session_id)
    return bool(session and session.get("ended_at") is not None and session.get("end_reason") == "compression")


def _reopen_orphaned_parent(session_db: Any, session_id: str, store: Any = None) -> None:
    """Reopen a compression-ended parent with no continuation and no live lease (the store refuses otherwise)."""
    from agent.compaction.protocols import OrphanReopener, class_provides
    if store is None and not class_provides(session_db, OrphanReopener):
        return
    try:
        if store is not None:
            reopened = store.lineage.reopen_orphaned_compression(session_id)
        else:
            assert class_provides(session_db, OrphanReopener)
            reopened = type(session_db).reopen_orphaned_compression_session(session_db, session_id)
        if reopened:
            logger.warning("compression recovery: reopened orphaned session=%s with no continuation", session_id)
    except Exception as exc:  # health: allow BLE001 -- recovery is best-effort; a closed parent still fails closed
        logger.warning("orphaned compression session reopen failed for %s: %s", session_id, exc, exc_info=True)


def _hand_off_session_segment(old_session_id: str, new_session_id: str) -> None:
    """Transfer outstanding write restrictions and metrics to the adopted continuation."""
    from agent.subagents.effect_fence import carry_fence
    carry_fence(old_session_id, new_session_id)
    with _facade()._swallow('shared-metrics segment hand-off failed', exc_info=True):
        from hermes_cli.observability.relay_shared_metrics import rotate_segment
        rotate_segment(old_session_id, new_session_id)


def _adopt_live_compression_child(
    agent: Any, session_db: Any, parent_session_id: str, store: Any = None
) -> Optional[list[dict[str, Any]]]:
    """Move an agent bound to a compression-closed parent onto its live continuation tip; returns the tip's
    transcript, or None (nothing changed) when there is no unique live tip.

    Resolve and load first, then mutate the agent, so ambiguous lineage or an unreadable handoff fails closed.
    The transitive tip walk recovers lineages with several hops (root -> mid -> tip, #82001), and a tip is adopted
    only while its row is still live and the walk still names it after the load."""
    from agent.compaction._engine_bindings import (
        context_engine_persistence,
        context_engine_session_db,
    )
    from agent.compaction.persistence.store import _read_conversation
    if store is not None:
        def resolver(_db: Any, sid: str) -> str:
            return store.lineage.tip(sid)

        def row_getter(_db: Any, sid: str) -> Optional[dict[str, Any]]:
            record = store.sessions.get(sid)
            return None if record is None else {"ended_at": record.ended_at, "system_prompt": record.system_prompt}

        def loader(_db: Any, sid: str) -> list[dict[str, Any]]:
            return _read_conversation(store, sid)
    else:
        from agent.compaction.protocols import (
            CompressionTipReader,
            ConversationLoader,
            SessionRowReader,
            class_provides,
        )
        # All three or none: each check narrows ``session_db`` to its own capability.
        if not class_provides(session_db, CompressionTipReader):
            return None
        resolver = type(session_db).get_compression_tip
        if not class_provides(session_db, SessionRowReader):
            return None
        row_getter = type(session_db).get_session
        if not class_provides(session_db, ConversationLoader):
            return None
        loader = type(session_db).get_messages_as_conversation
    tip = resolver(session_db, parent_session_id)
    if not tip or str(tip) == str(parent_session_id):
        return None
    child_session_id = str(tip)
    child = row_getter(session_db, child_session_id)
    if not isinstance(child, dict) or child.get("ended_at") is not None:
        return None
    recovered = loader(session_db, child_session_id)
    if not (isinstance(recovered, list) and recovered):
        return None
    confirmed = resolver(session_db, parent_session_id)  # the tip may have moved between the two reads
    if not confirmed or str(confirmed) != child_session_id:
        return None
    agent.session_id = child_session_id
    _rebind_session_context(child_session_id)
    _hand_off_session_segment(parent_session_id, child_session_id)
    agent._session_db_created = True
    # The turn skips restore/rebuild while this slot is set, so it holds only the child's own prompt, and only
    # when that prompt matches the current runtime (otherwise None -> rebuild).
    from agent.conversation_loop import _stored_prompt_matches_runtime
    child_prompt = child.get("system_prompt")
    agent._cached_system_prompt = (
        child_prompt if child_prompt and _stored_prompt_matches_runtime(agent, child_prompt) else None
    )
    agent._last_flushed_db_idx = len(recovered)
    agent._flushed_db_message_session_id = child_session_id
    agent._flushed_db_message_ids = {id(message) for message in recovered if isinstance(message, dict)}
    from agent.compaction.context_compressor import ContextCompressor
    from agent.context_engine import ContextEngine
    engine = agent.context_compressor
    # The live tip already has its own breaker state. Rebind the built-in compressor directly.
    # Plugin engines still receive the compression boundary unless they opt out of the hook.
    on_session_start = (
        engine.on_session_start if isinstance(engine, ContextEngine) and type(engine) is not ContextCompressor else None
    )
    if callable(on_session_start):
        with _facade()._swallow('context engine compression-child adoption failed: %s'):
            on_session_start(
                child_session_id, boundary_reason="compression", old_session_id=parent_session_id,
                session_db=context_engine_session_db(agent, session_db),
                platform=agent.platform or "cli", conversation_id=agent._gateway_session_key,
                **context_engine_persistence(on_session_start, store),
            )
    elif isinstance(engine, _SessionStateBinder):
        with _facade()._swallow('context engine compression-child bind failed: %s'):
            engine.bind_session_state(session_db=context_engine_session_db(agent, session_db),
                                      session_id=child_session_id,
                                      **context_engine_persistence(engine.bind_session_state, store))
    with _facade()._swallow('memory manager compression-child adoption failed: %s'):
        if agent._memory_manager:
            agent._memory_manager.on_session_switch(
                child_session_id, parent_session_id=parent_session_id, reset=False, reason="compression"
            )
    return recovered


def recover_rotated_compression_session(agent: Any) -> Optional[list[dict[str, Any]]]:
    """At turn start, before any context is built: move off a compression-closed parent.

    Adopts the live continuation (returning its transcript for the turn to use), or reopens the parent when it is an
    orphan with no continuation and no live compression lease. A parent whose lease is still held (an older writer
    mid-publication) is polled briefly instead of being observed in its parent-ended/child-empty middle state."""
    from storage_user_copy import error_type_name
    from agent.compaction.protocols import LockHolderReader, SessionBound
    if not isinstance(agent, SessionBound):
        return None
    session_db, session_id = agent._session_db, agent.session_id
    if session_db is None or not session_id:
        return None
    from agent.agent_init_session import agent_interface
    store = agent_interface(agent)
    try:
        if not _facade()._session_was_rotated_by_compression(session_db, session_id, store):
            return None
        for attempt in range(_LEASED_PARENT_POLLS + 1):
            recovered = _facade()._adopt_live_compression_child(agent, session_db, session_id, store)
            if recovered is not None:
                return recovered
            if store is not None:
                holder = store.coordination.get_compression_lock_holder(session_id=session_id)
            else:
                holder = (session_db.get_compression_lock_holder(session_id)
                          if isinstance(session_db, LockHolderReader) else None)
            if not holder:
                _reopen_orphaned_parent(session_db, session_id, store)
                return None
            if attempt < _LEASED_PARENT_POLLS:
                time.sleep(_LEASED_PARENT_POLL_SECONDS)
        return None
    except Exception as exc:  # health: allow BLE001 -- a failed recovery leaves the turn on the parent, which fails closed
        logger.warning(
            "compression session recovery failed for session=%s (%s: %s)", session_id, error_type_name(exc), exc,
            exc_info=True,
        )
        return None


def _adopt_if_parent_rotated(
    agent: Any, lease: _CompressionLease, messages: list, system_message: str, *, attempt: _Attempt,
    approx_tokens: Optional[int],
) -> Optional[tuple[list, str]]:
    """Under the lease, before summarizing: never compact a parent an older worker already closed by compression.

    Adopts its live continuation (no summary call) or sits out. Returns the ``compress_context`` result to hand back,
    or None to proceed; each returning exit releases the lease and logs its own attempt record."""
    from agent.compaction.ui.telemetry import (
        _emit_bypassed_attempt_telemetry,
    )
    from storage_user_copy import error_type_name
    if lease.db is None or not lease.sid:
        return None
    try:
        already_rotated = _facade()._session_was_rotated_by_compression(lease.db, lease.sid, lease.store)
    except Exception as exc:  # health: allow BLE001 -- an unreadable owner check skips this cycle (fail closed)
        logger.warning(
            "compression session ownership lookup failed for session=%s (%s: %s) - skipping compression this cycle",
            lease.sid, error_type_name(exc), exc, exc_info=True,
        )
        lease.release()
        _emit_bypassed_attempt_telemetry(
            agent, attempt.started_at, commit_status="aborted", failure_class="session_ownership_unreadable",
            approx_tokens=approx_tokens, attempt_seed=attempt.seed,
        )
        return messages, _facade()._existing_system_prompt(agent, system_message)
    if not already_rotated:
        return None
    recovered = _facade()._adopt_live_compression_child(agent, lease.db, lease.sid, lease.store)
    lease.release()
    _emit_bypassed_attempt_telemetry(
        agent, attempt.started_at, commit_status="skipped", failure_class="session_ownership_lost",
        approx_tokens=approx_tokens, attempt_seed=attempt.seed,
    )
    existing_prompt = _facade()._existing_system_prompt(agent, system_message)
    if recovered is not None:
        logger.warning("compression recovery: closed session=%s adopted live child=%s", lease.sid, agent.session_id)
        return recovered, existing_prompt
    logger.warning(
        "compression skipped: session=%s is closed by compression and no unique live continuation could be adopted",
        lease.sid,
    )
    return messages, existing_prompt
