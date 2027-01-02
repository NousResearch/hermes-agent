"""Read-side recovery of a session an older build rotated, for ``agent.compaction.conversation_compression``.

Compaction no longer publishes continuation sessions, but a ``state.db`` written by an older release (or a
mixed-version worker that still sends ``compression.publish``) can hold a parent ended with
``end_reason='compression'``. An agent still bound to such a parent must move onto the live continuation before it
builds context or compacts, or reopen the parent when it is an orphan (no continuation, no live compression lease).
Nothing here creates a session. The facade re-exports every name; names tests patch there are read through
:func:`_facade` at call time.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from agent.compaction.persistence.locks import _CompressionLease
    from agent.compaction.conversation_compression import _Attempt

logger = logging.getLogger("agent.compaction.conversation_compression")

_Row = dict[str, Any]  # a session row or a message, as the store hands it out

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
    try:
        if store is not None:
            reopened = store.lineage.reopen_orphaned_compression(session_id)
        elif class_provides(session_db, OrphanReopener):
            reopened = type(session_db).reopen_orphaned_compression_session(session_db, session_id)
        else:
            return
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


@dataclass(frozen=True, slots=True)
class _LineageReads:
    """The three reads adoption needs, by session id."""

    tip: Callable[[str], Optional[str]]
    row: Callable[[str], Optional[_Row]]
    history: Callable[[str], list[_Row]]


@dataclass(frozen=True, slots=True)
class _LiveChild:
    """A compression-closed parent's unique live continuation, fully loaded."""

    session_id: str
    system_prompt: Optional[str]
    history: list[_Row]


def _lineage_reads(session_db: Any, store: Any) -> Optional[_LineageReads]:
    """The reads through the writer handle ``store``, else through ``session_db`` when its class has all three."""
    if store is not None:
        from agent.compaction.persistence.store import _read_conversation

        def row(sid: str) -> Optional[_Row]:
            record = store.sessions.get(sid)
            return None if record is None else {"ended_at": record.ended_at, "system_prompt": record.system_prompt}

        return _LineageReads(store.lineage.tip, row, partial(_read_conversation, store))
    from agent.compaction.protocols import CompressionTipReader, ConversationLoader, SessionRowReader, class_provides
    # Nested so each check narrows ``session_db`` to its own capability.
    if class_provides(session_db, CompressionTipReader):
        tip = partial(type(session_db).get_compression_tip, session_db)
        if class_provides(session_db, SessionRowReader):
            get_session = partial(type(session_db).get_session, session_db)
            if class_provides(session_db, ConversationLoader):
                return _LineageReads(tip, get_session, partial(type(session_db).get_messages_as_conversation, session_db))
    return None


def _load_live_child(reads: _LineageReads, parent_session_id: str) -> Optional[_LiveChild]:
    """The live tip of ``parent_session_id``. The transitive walk recovers lineages with several hops (root -> mid ->
    tip, #82001); the tip counts only while its row is live and the walk still names it after the load."""
    tip = str(reads.tip(parent_session_id) or parent_session_id)
    if tip == str(parent_session_id):
        return None
    row = reads.row(tip)
    if not isinstance(row, dict) or row.get("ended_at") is not None:
        return None
    history = reads.history(tip)
    if not isinstance(history, list) or not history or str(reads.tip(parent_session_id)) != tip:
        return None
    return _LiveChild(tip, row.get("system_prompt"), history)


def _rebind_engines(agent: Any, session_db: Any, parent_session_id: str, child_session_id: str, store: Any) -> None:
    """Tell the context engine and the memory manager about the adopted continuation; neither may fail it."""
    from agent.compaction._engine_bindings import context_engine_persistence, context_engine_session_db
    from agent.context_engine import ContextEngine
    engine = agent.context_compressor
    # An engine may opt out of the session hook by setting it to None; it is then only rebound.
    on_session_start = engine.on_session_start if isinstance(engine, ContextEngine) else None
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
                child_session_id, parent_session_id=parent_session_id, reset=False, reason="compression")


def _adopt_live_compression_child(
    agent: Any, session_db: Any, parent_session_id: str, store: Any = None
) -> Optional[list[_Row]]:
    """Move an agent bound to a compression-closed parent onto its live continuation tip; returns the tip's
    transcript, or None (nothing changed) when there is no unique live tip.

    Resolve and load first, then mutate the agent, so ambiguous lineage or an unreadable handoff fails closed."""
    reads = _lineage_reads(session_db, store)
    child = _load_live_child(reads, parent_session_id) if reads is not None else None
    if child is None:
        return None
    from agent.conversation_loop import _stored_prompt_matches_runtime
    agent.session_id = child.session_id
    _rebind_session_context(child.session_id)
    _hand_off_session_segment(parent_session_id, child.session_id)
    agent._session_db_created = True
    # The turn skips restore/rebuild while this slot is set, so it holds only the child's own prompt, and only
    # when that prompt matches the current runtime (otherwise None -> rebuild).
    prompt = child.system_prompt
    agent._cached_system_prompt = prompt if prompt and _stored_prompt_matches_runtime(agent, prompt) else None
    agent._last_flushed_db_idx = len(child.history)
    agent._flushed_db_message_session_id = child.session_id
    agent._flushed_db_message_ids = {id(message) for message in child.history if isinstance(message, dict)}
    _rebind_engines(agent, session_db, parent_session_id, child.session_id, store)
    return child.history


def _lease_holder(session_db: Any, session_id: str, store: Any) -> Optional[str]:
    from agent.compaction.protocols import LockHolderReader
    if store is not None:
        return store.coordination.get_compression_lock_holder(session_id=session_id)
    return session_db.get_compression_lock_holder(session_id) if isinstance(session_db, LockHolderReader) else None


def recover_rotated_compression_session(agent: Any) -> Optional[list[_Row]]:
    """At turn start, before any context is built: move off a compression-closed parent.

    Adopts the live continuation (returning its transcript for the turn to use), or reopens the parent when it is an
    orphan with no continuation and no live compression lease. A parent whose lease is still held (an older writer
    mid-publication) is polled briefly instead of being observed in its parent-ended/child-empty middle state."""
    from storage_user_copy import error_type_name
    from agent.agent_init_session import agent_interface
    from agent.compaction.protocols import SessionBound
    if not isinstance(agent, SessionBound) or agent._session_db is None or not agent.session_id:
        return None
    session_db, session_id, store = agent._session_db, agent.session_id, agent_interface(agent)
    try:
        if not _facade()._session_was_rotated_by_compression(session_db, session_id, store):
            return None
        for attempt in range(_LEASED_PARENT_POLLS + 1):
            if attempt:
                time.sleep(_LEASED_PARENT_POLL_SECONDS)
            recovered = _facade()._adopt_live_compression_child(agent, session_db, session_id, store)
            if recovered is not None:
                return recovered
            if not _lease_holder(session_db, session_id, store):
                _reopen_orphaned_parent(session_db, session_id, store)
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
    from agent.compaction.ui.telemetry import _emit_bypassed_attempt_telemetry
    from storage_user_copy import error_type_name
    if lease.db is None or not lease.sid:
        return None

    def sit_out(commit_status: str, failure_class: str, history: list) -> tuple[list, str]:
        lease.release()
        _emit_bypassed_attempt_telemetry(
            agent, attempt.started_at, commit_status=commit_status, failure_class=failure_class,
            approx_tokens=approx_tokens, attempt_seed=attempt.seed)
        return history, _facade()._existing_system_prompt(agent, system_message)

    try:
        if not _facade()._session_was_rotated_by_compression(lease.db, lease.sid, lease.store):
            return None
    except Exception as exc:  # health: allow BLE001 -- an unreadable owner check skips this cycle (fail closed)
        logger.warning(
            "compression session ownership lookup failed for session=%s (%s: %s) - skipping compression this cycle",
            lease.sid, error_type_name(exc), exc, exc_info=True,
        )
        return sit_out("aborted", "session_ownership_unreadable", messages)
    recovered = _facade()._adopt_live_compression_child(agent, lease.db, lease.sid, lease.store)
    if recovered is not None:
        logger.warning("compression recovery: closed session=%s adopted live child=%s", lease.sid, agent.session_id)
    else:
        logger.warning(
            "compression skipped: session=%s is closed by compression and no unique live continuation could be adopted",
            lease.sid,
        )
    return sit_out("skipped", "session_ownership_lost", messages if recovered is None else recovered)
