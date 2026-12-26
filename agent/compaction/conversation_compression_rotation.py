"""Session segment rotation helpers for ``agent.conversation_compression``.

Adopting a live compression child (or a durable parent that outgrew the snapshot), recovering a stale agent onto the rotated tip, handing the session
segment (effect fence, shared metrics, context engine) to the successor, the deferred context-engine
notification, and carrying per-session state and source onto the child. Split from the facade (FILE_LINES
cap), which re-exports every name, including the pinned
``finalize_context_engine_compression_notification``. Names tests patch on ``agent.conversation_compression``
are read through :func:`_facade` at call time.
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import TYPE_CHECKING, Any, Optional

from agent.compaction.context_compressor_summary import accepts_keyword_argument
from agent.compaction.conversation_compression_lease import _CompressionLease
from agent.compaction.conversation_compression_store import _held_rows, _read_conversation, _reopen_orphaned_parent
from agent.compaction.conversation_compression_telemetry import _emit_bypassed_attempt_telemetry
from agent.context_engine.host import PENDING_CONTEXT_ENGINE_NOTIFICATION, DeferredEngineNotice
from storage_user_copy import error_type_name

if TYPE_CHECKING:
    from agent.conversation_compression import _Attempt

logger = logging.getLogger("agent.conversation_compression")


def _facade():
    """The facade module, imported lazily: it imports this module at load time."""
    import agent.conversation_compression as facade
    return facade


def _rebind_session_context(session_id: str) -> None:
    """Point the worker thread's session ContextVar and log context at ``session_id``."""
    try:
        from gateway.session_context import set_current_session_id
        set_current_session_id(session_id)
    except Exception:
        os.environ["HERMES_SESSION_ID"] = session_id
    with contextlib.suppress(Exception):
        from hermes_logging import set_session_context
        set_session_context(session_id)


def context_engine_persistence(hook, persistence):
    """``{"persistence": persistence}`` for a context engine hook that accepts that keyword, else ``{}``."""
    return {"persistence": persistence} if accepts_keyword_argument(hook, "persistence") else {}


def context_engine_session_db(agent, session_db):
    """The ``session_db`` the agent's context engine binds. The built-in compressor takes the agent's store; a plugin
    engine is outside code written against ``SessionDB``, so over a storage interface handle it takes the deprecated
    ``hermes_state.SessionDB`` on the same profile's store, one per agent (``close_context_engine_session_db``)."""
    from agent.context_compressor import ContextCompressor
    from persistence_assembly import Persistence

    if type(agent.context_compressor) is ContextCompressor or not isinstance(session_db, Persistence):
        return session_db
    plugin_db = getattr(agent, "_context_engine_session_db", None)
    if plugin_db is None:
        import hermes_state

        plugin_db = agent._context_engine_session_db = hermes_state._engine_session_db(
            agent.context_compressor, session_db.scope.profile_dir / "state.db", read_only=session_db.read_only)
    return plugin_db


def close_context_engine_session_db(agent):
    """Close the plugin context engine's ``SessionDB`` this agent opened, if any."""
    plugin_db, agent._context_engine_session_db = getattr(agent, "_context_engine_session_db", None), None
    if plugin_db is not None:
        plugin_db.close()


def _adopt_live_compression_child(
    agent: Any, session_db: Any, parent_session_id: str, store: Any = None
) -> Optional[list[dict[str, Any]]]:
    """Move a stale compression contender onto the live continuation tip.
    Resolve and load first, then mutate the agent, so ambiguous lineage or an unreadable handoff fails closed.
    Uses the transitive ``get_compression_tip`` walk; a tip is adopted only while its row is still live.

    Resolution uses the canonical transitive walk ``get_compression_tip`` so a lineage with >=2 compression
    hops (root -> mid -> tip) recovers to the live tip — the depth-1 ``find_live_compression_child`` lookup
    this used to call finds no live *direct* child in that shape and skipped recovery (#82001). The tip walk
    returns the input id when no continuation exists, and a resolved tip is adopted only while its row is
    still live — both cases fail closed exactly as before. ``store`` is the writer handle beside ``session_db``.
    """
    if store is not None:
        def resolver(_db: Any, sid: str) -> str:
            return store.lineage.tip(sid)

        def row_getter(_db: Any, sid: str) -> Optional[dict[str, Any]]:
            record = store.sessions.get(sid)
            return None if record is None else {"ended_at": record.ended_at, "system_prompt": record.system_prompt}

        def loader(_db: Any, sid: str) -> list[dict[str, Any]]:
            return _read_conversation(store, sid)
    else:
        resolver = getattr(type(session_db), "get_compression_tip", None)
        row_getter = getattr(type(session_db), "get_session", None)
        loader = getattr(type(session_db), "get_messages_as_conversation", None)
        if not callable(resolver) or not callable(row_getter) or not callable(loader):
            return None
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
    # Revalidate after loading: the tip may have rotated or a competing
    # continuation may have appeared between the two DB reads.
    confirmed = resolver(session_db, parent_session_id)
    if not confirmed or str(confirmed) != child_session_id:
        return None
    agent.session_id = child_session_id
    _rebind_session_context(child_session_id)
    _hand_off_session_segment(parent_session_id, child_session_id)
    agent._session_db_created = True
    # The turn skips restore/rebuild while this slot is set, so it may hold only the child's own
    # prompt, and only when that prompt matches the current runtime (otherwise None -> rebuild).
    # Turn-start adoption runs before _restore_primary_runtime on purpose; a reject here is re-checked by the normal restore.
    from agent.conversation_loop import _stored_prompt_matches_runtime
    child_prompt = child.get("system_prompt")
    agent._cached_system_prompt = (
        child_prompt if child_prompt and _stored_prompt_matches_runtime(agent, child_prompt) else None
    )
    agent._last_flushed_db_idx = len(recovered)
    agent._flushed_db_message_session_id = child_session_id
    agent._flushed_db_message_ids = {id(message) for message in recovered if isinstance(message, dict)}
    on_session_start = getattr(agent.context_compressor, "on_session_start", None)
    if callable(on_session_start):
        with _facade()._swallow('context engine compression-child adoption failed: %s'):
            on_session_start(
                child_session_id, boundary_reason="compression", old_session_id=parent_session_id,
                session_db=context_engine_session_db(agent, session_db),
                platform=getattr(agent, "platform", None) or "cli",
                conversation_id=getattr(agent, "_gateway_session_key", None),
                **context_engine_persistence(on_session_start, store),
            )
    else:
        bind_state = getattr(agent.context_compressor, "bind_session_state", None)
        if callable(bind_state):
            with contextlib.suppress(Exception):
                bind_state(session_db=context_engine_session_db(agent, session_db), session_id=child_session_id,
                           **context_engine_persistence(bind_state, store))
    with _facade()._swallow('memory manager compression-child adoption failed: %s'):
        if agent._memory_manager:
            agent._memory_manager.on_session_switch(
                child_session_id, parent_session_id=parent_session_id, reset=False, reason="compression"
            )
    return recovered


def recover_rotated_compression_session(agent: Any) -> Optional[list[dict[str, Any]]]:
    """Recover a stale live agent before a new turn writes to its old parent."""
    session_db = getattr(agent, "_session_db", None)
    session_id = getattr(agent, "session_id", None) or ""
    if session_db is None or not session_id:
        return None
    from agent.agent_init_session import agent_interface
    store = agent_interface(agent)
    try:
        if not _facade()._session_was_rotated_by_compression(session_db, session_id, store):
            return None
        # Rotation holds the parent lease until the child handoff is durable; wait
        # briefly rather than observe the parent-ended/child-empty intermediate state.
        holder_getter = getattr(session_db, "get_compression_lock_holder", None)
        for attempt in range(21):
            recovered = _facade()._adopt_live_compression_child(agent, session_db, session_id, store)
            if recovered is not None:
                return recovered
            if store is not None:
                holder = store.coordination.get_compression_lock_holder(session_id=session_id)
            else:
                holder = holder_getter(session_id) if callable(holder_getter) else None
            if not holder:
                _reopen_orphaned_parent(session_db, session_id, store)
                return None
            if attempt == 20:
                return None
            _facade().time.sleep(0.05)
        return None
    except Exception as exc:
        logger.warning(
            "compression session recovery failed for session=%s (%s: %s)", session_id, error_type_name(exc), exc
        )
        return None


def _hand_off_session_segment(old_session_id: str, new_session_id: str) -> None:
    """Transfer outstanding write restrictions and metrics to the compression successor."""
    from agent.subagents.effect_fence import carry_fence
    carry_fence(old_session_id, new_session_id)
    with _facade()._swallow('shared-metrics segment hand-off failed', exc_info=True):
        from hermes_cli.observability.relay_shared_metrics import rotate_segment
        rotate_segment(old_session_id, new_session_id)


def _notify_context_engine_compression_complete(agent: Any, *, new_session_id: str, old_session_id: str) -> bool:
    """Notify observers after durable compression; relay failure must not undo the commit."""
    with _facade()._swallow('relay segment rotation notification failed', exc_info=True):
        from agent import relay_runtime
        relay_runtime.SESSION_COORDINATOR.notify_session_compacted(
            profile_key=relay_runtime.current_profile_key(), session_id=new_session_id, old_session_id=old_session_id
        )
    _hand_off_session_segment(old_session_id, new_session_id)
    callback = getattr(agent.context_compressor, "on_session_start", None)
    if not callable(callback):
        return False
    try:
        callback(
            new_session_id, boundary_reason="compression", old_session_id=old_session_id,
            platform=getattr(agent, "platform", None) or "cli",
            conversation_id=getattr(agent, "_gateway_session_key", None),
        )
        return True
    except Exception:
        # Context-engine hooks are observers. A callback failure must not undo
        # history that the core or an outer host transaction already committed.
        logger.debug("context engine on_session_start (compression) failed", exc_info=True)
        return False


def _queue_context_engine_compression_notification(agent: Any, *, new_session_id: str, old_session_id: str) -> None:
    """Stage exactly one existing hook call for an outer host transaction."""
    if isinstance(getattr(agent, PENDING_CONTEXT_ENGINE_NOTIFICATION, None), DeferredEngineNotice):
        raise RuntimeError("a compression notification is already pending")
    setattr(agent, PENDING_CONTEXT_ENGINE_NOTIFICATION, DeferredEngineNotice(agent, lambda: _facade()._notify_context_engine_compression_complete(
        agent, new_session_id=new_session_id, old_session_id=old_session_id)))


def finalize_context_engine_compression_notification(agent: Any, *, committed: bool) -> bool:
    """Emit or discard a deferred notification; repeated calls are no-ops."""
    pending = getattr(agent, PENDING_CONTEXT_ENGINE_NOTIFICATION, None)
    setattr(agent, PENDING_CONTEXT_ENGINE_NOTIFICATION, None)
    return pending.settle(committed) if isinstance(pending, DeferredEngineNotice) else False


def _carry_session_state_to_child(agent: Any, old_session_id: str, old_title: Any) -> None:
    """Migrate /goal, /heartbeat, /loop state, rejected-thinking fingerprints and the title from the parent to the child.
    Each lookup is a flat per-session read with no parent walk, so state would silently die at the boundary. The title
    is carried unchanged (renumbering per rotation made one session look like many); its provenance is read BEFORE the
    transfer clears the ancestor's row, then restored so an inherited auto-title stays upgradeable.
    """
    # /goal, /heartbeat, /loop: carried locally, or atomically by the owner on a RuntimeSessionStore.
    from agent.compaction.compression_automation import carry_compression_automation
    carry_compression_automation(agent, old_session_id)
    with _facade()._swallow('Could not carry rejected thinking on compression: %s'):
        from agent.anthropic_thinking_replay import carry_rejected_thinking_to_session
        carry_rejected_thinking_to_session(agent, old_session_id)
    if not old_title:
        return
    from agent.agent_init_session import agent_interface
    store = agent_interface(agent)
    sessions = store.sessions if store is not None else None
    _src = None
    with _facade()._swallow('Could not read title provenance: %s'):
        _src = (sessions.get_title_source(old_session_id) if sessions is not None
                else agent._session_db.get_session_title_source(old_session_id))
    try:
        (sessions.set_title if sessions is not None else agent._session_db.set_session_title)(agent.session_id, old_title)
    except Exception as e:
        logger.debug("Could not propagate title on compression: %s", e)
        return
    # Setting the title records "user"; restore the original authority.
    if _src is not None:
        with _facade()._swallow('Could not propagate title provenance: %s'):
            (sessions.set_title_source if sessions is not None
             else agent._session_db.set_session_title_source)(agent.session_id, _src)


def _compression_child_source(agent: Any, parent_session_id: str) -> str:
    """The parent row's persisted source: a compression child is the same conversation, so a ``--source tool``,
    ``oneshot`` or inherited ``kanban`` label must not degrade to the bare ``agent.platform`` (#112550)."""
    from agent.agent_init_session import agent_interface
    store = agent_interface(agent)
    source = None
    with contextlib.suppress(Exception):
        if store is not None:
            record = store.sessions.get(parent_session_id)
            source = record.source if record is not None else None
        else:
            parent = agent._session_db.get_session(parent_session_id)
            source = parent.get("source") if parent else None
    if source:
        return source
    from agent.session_source import session_source_for
    return session_source_for(getattr(agent, "platform", None))


def _adopt_if_parent_rotated(
    agent: Any, lease: _CompressionLease, messages: list, system_message: str, *, attempt: _Attempt,
    approx_tokens: Optional[int],
) -> Optional[tuple[list, str]]:
    """Sit out (or adopt the live child) when the parent was already rotated.
    A late contender can take the parent lock after the winner released it and rotated; holding the lock does
    not prove this agent still owns a live parent. Returns the ``compress_context`` result to hand back, or
    None to proceed. Each returning exit logs its own attempt record."""
    if lease.db is None or not lease.sid:
        return None
    try:
        _parent_already_rotated = _facade()._session_was_rotated_by_compression(lease.db, lease.sid, lease.store)
    except Exception as _session_err:
        logger.warning(
            "compression session ownership lookup failed for session=%s (%s: %s) - skipping compression this cycle",
            lease.sid, error_type_name(_session_err), _session_err,
        )
        lease.release()
        _emit_bypassed_attempt_telemetry(
            agent, attempt.started_at, commit_status="aborted", failure_class="session_ownership_unreadable",
            approx_tokens=approx_tokens, attempt_seed=attempt.seed,
        )
        return messages, _facade()._existing_system_prompt(agent, system_message)
    if not _parent_already_rotated:
        return None
    recovered_messages = _facade()._adopt_live_compression_child(agent, lease.db, lease.sid, lease.store)
    lease.release()
    _emit_bypassed_attempt_telemetry(
        agent, attempt.started_at, commit_status="skipped", failure_class="session_ownership_lost",
        approx_tokens=approx_tokens, attempt_seed=attempt.seed,
    )
    _existing_sp = _facade()._existing_system_prompt(agent, system_message)
    if recovered_messages is not None:
        logger.warning("compression recovery: stale session=%s adopted live child=%s", lease.sid, agent.session_id)
        return recovered_messages, _existing_sp
    logger.warning(
        "compression skipped: session=%s was already rotated by "
        "another compression path, but no unique live child could be adopted", lease.sid,
    )
    return messages, _existing_sp


def _adopt_grown_durable_parent(agent: Any, lease: _CompressionLease, messages: list) -> Optional[list]:
    """Return the durable parent transcript when it outgrew the in-memory snapshot.
    Rotation only (in-place never loses rows). The snapshot predates the lease: if durable grew, a writer
    committed a turn — ADOPT it (aborting wedged busy sessions forever). Length check only: in-memory edits of
    past turns are legal. Adoption advances ``lease.watermark`` to the snapshot's newest row, so publication
    clones only rows the snapshot does not already carry."""
    if lease.db is None or not lease.sid:
        return None
    if lease.store is not None:
        def durable_loader(_db: Any, sid: str, include_row_ids: bool = False) -> list[dict[str, Any]]:
            return _read_conversation(lease.store, sid, include_row_ids=include_row_ids)
    else:
        durable_loader = getattr(type(lease.db), "get_messages_as_conversation", None)
        if not callable(durable_loader):
            return None
    durable_parent, own = _held_rows(agent, lease, messages, durable_loader(lease.db, lease.sid, include_row_ids=True))
    if not (isinstance(durable_parent, list) and len(durable_parent) - own > len(messages)):
        return None
    # The in-memory transcript carries the CURRENT turn's un-persisted user tail (anchored by
    # _persist_user_message_idx) that the durable snapshot read above does not contain yet. Flush that tail
    # through the normal rotation-boundary path (conversation_history = the already-durable prefix, #68196
    # boundary) BEFORE adopting, then re-read the durable parent so the adopted snapshot includes the live
    # input. If the flush fails (or the anchor is unknown), skip adoption entirely: replacing the in-memory
    # transcript with a snapshot that lacks the user's input would silently drop it from the summarized and
    # rotated history (#adopt-live-tail).
    _preflush_idx = getattr(agent, "_persist_user_message_idx", None)
    # No un-persisted tail means the transcript is fully durable: adopting the longer parent cannot drop input.
    _preflush_ok = True
    if isinstance(_preflush_idx, int) and 0 <= _preflush_idx < len(messages):
        _preflush_ok = False
        with contextlib.suppress(Exception):
            _preflush_ok = agent._flush_messages_to_session_db(messages, conversation_history=messages[:_preflush_idx])
    if not _preflush_ok:
        logger.warning(
            "compression: session=%s grew before lease (%d → %d msgs) but the pre-adoption flush of the "
            "live tail failed; skipping durable-snapshot adoption so un-persisted user input is kept",
            lease.sid, len(messages), len(durable_parent),
        )
        return None
    # Re-read after the flush so the adopted snapshot carries the just-persisted tail.
    durable_parent, _ = _held_rows(agent, lease, messages, durable_loader(lease.db, lease.sid, include_row_ids=True))
    if not (isinstance(durable_parent, list) and len(durable_parent) > len(messages)):
        return None
    adopted_row_ids = [rid for m in durable_parent if isinstance(rid := m.pop("_row_id", None), int)]
    if lease.watermark is not None and adopted_row_ids:
        lease.watermark = max(lease.watermark, *adopted_row_ids)
    logger.info(
        "compression: session=%s grew before lease (%d → %d msgs); adopting durable snapshot", lease.sid, len(messages),
        len(durable_parent),
    )
    return durable_parent
