"""Messaging-only manual route changes. No running-agent sentinel or implicit queue."""
from __future__ import annotations

import asyncio
from dataclasses import replace

from gateway.config import Platform
from gateway.session_authorities import active_authority
from gateway.session_automation import route_owner_lock
from gateway.session_compression_pause import evict_after_recovery

KEY = "manual_fallback_index"
BUSY = "Session is busy changing routes. Please retry."
FAILED = "Could not save manual fallback. Please retry."


def selected(entry):
    metadata = getattr(entry, "metadata", None)
    return isinstance(metadata, dict) and KEY in metadata


def recovered_selection(store, key, entry, now):
    # Peer recency alone is insufficient. Require both the peer's recovery and the
    # conversation's compression lineage to name the same continuation.
    tip = store._compression_tip_for_session_id(entry.session_id, session_key=key)
    if tip and tip != entry.session_id and entry.origin is not None:
        peer = store._recover_session_from_db(session_key=key, source=entry.origin, now=now, raise_on_lookup_error=True)
        if peer and peer.session_id == tip:
            return replace(entry, session_id=tip)
    return None


def save(store, expected, session_id, enabled):
    def prepare(current):
        if current is not expected or current.session_id != session_id:
            return "abort", None, None
        metadata = dict(current.metadata)
        if enabled:
            metadata[KEY] = 0
        else:
            metadata.pop(KEY, None)
        return "write", replace(current, metadata=metadata).to_dict(), metadata

    def publish(current, metadata):
        if current is not expected or current.session_id != session_id:
            return False
        current.metadata = metadata
        return True

    return store._persist_entry_candidate(expected.session_key, prepare, publish, strict=True, compare_route=True)


def restore_topic(store, entry, target, profile, db):
    """The selected-route store API uses the same primary transaction as /topic restore."""
    from persistence.gateway.routing import TopicRestore
    source = entry.origin
    if not selected(entry) or not source or source.platform != Platform.TELEGRAM or not source.user_id:
        raise OSError("Expected an owned Telegram route")
    topic = TopicRestore(profile, str(source.chat_id), str(source.thread_id), str(source.user_id), entry.session_id)
    fresh = entry if target == entry.session_id else replace(
        entry, session_id=target, metadata={}, model_override=None, prompt_pin=None, _compression_pause_pending=False)
    return store.commit_topic_route(db, entry, entry.session_id, fresh, topic)


def reset_exhausted_selection(store, entry, sid):
    """Keep the old FIFO and selection held if the first automatic reset cannot commit."""
    key = entry.session_key
    try:
        fresh = store.reset_session(key, expected_entry=(entry, sid))
    except Exception:
        with store._lock:
            if store._entries.get(key) is not entry or entry.session_id != sid or not selected(entry):
                raise
            entry._compression_pause_pending = True
            store._state.undurable_compression_pauses[key] = sid
        return None
    if fresh is None:
        raise RuntimeError("Selected route changed before automatic reset")
    return fresh


async def protected_reset(runner, event, entry):
    key, sid = entry.session_key, entry.session_id
    changes = runner.__dict__.setdefault("_fallback_changes", {})
    if changing(runner, key):
        return BUSY
    token = changes[key] = object()
    from gateway.session_automation import move_route_wakes
    from gateway.slash_commands_session import paused_followers
    try:
        with runner._telegram_topic_publication(event.source):
            async with route_owner_lock(runner, sid):
                try:
                    fresh = await asyncio.to_thread(runner.session_store.reset_session, key, expected_entry=(entry, sid))
                except Exception:
                    import logging
                    logging.getLogger(__name__).warning("Manual reset failed", exc_info=True)
                    fresh = None
                if not fresh:
                    return "Reset failed. The conversation was not replaced."
                await move_route_wakes(runner, key, sid)
                paused_count = await paused_followers(runner, sid)
            # Admission has already checked slash access. Only the departed owner may be
            # interrupted, and only after the replacement is durable.
            event.accept_interrupt()
            await runner._hm_stop_owner_turn(key, arrival=getattr(event, "_relay_arrival", None), departed_id=sid)
            await runner._teardown_for_reset(key, entry)
            await runner._bind_topic_after_reset(event.source, fresh)
        return await runner._reset_reply(event, key, sid, fresh, True, paused_count)
    finally:
        if changes.get(key) is token:
            del changes[key]


async def admission_gate(runner, event, source, internal):
    notice = runner._hm_estop_gate(event, source, internal)
    if notice is not None:
        return source, None, notice
    # /topic in the lobby intentionally addresses the lobby, not its most recent lane.
    if not internal and event.get_command() != "topic" and source.platform == Platform.TELEGRAM:
        normalized = await asyncio.to_thread(runner._normalize_source_for_session_key, source)
        if normalized is not source:
            normalized_key = runner._session_key_for_source(normalized)
            if changing(runner, normalized_key):
                return source, None, BUSY
            if selected(runner.session_store.lookup_by_session_key(normalized_key)):
                source = event.source = normalized
    key = runner._session_key_for_source(source)
    return source, key, BUSY if changing(runner, key) else None


def changing(runner, key):
    return key in getattr(runner, "_fallback_changes", {}) or key in getattr(runner, "_topic_restores", ())


def busy(runner, key, sid):
    if runner._is_session_running(key):
        return True
    authority = active_authority(runner)
    if authority is None:
        return False
    live = authority.sessions.get(authority.logical_owner(sid)) if sid else None
    return key in authority._route_turns or bool(live and (
        live.claim_gate.locked() or (live.task and not live.task.done())))


def _validate(runner, source):
    from gateway.run_manual_fallback import _manual_fallback_runtime
    with runner._profile_scope_for_source(source):
        _manual_fallback_runtime(0)


async def _settle(worker, *args, committed=None):
    # Shield the executor future itself: a cancelled wrapper Task could leave a writer behind.
    import contextvars
    from functools import partial
    future = asyncio.get_running_loop().run_in_executor(None, partial(contextvars.copy_context().run, worker, *args))
    cancelled = False
    try:
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError:
                cancelled = True
        result = future.result()
        if result and committed:
            committed()
        return result
    finally:
        if cancelled:
            raise asyncio.CancelledError


def _status(runner, entry, key):
    from gateway.run import _cached_agent_for_hygiene
    agent = _cached_agent_for_hygiene(runner, key)
    automatic = getattr(agent, "_fallback_activated", False) is True
    return ("Manual fallback: " + ("ON" if selected(entry) else "OFF")
            + "\nAutomatic fallback: " + ("active" if automatic else "inactive"))


async def command(runner, event):
    from gateway.run_manual_fallback import UNAVAILABLE
    from hermes_cli.config_backend import ConfigBackendUnavailable
    arg = event.get_command_args().strip().lower()
    if arg not in ("", "on", "off", "status"):
        return "Usage: /fallback [on|off|status]"
    source = runner._normalize_source_for_session_key(event.source)
    if source.platform in (Platform.LOCAL, Platform.API_SERVER):
        return "/fallback only runs in a messaging chat."
    key = runner._session_key_for_source(source)
    store = runner.session_store
    entry = store.lookup_by_session_key(key)
    sid = entry.session_id if entry else None
    changes = runner.__dict__.setdefault("_fallback_changes", {})
    if changing(runner, key) or busy(runner, key, sid):
        return BUSY
    if arg in ("", "status"):
        return _status(runner, entry, key)
    token = changes[key] = object()
    try:
        async with route_owner_lock(runner, sid):
            if arg == "off" and not selected(entry):
                return "Manual fallback: OFF"
            if arg == "on":
                try:
                    await _settle(_validate, runner, source)
                # health: allow BLE001 -- no credential-bearing provider or profile errors in chat or logs
                except (Exception, ConfigBackendUnavailable):
                    return UNAVAILABLE
            if (changes.get(key) is not token or busy(runner, key, sid)
                    or store.lookup_by_session_key(key) is not entry or (entry and entry.session_id != sid)):
                return BUSY
            if entry is None:
                entry = await _settle(store.get_or_create_session, source)
                sid = entry.session_id
                if entry.session_key != key or busy(runner, key, sid) or changes.get(key) is not token:
                    return BUSY
            saved = await _settle(store.set_manual_fallback, entry, sid, arg == "on",
                                  committed=lambda: evict_after_recovery(runner, key, source))
            return "Manual fallback: " + arg.upper() if saved else FAILED
    # health: allow BLE001 -- storage failures may contain serialized route metadata
    except Exception:
        return FAILED
    finally:
        if changes.get(key) is token:
            del changes[key]
