"""Compression exhaustion is a route policy, independent of the FIFO's execution state.

Only recovery commits remove the marker. In particular a missing setting is *not* an
operator's request to reset an already-paused conversation.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Literal

from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.config_effective import load_user_config_effective

logger = logging.getLogger(__name__)
PAUSE_KEY = "compression_paused"


def is_paused(entry) -> bool:
    metadata = getattr(entry, "metadata", None)
    return ((isinstance(metadata, dict) and metadata.get(PAUSE_KEY) is True)
            or getattr(entry, "_compression_pause_pending", False) is True)


def route_paused(store, key) -> bool:
    return is_paused(store.lookup_by_session_key(key)) if store is not None else False


def adapter_paused(adapter, key) -> bool:
    return route_paused(getattr(adapter, "_session_store", None), key)


def pause_notice(*, durable: bool = True) -> str:
    notice = ("Conversation paused after context compression was exhausted. "
              "Use /compress to reduce it, /new to start fresh, or /resume <session> "
              "to switch to another authorized conversation. /retry cannot recover this pause.")
    if not durable:
        notice += " The pause could not be saved; restart durability is not guaranteed."
    return notice


def exhaustion_action(runner, source) -> Literal["reset", "pause"] | None:
    """Read the owning profile's presence-sensitive effective config, including managed policy."""
    try:
        with runner._profile_scope_for_source(source):
            config = load_user_config_effective(fail_closed=True)
        compression = config.get("compression")
        value = compression.get("exhaustion_action") if isinstance(compression, dict) else None
        return value if isinstance(value, str) and value in ("reset", "pause") else None
    except (Exception, ConfigBackendUnavailable):
        logger.warning("Could not read compression exhaustion policy; retaining any existing pause", exc_info=True)
        return None


async def hold_exhausted_input(runner, result, source) -> bool:
    """Apply native terminal-exhaustion exclusions before consuming adapter follow-ups."""
    from gateway.config import Platform
    from gateway.session_detached import detached_route_of
    if (not result.get("compression_exhausted") or result.get("compression_deferred")
            or source.platform == Platform.API_SERVER or detached_route_of(source)):
        return False
    return await asyncio.to_thread(exhaustion_action, runner, source) == "pause"


def commit_route(store, expected, replacement, *, expected_id=None, adopt=False, compare_route=False) -> bool:
    """Commit a recovery transition off-lock, then publish only to the same route."""
    from dataclasses import replace
    key = expected.session_key
    expected_id = expected_id or expected.session_id
    require_pause = is_paused(expected)

    def prepare(current):
        if current is not expected or current.session_id != expected_id or is_paused(current) != require_pause:
            return "abort", None, None
        candidate = replace(current, session_id=replacement) if adopt else replacement
        return "write", candidate.to_dict(), candidate

    def publish(current, candidate):
        if adopt:
            current.session_id = candidate.session_id
        else:
            store._entries[key] = candidate
        store._state.undurable_compression_pauses.pop(key, None)
        return True

    return store._persist_entry_candidate(key, prepare, publish, strict=True, compare_route=compare_route)


def set_pause(store, key, expected_id, paused: bool) -> bool:
    """CAS the route marker without touching user activity. Initial save failure stays fail-closed."""
    from dataclasses import replace

    def apply(entry, metadata):
        # Shutdown can pre-mark a turn before it exhausts. Retire that marker with
        # the pause, or when recovering a legacy route that still has both flags.
        if paused or is_paused(entry):
            entry.resume_pending = False
            entry.resume_reason = None
            entry.last_resume_marked_at = None
        entry.metadata = metadata
        entry._compression_pause_pending = False

    def prepare(entry):
        if entry.session_id != expected_id:
            return "abort", None, None
        metadata = dict(entry.metadata)
        if paused:
            metadata[PAUSE_KEY] = True
        else:
            metadata.pop(PAUSE_KEY, None)
        candidate = replace(entry)
        apply(candidate, metadata)
        return "write", candidate.to_dict(), metadata

    def publish(entry, metadata):
        apply(entry, metadata)
        store._state.undurable_compression_pauses.pop(key, None)
        return True

    try:
        return store._persist_entry_candidate(key, prepare, publish, strict=True)
    except Exception:
        if not paused:
            raise
        with store._lock:
            entry = store._entries.get(key)
            if entry is not None and entry.session_id == expected_id:
                if "manual_fallback_index" in entry.metadata:
                    entry._compression_pause_pending = True
                else:
                    entry.metadata = {**entry.metadata, PAUSE_KEY: True}
                store._state.undurable_compression_pauses[key] = expected_id
        logger.warning("Compression pause is process-local: primary routing write failed", exc_info=True)
        return False


async def settle_pause(operation):
    """Keep the turn/command guard until a started write and its publication have settled."""
    task = asyncio.create_task(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                continue
        if not task.cancelled() and task.exception() is not None:
            logger.warning("Compression recovery failed during cancellation", exc_info=task.exception())
        raise


async def gate_message(runner, event, source, key) -> str | None:
    """Before enrichment/admission. Slash commands keep their normal access checks and handlers."""
    if key in getattr(runner, "_topic_restores", ()):
        return "Session recovery is still settling. Please retry."
    if event.get_command():
        return None
    entry = runner.session_store.lookup_by_session_key(key)
    if not is_paused(entry):
        return None
    paused_id = entry.session_id
    if await asyncio.to_thread(exhaustion_action, runner, source) == "reset":
        if runner.session_store.lookup_by_session_key(key) is not entry or entry.session_id != paused_id:
            return "Conversation changed during recovery. Please resend your message."
        try:
            await settle_pause(runner._hmwa_rotate_exhausted_session(entry, key, source, paused_id=paused_id))
        except Exception:
            logger.warning("Paused conversation reset failed; retaining its queues", exc_info=True)
            return pause_notice()
        return None
    return pause_notice(durable=key not in runner.session_store._state.undurable_compression_pauses)


def wake_recovered(runner, key, source) -> None:
    """After committed recovery, re-arm accepted FIFO input and the adapter's held slot."""
    from gateway.session_authorities import active_authority
    from gateway.session_contract import SessionRef
    authority = active_authority(runner)
    entry = runner.session_store.lookup_by_session_key(key)
    if authority is not None and entry is not None:
        owner = authority.logical_owner(entry.session_id)
        if owner in authority.sessions:
            authority._schedule(SessionRef(authority.profile_id, owner))
    adapter = runner._delivery_adapter_for(source)
    if adapter is None:
        return
    if key not in adapter._pending_messages and runner._overflow_queue(key):
        adapter._pending_messages[key] = runner._promote_queued_event(key, adapter, None)
    if key not in adapter._active_sessions:
        pending = adapter._pending_messages.pop(key, None)
        if pending is not None:
            runner._promote_queued_event(key, adapter, pending)
            adapter._start_session_processing(pending, key)


async def clear_after_compress(runner, source, entry, *, evict=True) -> None:
    """A committed smaller transcript unlocks only after the route marker's primary clear commits."""
    if is_paused(entry):
        if not await asyncio.to_thread(set_pause, runner.session_store, entry.session_key, entry.session_id, False):
            raise RuntimeError("compressed conversation no longer owns its route")
        if evict:
            evict_after_recovery(runner, entry.session_key, source)
        wake_recovered(runner, entry.session_key, source)


def evict_after_recovery(runner, key, source):
    """A steer arriving while paused belongs to the held input, not the evicted agent."""
    steer = runner._take_steer_before_eviction(key, source)
    runner._evict_cached_agent(key)
    runner._queue_steer_after_eviction(key, source, steer)
