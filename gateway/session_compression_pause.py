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
    return isinstance(metadata, dict) and metadata.get(PAUSE_KEY) is True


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


def commit_route(store, entry) -> None:
    """Lock-held primary commit, before publishing the candidate or destroying old resources."""
    data, generation = store._snapshot_routing_locked()
    data[entry.session_key] = entry.to_dict()
    store._persist_routing_data(data, generation, strict=True)


def set_pause(store, key, expected_id, paused: bool) -> bool:
    """CAS the route marker without touching user activity. Initial save failure stays fail-closed."""
    def mutate(entry):
        if paused:
            entry.metadata[PAUSE_KEY] = True
        else:
            entry.metadata.pop(PAUSE_KEY, None)
    return store._update_entry(key, mutate, strict=True, expected_session_id=expected_id,
                               retain_on_failure=paused)


async def gate_message(runner, event, source, key) -> str | None:
    """Before enrichment/admission. Slash commands keep their normal access checks and handlers."""
    entry = runner.session_store.lookup_by_session_key(key)
    if not is_paused(entry) or event.get_command():
        return None
    if await asyncio.to_thread(exhaustion_action, runner, source) == "reset":
        try:
            await runner._hmwa_rotate_exhausted_session(entry, key, source)
        except Exception:
            logger.warning("Paused conversation reset failed; retaining its queues", exc_info=True)
            return pause_notice()
        return None
    return pause_notice(durable=key not in getattr(runner.session_store, "_undurable_compression_pauses", {}))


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
    if adapter is not None and key not in adapter._active_sessions:
        pending = adapter._pending_messages.pop(key, None)
        if pending is not None:
            adapter._start_session_processing(pending, key)


async def clear_after_compress(runner, source, entry) -> None:
    """A committed smaller transcript unlocks only after the route marker's primary clear commits."""
    if is_paused(entry):
        if not await asyncio.to_thread(set_pause, runner.session_store, entry.session_key, entry.session_id, False):
            raise RuntimeError("compressed conversation no longer owns its route")
        wake_recovered(runner, entry.session_key, source)
