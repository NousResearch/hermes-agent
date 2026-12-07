"""Messaging ``/stop``'s process sweep: the background processes THIS chat's session started.

A process belongs to the chat whose gateway session key it was spawned under
(``ProcessSession.session_key``, the key the session-reset guard reads). Keys are namespaced by
profile and chat, so another chat's or profile's processes never match; the registry-wide
``kill_all`` the classic CLI's ``/stop`` runs would reach every chat the gateway serves. An explicit
stop, so a ``persist_on_release`` job of this chat is still reached (#41225).
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable

from agent.i18n import t
from gateway.platforms.base import EphemeralReply


async def process_notice_stopped(session_id, session=None, *, authority=None, owner=None) -> bool:
    """Suppress automatic delivery, not result reads; await any in-flight stop's outcome."""
    from terminal_backends.process_registry import process_registry
    if not isinstance(session_id, str) or not session_id:
        return False
    while True:
        status = process_registry.chat_stop_status(session_id, session=session)
        if status is None or isinstance(status, bool):
            break
        if await asyncio.shield(asyncio.wrap_future(status)):
            return True
        # A concurrent Stop can take over after a failed attempt.
    if status is not None or authority is None or session is not None:
        return bool(status)
    # Queued rows survive gateway restart and can outlive the finished registry cache.
    from gateway.session_authorities import async_owner_scope
    from gateway.session_context import scoped_current_session_id
    from terminal_backends.process_registry_results import load_completed_results
    async with async_owner_scope(authority):
        # Admissions use the logical root; retained results belong to the current compression tip.
        target = await authority.persistence.aio.lineage.tip(owner) or owner
        with scoped_current_session_id(target):
            retained = await asyncio.to_thread(load_completed_results, session_id)
    record = retained.get(session_id)
    return bool(record and record.termination_source == "gateway.stop")


def chat_process_ids(session_keys: Iterable[str], conversation_ids: Iterable[object] = ()) -> frozenset[str]:
    """The running processes spawned under any of ``session_keys``, fixed NOW: taken before the stop
    yields or releases the session, so a turn that claims the chat afterwards keeps its own processes.
    ``conversation_ids`` are the chat's agent ``session_id``s: ``handoff_process`` re-keys a process a
    subagent hands back to its parent's ``session_id``, not the route key. Those ids are unique per
    conversation, so they reach no other chat."""
    from terminal_backends.hosted_scope import sandbox_visible
    from terminal_backends.process_registry import process_registry
    keys = {k for k in (*session_keys, *conversation_ids) if isinstance(k, str) and k}
    with process_registry._lock:  # an exited parent whose scope stop failed is retried, as kill_all does
        return frozenset(p.id for p in (*process_registry._running.values(), *process_registry._finished.values())
                         if p.session_key in keys and sandbox_visible(p.sandbox_key)
                         and (not p.exited or p._scope_stop_pending))


def _kill(ids: frozenset[str]) -> int:
    from terminal_backends.process_registry import process_registry
    results = [process_registry.kill_process(pid, source="gateway.stop", consume_output=False) for pid in ids]
    return sum(r.get("status") in {"killed", "already_exited"} and "scope_stop_failed" not in r for r in results)


async def stop_chat_processes(ids: frozenset[str]) -> int:
    """Kill the processes ``chat_process_ids`` named; how many stopped. Off the loop: each kill waits
    out its process's stop grace period."""
    return await asyncio.to_thread(_kill, ids) if ids else 0


def stopped_reply(key: str, killed: int) -> EphemeralReply:
    """The ``/stop`` reply ``key``, plus how many of the chat's background processes it ended."""
    text = t(key)
    if killed:
        text += "\n" + t("gateway.stop.processes_stopped", count=killed)
    return EphemeralReply(text)
