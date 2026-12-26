"""Messaging ``/stop`` and ``/new`` process sweeps: the background processes THIS chat's session started.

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


def chat_process_ids(
    session_keys: Iterable[str], conversation_ids: Iterable[object] = (), *, include_persisted: bool = True,
) -> frozenset[str]:
    """The running processes spawned under any of ``session_keys``, fixed NOW: taken before the stop
    yields or releases the session, so a turn that claims the chat afterwards keeps its own processes.
    ``conversation_ids`` are the chat's agent ``session_id``s: ``handoff_process`` re-keys a process a
    subagent hands back to its parent's ``session_id``, not the route key. Those ids are unique per
    conversation, so they reach no other chat."""
    from terminal_backends.hosted_scope import sandbox_visible
    from terminal_backends.process_registry import process_registry
    keys = {k for k in (*session_keys, *conversation_ids) if isinstance(k, str) and k}
    # As in snapshot_running_ids, don't wait on the registry lock on the event loop.
    running = list(process_registry._running.values())
    finished = list(process_registry._finished.values())
    return frozenset(p.id for p in (*running, *finished)
                     if p.session_key in keys and sandbox_visible(p.sandbox_key)
                     and (include_persisted or not p.persist_on_release)
                     and (not p.exited or p._scope_stop_pending))


def kill_chat_processes(ids: frozenset[str], *, source: str = "gateway.stop", consume_output: bool = False) -> int:
    from terminal_backends.process_registry import process_registry
    results = [process_registry.kill_process(pid, source=source, consume_output=consume_output) for pid in ids]
    return sum(r.get("status") in {"killed", "already_exited"} and "scope_stop_failed" not in r for r in results)


async def stop_chat_processes(ids: frozenset[str]) -> int:
    """Kill the processes ``chat_process_ids`` named; how many stopped. Off the loop: each kill waits
    out its process's stop grace period."""
    return await asyncio.to_thread(kill_chat_processes, ids) if ids else 0


def stopped_reply(key: str, killed: int) -> EphemeralReply:
    """The ``/stop`` reply ``key``, plus how many of the chat's background processes it ended."""
    text = t(key)
    if killed:
        text += "\n" + t("gateway.stop.processes_stopped", count=killed)
    return EphemeralReply(text)
