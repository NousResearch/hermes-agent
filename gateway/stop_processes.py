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


def _kill_for_keys(keys: frozenset[str]) -> int:
    from tools.process_registry import process_registry
    ids = {p["session_id"] for key in keys for p in process_registry.list_sessions(session_key=key)
           if p.get("status") == "running"}
    results = [process_registry.kill_process(pid, source="gateway.stop", consume_output=False) for pid in ids]
    return sum(r.get("status") in {"killed", "already_exited"} and "scope_stop_failed" not in r for r in results)


async def stop_chat_processes(session_keys: Iterable[str]) -> int:
    """Kill the running processes spawned under any of ``session_keys``; how many stopped. Off the loop:
    each kill waits out its process's stop grace period."""
    keys = frozenset(k for k in session_keys if k)
    return await asyncio.to_thread(_kill_for_keys, keys) if keys else 0


def stopped_reply(key: str, killed: int) -> EphemeralReply:
    """The ``/stop`` reply ``key``, plus how many of the chat's background processes it ended."""
    text = t(key)
    if killed:
        text += "\n" + t("gateway.stop.processes_stopped", count=killed)
    return EphemeralReply(text)
