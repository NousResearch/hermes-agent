"""A ``tools/call`` whose server could not be reached: the mark it gets, what the model is told, and the reconnect
that nobody waits for.

Separate from ``errors`` and ``runtime``: a process that outlives ``hermes update`` keeps those in memory and
loads ``handlers`` from the new files, so a name added to them would fail its next MCP call.
"""

from typing import Any

# Value recorded among a call's HTTP statuses (``errors._TOOL_CALL_STATUSES``): no server can have acted on it.
RPC_NOT_SENT = 0

UNREACHABLE_MSG = (
    "Failed: MCP server '{s}' is unreachable. The call was not sent and nothing ran there. Hermes is reconnecting "
    "in the background. Do NOT retry immediately: go on without this server, or try again later.")


def never_sent(statuses: dict) -> bool:
    """True when every request this call made met a closed door. One that got through means the tool may have run."""
    return bool(statuses) and set(statuses.values()) == {RPC_NOT_SENT}


def request_reconnect(server: Any, failed_session: Any) -> None:
    """Ask *server*'s task to reconnect, without waiting. Another call may already have rebuilt the session that
    failed (*failed_session*): that one stays."""
    from tools.mcp import runtime as _loop  # health: allow PLC0415 -- runtime imports errors, which imports this

    def reconnect() -> None:
        rebuilt = server.session is not None and server.session is not failed_session and _loop._server_is_ready(server)
        if not rebuilt and server._in_connect_attempt is not True:
            server._ready.clear()
            server._reconnect_event.set()

    loop = _loop._store.loop
    if loop is not None and loop.is_running():
        loop.call_soon_threadsafe(reconnect)
