"""A ``tools/call`` whose server could not be reached: the mark it gets, what the model is told, and how long the
call may wait for the server to come back.

Separate from ``errors`` and ``runtime``: a process that outlives ``hermes update`` keeps those in memory and
loads ``handlers`` from the new files, so a name added to them would fail its next MCP call.
"""

import time
from contextvars import ContextVar
from typing import Any, Optional

from tools.context import is_interrupted

# Value recorded among a call's HTTP statuses (``errors._TOOL_CALL_STATUSES``): no server can have acted on it.
RPC_NOT_SENT = 0

# How long a call may wait for a parked server: enough for one that is back up.
KNOWN_DOWN_WAIT_SEC = 1.0
# How long an unsent call may wait for a server that is restarting.
RESTART_WAIT_SEC = 5.0
_RESTART_WAKE_INTERVAL_SEC = 0.5
_REFUSED_WAKE_INTERVAL_SEC = 5.0

# How long a call may take to open its connection; the answer keeps the tool's own limit. Two lost packets still fit
# (the system retries after 1 and 3 s). None while no call is running: first connects and sign-in keep their time.
_CALL_CONNECT_LIMIT_SEC = 5.0
_call_connect_limit: ContextVar[Optional[float]] = ContextVar("mcp_call_connect_limit", default=None)


def limit_call_connect(config: Any) -> None:
    """For the call this context makes: a host that swallows connections is unreachable after a few seconds. A
    ``connect_timeout`` the user configured wins."""
    _call_connect_limit.set(None if "connect_timeout" in (config or {}) else _CALL_CONNECT_LIMIT_SEC)


def apply_connect_limit(request: Any) -> None:
    """Shorten the connect phase of an httpx request that carries a call's RPC."""
    limit = _call_connect_limit.get()
    timeout = request.extensions.get("timeout")
    if limit is not None and isinstance(timeout, dict) and (timeout.get("connect") or float("inf")) > limit:
        request.extensions = {**request.extensions, "timeout": {**timeout, "connect": limit}}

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
        if server.session is None and not _loop._can_proactively_wake(server):
            return
        if not rebuilt and server._in_connect_attempt is not True:
            server._ready.clear()
            server._woken_by_call = True
            server._reconnect_event.set()

    loop = _loop._store.loop
    if loop is not None and loop.is_running():
        loop.call_soon_threadsafe(reconnect)


def is_parked(server: Any) -> bool:
    return bool(getattr(server, "_parked_tool_names", None))


def outage_wait_left(server: Any) -> float:
    """Seconds the calls to a remote *server* may still wait in this outage. The first one that waits starts the
    clock, calls made beside it share it, and later ones find it run out; a new session resets it."""
    now = time.monotonic()
    until = getattr(server, "_outage_wait_until", None)
    if until is None:
        until = server._outage_wait_until = now + RESTART_WAIT_SEC
    return max(0.0, until - now)


def wait_until_back(server: Any, seconds: float, *, failed_session: Any = None, failures: Optional[int] = None) -> bool:
    """Whether *server* has a session other than *failed_session* within *seconds*. With *failures* (its count of failed
    attempts so far) the first new failure ends the wait; without, the server is tried again every half second, as one
    that is restarting refuses until it is up. Raises ``InterruptedError`` on Stop."""
    from tools.mcp import runtime as _loop  # health: allow PLC0415 -- runtime imports errors, which imports this

    now = time.monotonic()
    deadline, next_wake, was_parked = now + seconds, now + _RESTART_WAKE_INTERVAL_SEC, is_parked(server)
    while True:
        session = server.session
        if session is not None and session is not failed_session and _loop._server_is_ready(server):
            return True
        if is_interrupted():
            raise InterruptedError("User sent a new message")
        now = time.monotonic()
        if (now >= deadline or server._shutdown_event.is_set() or (is_parked(server) and not was_parked)
                or (failures is not None and _loop._failure_seq(server) > failures)):
            return False
        if failures is None and now >= next_wake:
            _loop._wake_if_disconnected(server)
            next_wake = now + _RESTART_WAKE_INTERVAL_SEC
        time.sleep(0.05)


def wake_while_refused(server: Any) -> None:
    """While the breaker refuses calls, let one look whether *server* is back: a reconnect that succeeds closes the
    breaker. Spaced out, so a model that keeps calling does not start a crashing local server over and over."""
    from tools.mcp import runtime as _loop  # health: allow PLC0415 -- runtime imports errors, which imports this

    now = time.monotonic()
    if server.session is None and now - getattr(server, "_refused_wake_at", -_REFUSED_WAKE_INTERVAL_SEC) \
            >= _REFUSED_WAKE_INTERVAL_SEC:
        server._refused_wake_at = now
        _loop._wake_if_disconnected(server)
