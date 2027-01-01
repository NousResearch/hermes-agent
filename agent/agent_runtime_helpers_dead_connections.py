"""Pre-turn dead-connection sweep over an agent's OpenAI client pools (primary + cached request
client). Sibling of ``agent.agent_runtime_helpers``, which owns the pool-socket walk."""

from __future__ import annotations

import contextlib
import errno
import logging
import socket
from typing import Any

logger = logging.getLogger("run_agent")  # origin module's logger name: log records / caplog filters unchanged

_WSAEWOULDBLOCK = getattr(errno, "WSAEWOULDBLOCK", 10035)
_WOULD_BLOCK_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "EAGAIN", None),
        getattr(errno, "EWOULDBLOCK", None),
        _WSAEWOULDBLOCK,
    )
    if code is not None
)


def _socket_is_dead(sock) -> bool:
    """Probe socket health with a non-blocking recv peek."""
    has_timeout = callable(getattr(sock, "gettimeout", None)) and callable(
        getattr(sock, "settimeout", None)
    )
    prev_timeout = None
    restore_timeout = False
    restore_blocking = False
    try:
        if has_timeout:
            prev_timeout = sock.gettimeout()
            if prev_timeout != 0.0:
                sock.settimeout(0.0)
                restore_timeout = True
        else:
            sock.setblocking(False)
            restore_blocking = True
        # Non-blocking mode (settimeout(0.0) / setblocking(False)) makes MSG_PEEK
        # non-blocking across POSIX and Windows without POSIX-only MSG_DONTWAIT,
        # and prevents CPython's internal_select() from blocking on timed sockets.
        return sock.recv(1, socket.MSG_PEEK) == b""
    except (BlockingIOError, TimeoutError):
        return False  # no data available: socket is healthy
    except OSError as exc:
        return not (
            exc.errno in _WOULD_BLOCK_ERRNOS
            or getattr(exc, "winerror", None) == _WSAEWOULDBLOCK
        )
    finally:
        with contextlib.suppress(OSError):
            if restore_timeout:
                sock.settimeout(prev_timeout)
            elif restore_blocking:
                sock.setblocking(True)


def _count_dead_pool_sockets(client: Any) -> int:
    """Return the number of sockets in ``client``'s pool that have reached EOF (CLOSE-WAIT)."""
    from agent.agent_runtime_helpers import _iter_pool_sockets
    return sum(1 for sock in _iter_pool_sockets(client) if _socket_is_dead(sock))


def cleanup_dead_connections(agent) -> bool:
    """Detect and clean up dead TCP connections owned by an agent.

    Long-lived chat-completion turns use a cached per-request OpenAI client
    for sequential calls, while ``agent.client`` remains the primary client
    used for runtime rebuilds and provider management.  Inspect both pools:
    a provider FIN on the cached client otherwise stays in CLOSE-WAIT until
    session teardown and can be handed back to the next request.

    Dead sockets on the primary client rebuild that client.  Dead sockets on
    the request cache go through the cache's ownership-aware teardown hook so
    an in-flight worker is aborted safely and an idle client is closed by its
    owner.  Returns True if dead connections were found and cleaned up.
    """
    primary = getattr(agent, "client", None)
    cache = getattr(agent, "_request_client_cache", None)
    request_client = cache.get("client") if isinstance(cache, dict) else None

    clients: list[tuple[str, Any]] = []
    if primary is not None:
        clients.append(("primary", primary))
    if request_client is not None and request_client is not primary:
        clients.append(("request", request_client))
    if not clients:
        return False

    dead_clients: list[tuple[str, Any, int]] = []
    for label, client in clients:
        try:
            dead_count = _count_dead_pool_sockets(client)
            if dead_count:
                dead_clients.append((label, client, dead_count))
        except Exception:
            # Best-effort probe over private httpcore internals: one client's failure must not
            # skip the other's check or abort the turn.
            logger.debug("Dead connection check error for %s client", label, exc_info=True)

    if not dead_clients:
        return False

    total_dead = sum(count for _label, _client, count in dead_clients)
    labels = ", ".join(label for label, _client, _count in dead_clients)
    logger.warning(
        "Found %d dead connection(s) in %s client pool(s) — cleaning up",
        total_dead,
        labels,
    )

    for label, _client, _count in dead_clients:
        try:
            if label == "primary":
                agent._replace_primary_openai_client(reason="dead_connection_cleanup")
            else:
                # This hook clears the cache and chooses close() vs socket
                # shutdown based on whether another worker owns the client.
                agent._close_cached_request_openai_client(reason="dead_connection_cleanup")
        except Exception:
            # Cleaning one pool must not stop the other pool's cleanup.
            logger.debug("Dead connection cleanup error for %s client", label, exc_info=True)
    return True
