"""Bind an aiohttp ``TCPSite`` for the HTTP-serving adapters (webhook, api_server): exclusive on macOS,
yet able to rebind over a lingering TIME_WAIT socket right after a gateway restart."""

from __future__ import annotations

import asyncio
import errno
import ipaddress
import logging
import socket
import sys
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from aiohttp import web

from gateway.platforms.shared_ingress import is_wildcard_host

logger = logging.getLogger(__name__)


def _darwin_probe_bind(
    family: int,
    sockaddr: tuple[Any, ...],
    *,
    socktype: int = socket.SOCK_STREAM,
    proto: int = 0,
    v6only: Optional[int] = None,
) -> None:
    with socket.socket(family, socktype, proto) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if v6only is not None:
            probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, v6only)
        probe.bind(sockaddr)


def _darwin_has_bound_listener(host: str, port: int) -> bool:
    """True unless Darwin's PCB table has neither an exact nor a wildcard listener for ``host:port``.

    Used only after a TCP connect probe times out (for example on a local Tailscale/utun IP where
    closed ports drop SYN packets instead of replying RST). With ``SO_REUSEADDR`` and without
    ``SO_REUSEPORT`` or ``listen()``, XNU rejects ``bind()`` with ``EADDRINUSE`` when any bound or
    listening socket owns that exact address or wildcard (and ``EADDRNOTAVAIL`` when ``host`` is not
    local), while permitting ``bind()`` over lingering ``TIME_WAIT`` sockets. Any failure fails
    closed (``True``) so ``start_tcp_site`` stays exclusive."""
    if port <= 0 or is_wildcard_host(host):
        return True
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        if not infos:
            return True
        wildcard_v4 = False
        wildcard_v6 = False
        for family, socktype, proto, _canon, sockaddr in infos:
            if family not in (socket.AF_INET, socket.AF_INET6):
                return True
            addr = ipaddress.ip_address(str(sockaddr[0]).split("%", 1)[0])
            effective = addr.ipv4_mapped if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped else addr
            if effective.is_unspecified:
                return True
            if isinstance(effective, ipaddress.IPv6Address):
                wildcard_v6 = True
            else:
                wildcard_v4 = True
            _darwin_probe_bind(family, sockaddr, socktype=socktype, proto=proto)
        if wildcard_v4:
            _darwin_probe_bind(socket.AF_INET, ("0.0.0.0", port))
        if wildcard_v6:
            _darwin_probe_bind(socket.AF_INET6, ("::", port, 0, 0), v6only=1)
    except (OSError, ValueError):
        return True
    return False


def has_live_listener(host: str, port: int) -> bool:
    """Blocking probe: True when something accepts connections on ``host:port``.

    Refused = nobody listens. On macOS, connecting to the machine's own tunnel IP (Tailscale/utun)
    can time out even when nothing is listening, so a connect timeout falls back to probing the
    Darwin PCB table directly; any other failure is treated as live so the caller stays exclusive."""
    try:
        with socket.create_connection((host, port), timeout=1.0, all_errors=True):
            return True
    except ConnectionRefusedError:
        return False
    except TimeoutError:
        return True if sys.platform != "darwin" else _darwin_has_bound_listener(host, port)
    except ExceptionGroup as group:
        if all(isinstance(err, ConnectionRefusedError) for err in group.exceptions):
            return False
        if sys.platform == "darwin" and all(
            isinstance(err, (ConnectionRefusedError, TimeoutError)) for err in group.exceptions
        ):
            return _darwin_has_bound_listener(host, port)
        return True
    except OSError:
        return True


async def start_tcp_site(runner: web.BaseRunner, host: Optional[str], port: int, *, log_tag: str) -> web.TCPSite:
    """Bind ``host:port`` on ``runner`` and return the started site; raises OSError when unavailable.

    SO_REUSEADDR: on macOS (BSD) two wildcard/specific sockets can silently split traffic while
    both report success → disable. On Linux it only permits rebinding past TIME_WAIT (a quick
    restart would otherwise fail to bind for ~60s) → keep the default.

    The macOS exclusive bind also refuses the port while a server-side TIME_WAIT socket lingers
    (2*MSL = 30s after the previous gateway closed a connection first — its shutdown, or any
    ``Connection: close`` request), so a ``/restart`` re-binding within seconds failed with
    EADDRINUSE although nobody was listening. Preventing the TIME_WAIT at close time (SO_LINGER 0)
    would reset in-flight senders and misses the per-request case, hence the bind-side retry: for an
    explicit host, ``has_live_listener`` proves the address is free (refused connect, or on macOS
    tunnel timeouts a clean exact+wildcard PCB bind probe; the kernel still rejects an exact
    duplicate even with SO_REUSEADDR), so one retry with reuse_address=True is safe. A wildcard host
    keeps the strict path: a foreign listener on a non-loopback interface could not be probed, so it
    must keep winning."""
    from aiohttp import web

    exclusive = sys.platform == "darwin"
    site = web.TCPSite(runner, host, port, reuse_address=False if exclusive else None)
    try:
        await site.start()
    except OSError as exc:
        if not exclusive or exc.errno != errno.EADDRINUSE or is_wildcard_host(host):
            raise
        if await asyncio.to_thread(has_live_listener, host, port):
            raise
        await site.stop()  # aiohttp registers a site before binding: drop the dead one from the runner
        logger.info("[%s] %s:%d busy without a live listener (TIME_WAIT from the previous gateway); "
                    "rebinding with SO_REUSEADDR", log_tag, host, port)
        site = web.TCPSite(runner, host, port, reuse_address=True)
        await site.start()
    return site
