"""Probe the API listener before starting a replacement gateway."""

import ipaddress
import socket
import sys
import time

from agent.deadline import poll_until


def _windows_local_targets(host: str, port: int) -> tuple[str, ...]:
    """Resolve localhost once so one slow address cannot hide a live sibling."""
    if host.lower().rstrip(".") == "localhost":
        try:
            records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError:
            return ()
        return tuple(dict.fromkeys(str(record[4][0]) for record in records))
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return ()
    if ip.is_unspecified:
        # Wildcards are bind addresses. Connect to the corresponding local family.
        return ("127.0.0.1",) if ip.version == 4 else ("::1",)
    return (host,) if ip.is_loopback else ()


def wait_for_tcp_port_free(host: str, port: int, *, timeout: float = 10.0) -> bool:
    """Wait for the old listener to release its port before replacing it.

    A closed Windows loopback port can take about two seconds to return
    WSAECONNREFUSED. A genuine timeout can mean a full accept queue.
    """
    deadline = time.monotonic() + timeout
    local = _windows_local_targets(host, port) if sys.platform == "win32" else ()

    def port_free() -> bool:
        for index, target in enumerate(local or (host,)):
            # create_connection applies the timeout per address. Probe numeric
            # localhost results separately against the same remaining budget.
            remaining = deadline - time.monotonic()
            if index and remaining <= 0:
                return False
            wait = min(3.0, max(0.2, remaining)) if local else 0.2
            try:
                with socket.create_connection((target, port), timeout=wait):
                    return False
            except ConnectionRefusedError:
                continue
            except TimeoutError:
                return False
            except OSError:
                # Preserve the bind retry for unresolvable or unreachable hosts.
                continue
        return True

    return poll_until(port_free, timeout, 0.1)
