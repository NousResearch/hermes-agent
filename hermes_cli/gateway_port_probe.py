"""Wait for the api_server's TCP listener to release its port before a restart rebinds it."""

from __future__ import annotations

import socket

from agent.deadline import poll_until


def wait_for_tcp_port_free(host: str, port: int, *, timeout: float = 10.0) -> bool:
    """Wait until nothing accepts TCP connections on host:port.

    PID exit is not enough on macOS: api_server disables SO_REUSEADDR, so a restart that wins
    the race logs EADDRINUSE and keeps running with no API. Connection-refused means the
    listener is gone; a timed-out connect is either a live listener with a slow accept queue
    or (on some Windows loopback stacks) a port whose listener already closed, so it is
    verified with a bind before treating the port as occupied.
    """

    def _timeout_means_free() -> bool:
        """Binding every resolved address mirrors what the replacement api_server does next.

        Every address must bind: ``getaddrinfo("localhost", ...)`` can list ``::1`` before
        ``127.0.0.1``, and a bind on the first succeeding while the real listener holds the
        other would declare a busy port free.
        """
        try:
            addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            if not addresses:
                raise OSError("No resolved listener addresses")
            for family, socktype, proto, _, address in addresses:
                with socket.socket(family, socktype, proto) as probe:
                    exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
                    if exclusive is not None:
                        probe.setsockopt(socket.SOL_SOCKET, exclusive, 1)
                    probe.bind(address)
        except OSError:
            return False  # the listener is still holding the port, or the probe cannot bind yet
        return True

    def _port_free() -> bool:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return False
        except ConnectionRefusedError:
            return True
        except TimeoutError:
            return _timeout_means_free()
        except OSError:
            return True  # unresolvable/unreachable address: nothing to wait for; the bind retry covers it

    return poll_until(_port_free, timeout, 0.1)
