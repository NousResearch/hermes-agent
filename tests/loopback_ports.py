"""Loopback ports for a server a test starts LATER (a child daemon, a fake upstream, a rebind).

Any port picked now and bound later must come from ``listen_port``: see its docstring.
"""
import random
import socket
from pathlib import Path

# One UDP socket per port handed out, held until this process ends: the claim other test processes see.
_CLAIMS: list[socket.socket] = []


def listen_port():
    """A free loopback port below the kernel's ephemeral range, for a daemon to bind later.

    A ``bind(('127.0.0.1', 0))`` pick sits in the ephemeral range, which every other test's
    ``bind(0)`` and every outbound connect's source port draw from; on a 32-worker CI runner one
    of them takes it before the daemon binds (or rebinds after a crash) -> EADDRINUSE.
    Ports below the range are only handed out by explicit binds like this one.

    The port is also claimed for the life of this process, by binding its UDP twin: free now is not
    enough, because the parallel test processes pick from the same few thousand ports and a daemon may
    bind its own a minute later. UDP and TCP ports are separate, so the claim never blocks the daemon.
    """
    try:
        low = int(Path('/proc/sys/net/ipv4/ip_local_port_range').read_text(encoding='ascii').split()[0])
    except (OSError, ValueError, IndexError):
        low = 49152  # macOS/Windows default ephemeral floor
    low = min(low, 32768)
    floor = max(1024, low - 12000)
    if floor >= low:  # e.g. a container's ``1024 65535``: no unprivileged port below the range, so
        with socket.socket() as sock:  # fall back to the kernel's pick (the pre-range behaviour)
            sock.bind(('127.0.0.1', 0))
            return sock.getsockname()[1]
    picker = random.SystemRandom()
    for _ in range(100):
        port = picker.randrange(floor, low)
        claim = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            claim.bind(('127.0.0.1', port))
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
        except OSError:
            claim.close()
            continue
        _CLAIMS.append(claim)
        return port
    raise RuntimeError('no free loopback port below the ephemeral range')
