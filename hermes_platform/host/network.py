"""Uncached IPv4 route and interface facts for the control host.

Nothing here is cached: a laptop changes networks while a process runs, and each caller
(Web Access address selection, the dashboard's reachability check) asks once per action.
"""

from __future__ import annotations

import re
import socket
import subprocess
import sys


def primary_ipv4_address() -> str | None:
    """Ask the kernel for a route's source address without sending a packet."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            return probe.getsockname()[0]
    except OSError:
        return None


def default_route_interface() -> str | None:
    """The interface that carries the IPv4 default route, when the OS reports one.

    The route probe answers which interface the kernel *would* use for one destination;
    a TUN-mode VPN or proxy answers with its own tunnel, while the default route still
    names the interface other machines on this network reach.
    """
    if sys.platform == "darwin":
        try:
            done = subprocess.run(
                ["route", "-n", "get", "default"],
                capture_output=True, text=True, timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        match = re.search(r"^\s*interface:\s*(\S+)", done.stdout, re.MULTILINE)
        return match.group(1) if match else None
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/net/route", encoding="ascii") as table:
                next(table, None)
                for line in table:
                    fields = line.split()
                    if len(fields) > 7 and fields[1] == "00000000" and fields[7] == "00000000":
                        return fields[0]
        except OSError:
            return None
    return None


def interface_ipv4_addresses(interface: str | None = None) -> frozenset[str]:
    """IPv4 addresses assigned to interfaces that are up (one interface when *interface* is named)."""
    import psutil

    active = {name for name, status in psutil.net_if_stats().items() if status.isup}
    if interface is not None:
        active &= {interface}
    return frozenset(
        address.address
        for name, addresses in psutil.net_if_addrs().items()
        if name in active
        for address in addresses
        if address.family == socket.AF_INET
    )
