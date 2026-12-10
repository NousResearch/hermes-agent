"""Local-endpoint classification: literals, local DNS names, and hostnames that resolve into the LAN.

``is_local_endpoint`` lives here instead of ``agent/model_metadata.py`` so this classification can grow
without pushing that module past its file-size ratchet. Callers keep importing it from
``agent.model_metadata``, which re-exports it.
"""

import ipaddress
import socket
import threading
import time
from typing import Any

_TAILSCALE_CGNAT = ipaddress.IPv4Network("100.64.0.0/10")
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "0.0.0.0")
# Docker / Podman / Lima DNS names that resolve to the host machine
_CONTAINER_LOCAL_SUFFIXES = (".docker.internal", ".containers.internal", ".lima.internal")
# A dotted hostname that resolves into a private range is the user's own LAN server: a homelab DNS
# name (`newapi.home.example`) is exactly as local as the address it answers with. This check runs on
# every request's timeout and prompt-cache paths, so an answer is remembered for `_DNS_LOCAL_TTL_S`,
# and the lookup itself is bounded by `_DNS_LOOKUP_TIMEOUT_S` on a worker thread: a wedged resolver
# must not stall a turn, and anything short of an answer (NXDOMAIN, no address, timeout) is not local.
_DNS_LOCAL_TTL_S = 600.0
_DNS_LOOKUP_TIMEOUT_S = 1.0
_DNS_LOCAL_ANSWERS_MAX = 512
_dns_local_answers: dict[str, Any] = {}
_dns_local_lock = threading.Lock()


def _address_is_local(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Private, loopback, link-local or Tailscale CGNAT: the same reading an address literal gets."""
    return bool(addr.is_private or addr.is_loopback or addr.is_link_local
                or (isinstance(addr, ipaddress.IPv4Address) and addr in _TAILSCALE_CGNAT))


def _resolved_addresses(host: str) -> list[str] | None:
    """Every address ``host`` answers with, or None when the resolver did not answer in time."""
    from agent.memory_provider import spawn_context_thread  # deferred: keeps this module import-light

    result: dict[str, Any] = {}

    def _lookup() -> None:
        try:
            result["infos"] = socket.getaddrinfo(host, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
        except OSError as exc:
            result["error"] = exc

    worker = spawn_context_thread(_lookup, name="hermes-local-endpoint-dns")
    worker.start()
    worker.join(_DNS_LOOKUP_TIMEOUT_S)
    if worker.is_alive():
        return None
    return [info[4][0] for info in result.get("infos") or ()]


def _hostname_resolves_local(host: str) -> bool:
    """True when EVERY address ``host`` resolves to is private, loopback, link-local or CGNAT.

    A name that also answers with a public address (a split-horizon view) is not local: the endpoint
    is reachable over the internet, and only an address that is always private earns the local
    treatment. A name that does not resolve, or a lookup that outlives `_DNS_LOOKUP_TIMEOUT_S`, is
    not local either — and is not remembered as an answer, so it is asked again next time.
    """
    now = time.monotonic()
    with _dns_local_lock:
        cached = _dns_local_answers.get(host)
        if cached is not None and cached[0] > now:
            return cached[1]
    addresses = _resolved_addresses(host)
    if addresses is None:
        return False
    answer = False
    if addresses:
        try:
            answer = all(_address_is_local(ipaddress.ip_address(addr.split("%", 1)[0])) for addr in addresses)
        except ValueError:
            answer = False
    with _dns_local_lock:
        if len(_dns_local_answers) >= _DNS_LOCAL_ANSWERS_MAX:
            _dns_local_answers.pop(next(iter(_dns_local_answers)), None)
        _dns_local_answers[host] = (now + _DNS_LOCAL_TTL_S, answer)
    return answer


def is_local_endpoint(base_url: str) -> bool:
    """True for loopback, container-internal DNS, unqualified hosts, RFC-1918,
    link-local and Tailscale CGNAT (so a trusted Ollama box over Tailscale gets
    the same timeout auto-bumps as localhost), and for a hostname that resolves
    into one of those ranges."""
    from agent.model_metadata import _parse_base_url  # deferred: model_metadata re-exports this module

    try:
        parsed = _parse_base_url(base_url)
        host = parsed.hostname or "" if parsed is not None else None
    except Exception:
        return False
    if host is None:
        return False
    # Unqualified hostnames (no dots) are local by definition — Docker Compose service names, /etc/hosts
    # entries, mDNS — as is `*.local` (RFC 6762 mDNS, LAN-only). IPv6 literals have no dots either, so
    # they are excluded here and classified by scope below (a global address is not local).
    if host in _LOCAL_HOSTS or host.endswith(_CONTAINER_LOCAL_SUFFIXES) or host.endswith(".local") or (host and "." not in host and ":" not in host):
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        # Not a literal: a dotted name is local when every address it answers with is. A homelab DNS
        # name (`newapi.home.example`) points at the LAN, and only the lookup knows that.
        if _hostname_resolves_local(host):
            return True
    else:
        if _address_is_local(addr):
            return True
    # Dotted quad that ipaddress rejected but still looks like a private range
    # (e.g. 172.26.x.x for WSL) or Tailscale CGNAT (100.64.x.x–100.127.x.x).
    parts = host.split(".")
    if len(parts) != 4:
        return False
    try:
        first, second = int(parts[0]), int(parts[1])
    except ValueError:
        return False
    return first == 10 or (first == 172 and 16 <= second <= 31) or (first == 192 and second == 168) or (first == 100 and 64 <= second <= 127)
