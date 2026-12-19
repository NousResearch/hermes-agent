"""Loopback pre-flight checks for local model runtimes.

The local runtime provider (``providers.runtime-local`` in profile config,
``http://localhost:3001/v1``) is a single shared Node service. Under concurrent
streaming load it can stop accepting TCP connections for a few seconds; the
symptom is ``httpcore.ConnectError: [Errno 61] Connection refused`` followed by
the stream retry budget being spent on attempts that cannot connect at all.

A TCP connect to the configured loopback port is cheap (~sub-millisecond on a
healthy host) and definitive when refused: nothing is listening on that port, so
the upcoming HTTP request cannot succeed either. When the port is refused we wait
briefly (an outage can last seconds, not minutes) and then raise
``LocalRuntimeUnreachable``, which the stream attempt loop does not retry — the
outer retry ladder and the provider fallback chain own the next attempt.

The check is scoped to the local runtime provider, so loopback endpoints used by
other transports (local proxies, test mocks) are left untouched.

TIMEOUT / OSError are inconclusive (firewall, overload, or a remote host that
refuses) and deliberately do NOT raise: the normal path still runs, so a
misconfigured URL cannot turn into a hard failure that skips fallbacks.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
import time
from enum import Enum
from typing import Callable
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

__all__ = [
    "LocalRuntimeUnreachable",
    "ProbeResult",
    "ensure_local_runtime_reachable",
    "is_local_runtime_provider",
    "is_loopback_endpoint",
    "probe_local_runtime",
    "wait_for_local_runtime",
]

_LOOPBACK_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})

# The pre-flight is scoped to the local runtime provider so that loopback
# endpoints used by other transports (local proxies, test mocks) are untouched.
_LOCAL_RUNTIME_PROVIDER_MARKERS = ("runtime-local", "freellmapi")


class ProbeResult(Enum):
    CONNECTED = "connected"
    REFUSED = "refused"
    TIMEOUT = "timeout"
    ERROR = "error"


class LocalRuntimeUnreachable(ConnectionError):
    """The loopback runtime refused connections after a bounded wait.

    Subclasses ConnectionError so the existing transient classification treats it
    as retryable/fallback-able; the stream attempt loop does not retry it because
    the pre-flight already waited and the next attempt would fail identically.
    """


def is_loopback_endpoint(base_url: object) -> bool:
    """True only for loopback HTTP(S) endpoints (localhost / 127.0.0.1 / ::1)."""
    if not isinstance(base_url, str) or not base_url:
        return False
    try:
        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https"):
            return False
        host = parsed.hostname or ""
        if not host:
            return False
        if host in _LOOPBACK_HOSTNAMES:
            return True
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        # Non-IP hostname that is not a known loopback name, or a malformed URL.
        return False


def is_local_runtime_provider(agent: object) -> bool:
    """True when the agent's provider is the local runtime (not a mock/cloud)."""
    provider = str(getattr(agent, "provider", "") or "").lower()
    return any(marker in provider for marker in _LOCAL_RUNTIME_PROVIDER_MARKERS)


def probe_local_runtime(base_url: str, *, timeout_s: float = 1.0) -> ProbeResult:
    """TCP-connect to the runtime's port. REFUSED is definitive (nothing listening);
    TIMEOUT/ERROR are inconclusive and never treated as 'down'."""
    if not isinstance(base_url, str) or not base_url:
        return ProbeResult.ERROR
    try:
        parsed = urlparse(base_url)
        host = parsed.hostname
        if host is None:
            return ProbeResult.ERROR
        port = parsed.port
        if port is None:
            port = 443 if parsed.scheme == "https" else 80
    except ValueError:
        return ProbeResult.ERROR
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return ProbeResult.CONNECTED
    except ConnectionRefusedError:
        return ProbeResult.REFUSED
    except TimeoutError:
        return ProbeResult.TIMEOUT
    except OSError:
        # DNS failure, unreachable network, etc. Inconclusive for a pre-flight.
        return ProbeResult.ERROR


def wait_for_local_runtime(
    base_url: str,
    *,
    attempts: int = 3,
    base_delay_s: float = 0.5,
    max_delay_s: float = 2.0,
    timeout_s: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> ProbeResult:
    """Probe up to ``attempts`` times with geometric backoff. Returns the last
    result; CONNECTED means the runtime accepted a connection.

    Worst-case added wait for the defaults is ``(attempts - 1) * max_delay_s``
    plus the final probe timeout, i.e. ~1.5s + 1s when the port is down.
    """
    attempts = max(1, int(attempts))
    result = ProbeResult.ERROR
    for attempt in range(1, attempts + 1):
        result = probe_local_runtime(base_url, timeout_s=timeout_s)
        if result is ProbeResult.CONNECTED:
            return result
        if attempt < attempts:
            sleep(min(base_delay_s * (2 ** (attempt - 1)), max_delay_s))
    return result


def ensure_local_runtime_reachable(
    agent: object,
    *,
    attempts: int = 3,
    base_delay_s: float = 0.5,
    max_delay_s: float = 2.0,
    timeout_s: float = 1.0,
) -> None:
    """Raise LocalRuntimeUnreachable when the local runtime provider is refusing
    connections.

    Scoped to the local runtime provider (``runtime-local`` / ``freellmapi``) on a
    loopback URL; no-op for every other provider, for non-loopback base URLs, and
    when the probe is inconclusive (TIMEOUT/ERROR) — inconclusive results must not
    suppress fallbacks. Only a definitive REFUSED (nothing listening) raises.
    """
    base_url = getattr(agent, "base_url", None)
    if (
        not isinstance(base_url, str)
        or not is_loopback_endpoint(base_url)
        or not is_local_runtime_provider(agent)
    ):
        return
    result = wait_for_local_runtime(
        base_url,
        attempts=attempts,
        base_delay_s=base_delay_s,
        max_delay_s=max_delay_s,
        timeout_s=timeout_s,
    )
    if result is ProbeResult.CONNECTED:
        return
    if result is not ProbeResult.REFUSED:
        # Inconclusive (timeout / OSError / malformed URL): the request may still
        # succeed, so proceed without a pre-flight rather than suppress fallbacks.
        logger.debug(
            "Local runtime pre-flight inconclusive (%s) for %s; proceeding without it.",
            result.value,
            base_url,
        )
        return
    raise LocalRuntimeUnreachable(
        f"Local runtime at {base_url} is not accepting connections ({result.value}). "
        f"Retried {attempts}x after up to {max(0, attempts - 1)} short waits; "
        f"the outer retry/fallback will try again in a moment."
    )