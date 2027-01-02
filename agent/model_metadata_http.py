"""Model probes share chat's TLS policy, with scoped redirect credentials, and can be switched off.

Inside :func:`offline` every resolver step marked :func:`offline_skip` is skipped rather than failed: no
request, so no failure cooldown, negative memo or warning is recorded. A reader with no turn to pay for a
probe (an idle session's status-bar meter) gets the resolver's answer from what is already known locally.
"""
from __future__ import annotations

import contextvars
import functools
import time
from contextlib import contextmanager
from typing import Optional

# None outside offline(); inside it, the config dict the resolution reads (None = the ambient profile's).
_OFFLINE: contextvars.ContextVar[Optional[tuple]] = contextvars.ContextVar("model_metadata_offline", default=None)


@contextmanager
def offline(config: Optional[dict] = None):
    """Resolve without the network, credentials or cache writes for the duration of the block (this
    context only), reading *config* (a session's own, e.g. a frozen worker's) for its config-only steps."""
    token = _OFFLINE.set((config,))
    try:
        yield
    finally:
        _OFFLINE.reset(token)


def is_offline() -> bool:
    return _OFFLINE.get() is not None


def offline_config() -> Optional[dict]:
    """The config an :func:`offline` block bound, else None (read the ambient profile's)."""
    bound = _OFFLINE.get()
    return bound[0] if bound is not None else None


def offline_skip(answer=None):
    """Mark a resolver step that reaches the network: inside :func:`offline` it answers
    ``answer(*args, **kwargs)`` (None when no *answer*) instead of running."""
    def mark(step):
        @functools.wraps(step)
        def gated(*args, **kwargs):
            if _OFFLINE.get() is not None:
                return answer(*args, **kwargs) if answer is not None else None
            return step(*args, **kwargs)
        return gated
    return mark

# Wall-clock cap on one probe (headers + whole body), on top of the per-op httpx timeouts.
TOTAL_DEADLINE_S = 15.0


def resolve_verify(base_url: str = ""):
    from agent.ssl_verify import resolve_httpx_verify

    settings = {}
    if base_url:
        try:
            from hermes_cli.config import get_custom_provider_tls_settings

            settings = get_custom_provider_tls_settings(base_url)
        except Exception:
            pass  # Metadata remains optional when config discovery fails.
    return resolve_httpx_verify(
        ca_bundle=settings.get("ssl_ca_cert"),
        ssl_verify=settings.get("ssl_verify"),
        base_url=base_url,
    )


def probe_client(url: str, *, verify=None, **kwargs):
    """Pick the loopback address at TCP connect, leaving Host, TLS and redirect origins intact."""
    import httpx

    if verify is None:
        verify = resolve_verify(url)
    if httpx.URL(url).raw_host != b"localhost":
        return httpx.Client(verify=verify, **kwargs)

    import httpcore

    class LocalhostBackend(httpcore.SyncBackend):
        def __init__(self):
            self.connected: dict[int, str] = {}

        def connect_tcp(self, host, port, timeout=None, **options):
            if host != "localhost":  # a redirect
                return super().connect_tcp(host, port, timeout=timeout, **options)
            # A server can close after each response. Keep sibling requests on the same
            # listener for this client only, even if the first response was a rejection.
            if port in self.connected:
                return super().connect_tcp(self.connected[port], port, timeout=timeout, **options)
            # Windows can spend the entire timeout on a refused loopback connect. Give IPv4
            # the first 250 ms at most, reserving the rest of this same deadline for ::1.
            budget = TOTAL_DEADLINE_S if timeout is None else timeout
            deadline = time.monotonic() + budget
            address = "127.0.0.1"
            try:
                stream = super().connect_tcp(address, port, timeout=min(0.25, budget / 2), **options)
            except (httpcore.ConnectError, httpcore.ConnectTimeout):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise httpcore.ConnectTimeout("localhost connect timed out")
                address = "::1"
                stream = super().connect_tcp(address, port, timeout=remaining, **options)
            self.connected[port] = address
            return stream

    # Only localhost goes direct. Redirects keep httpx's normal proxy selection.
    # As in process_bootstrap, replace only the direct HTTP transport's TCP backend.
    client = httpx.Client(verify=verify, mounts={"all://localhost": None}, **kwargs)
    pool = getattr(getattr(client, "_transport", None), "_pool", None)
    if pool is not None and isinstance(getattr(pool, "_network_backend", None), httpcore.SyncBackend):
        pool._network_backend = LocalhostBackend()
    return client


@contextmanager
def stream(url: str, *, headers=None, params=None, timeout=10.0, verify=None):
    import httpx
    from agent.deadline import DeadlineExpired, run_bounded_sync
    from hermes_cli.urllib_security import url_origin

    origin = url_origin(url)
    private_headers = {name.lower() for name in headers or {} if name.lower() not in {"accept", "user-agent"}}
    private_headers.update({"authorization", "cookie", "proxy-authorization"})

    def hop_origin(hop_url):
        # httpx's own form (punycode host, trailing dot kept, default port folded): ``h.`` skips the
        # resolver search list and NO_PROXY, so it is another recipient than ``h``.
        return hop_url.scheme, hop_url.raw_host, hop_url.port

    first_origin = hop_origin(httpx.URL(url))

    def scope_credentials(request):
        if hop_origin(request.url) != first_origin:
            for name in private_headers:
                request.headers.pop(name, None)

    if isinstance(timeout, tuple):
        connect, read = timeout
        timeout = httpx.Timeout(read, connect=connect)
    with probe_client(
        url,
        verify=resolve_verify() if verify is None else verify,
        timeout=timeout,
        follow_redirects=True,
        event_hooks={"request": [scope_credentials]},
    ) as client:
        def fetch():
            response = client.send(client.build_request("GET", url, headers=headers, params=params), stream=True)
            if response.is_success:  # a rejection closes on its headers, never waits for a body
                response.read()
            return response

        # Probes run inside requests (session.create resolves the context window through them), and
        # httpx timeouts bound each socket op, not the exchange: a body trickling in under the read
        # timeout, or a hung DNS lookup, would hold the caller for as long as it lasts. Leaving the
        # client block on expiry closes the pool under the abandoned worker.
        bounded = run_bounded_sync(fetch, TOTAL_DEADLINE_S, label=f"model metadata {origin}")
        if bounded.timed_out:
            raise DeadlineExpired(f"model metadata {origin}", TOTAL_DEADLINE_S)
        try:
            yield bounded.value
        finally:
            bounded.value.close()

def get(url: str, *, headers=None, params=None, timeout=10.0, verify=None):
    with stream(url, headers=headers, params=params, timeout=timeout, verify=verify) as response:
        return response
