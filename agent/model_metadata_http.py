"""Model probes share chat's TLS policy, with scoped redirect credentials, and can be switched off.

Inside :func:`offline` every resolver step marked :func:`offline_skip` is skipped rather than failed: no
request, so no failure cooldown, negative memo or warning is recorded. A reader with no turn to pay for a
probe (an idle session's status-bar meter) gets the resolver's answer from what is already known locally.
"""
from __future__ import annotations

import contextvars
import errno
import functools
import re
from contextlib import ExitStack, contextmanager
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

_LOCALHOST_HOST = re.compile(r"^(https?://)localhost(?=[:/]|$)")


def localhost_to_ipv4(url: str) -> str:
    """Keep the fast IPv4-first probe for the exact localhost host."""
    if not url or not isinstance(url, str):
        return url
    return _LOCALHOST_HOST.sub(r"\g<1>127.0.0.1", url, count=1)


def _connection_refused(exc: BaseException, attempted_url: str) -> bool:
    """Only retry a refused TCP connection, never TLS, HTTP or read errors."""
    import httpx

    if not isinstance(exc, httpx.ConnectError):
        return False
    # A refused redirect target is not a refusal at the loopback endpoint.
    try:
        failed, attempted = exc.request.url, httpx.URL(attempted_url)
    except RuntimeError:
        return False
    if (failed.scheme, failed.host, failed.port) != (attempted.scheme, attempted.host, attempted.port):
        return False
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, OSError) and (
            isinstance(current, ConnectionRefusedError)
            or current.errno in (errno.ECONNREFUSED, 10061)
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


class LocalhostProbe:
    """A bounded IPv4-first probe with an IPv6 fallback on connection refusal.

    The chosen family lasts only for this probe's sibling requests. Explicit
    IP literals, remote hosts, timeouts and HTTP responses never fall back.
    """

    def __init__(self, client=None):
        self._client = client
        self._ipv6 = False

    def url(self, url: str) -> str:
        return _LOCALHOST_HOST.sub(r"\g<1>[::1]", url, count=1) if self._ipv6 else localhost_to_ipv4(url)

    def request(self, call, url: str, **kwargs):
        import httpx

        target = self.url(url)
        try:
            return call(target, **kwargs)
        except httpx.ConnectError as exc:
            if self._ipv6 or not _LOCALHOST_HOST.match(url) or not _connection_refused(exc, target):
                raise
            response = call(_LOCALHOST_HOST.sub(r"\g<1>[::1]", url, count=1), **kwargs)
            self._ipv6 = True
            return response

    def get(self, url: str, **kwargs):
        assert self._client is not None
        return self.request(self._client.get, url, **kwargs)

    def post(self, url: str, **kwargs):
        assert self._client is not None
        return self.request(self._client.post, url, **kwargs)

    @contextmanager
    def stream(self, url: str, **kwargs):
        with ExitStack() as stack:
            yield self.request(lambda target: stack.enter_context(stream(target, **kwargs)), url)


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
    with httpx.Client(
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
