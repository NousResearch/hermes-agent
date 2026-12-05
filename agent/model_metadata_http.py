"""Model probes share chat's TLS policy, with scoped redirect credentials, and can be switched off.

Inside :func:`offline` every resolver step marked :func:`offline_skip` is skipped rather than failed: no
request, so no failure cooldown, negative memo or warning is recorded. A reader with no turn to pay for a
probe (an idle session's status-bar meter) gets the resolver's answer from what is already known locally.
"""
from __future__ import annotations

import contextvars
import functools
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


_CLIENT_MODULE = None


def client_module():
    """The HTTP client module used to build probes.

    ``httpx`` is installed only on Python >= 3.14 — pyproject.toml pins
    ``httpx[socks]==0.28.1; python_version >= '3.14'`` — while Hermes
    supports 3.11-3.14 (``requires-python = ">=3.11,<3.15"``). A bare
    ``import httpx`` therefore raises ModuleNotFoundError on three of the
    four supported interpreters, which turned EVERY model-metadata probe
    into a failure and emitted a WARNING per estimate. Upstream saw the
    same class of failure with bundled plugins (issues #134220, #135068,
    #135443, #134127).

    ``httpx2`` is the drop-in successor the MCP SDK moved to, and it has
    the same API for everything this module uses: ``Timeout``, ``Client``,
    Client's ``verify`` / ``timeout`` / ``follow_redirects`` /
    ``event_hooks`` arguments, ``send(stream=)`` and ``build_request``.
    The resolution order matches ``tools/mcp_tool.py``: prefer ``httpx2``,
    fall back to ``httpx``.
    """
    global _CLIENT_MODULE
    if _CLIENT_MODULE is not None:
        return _CLIENT_MODULE

    import importlib

    for name in ("httpx2", "httpx"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        _CLIENT_MODULE = module
        return module

    raise ImportError(
        "No HTTP client available for model metadata probes: install "
        "'httpx2' (recommended) or 'httpx' (Python >= 3.14 only)."
    )


@contextmanager
def stream(url: str, *, headers=None, params=None, timeout=10.0, verify=None):
    httpx = client_module()
    from agent.deadline import DeadlineExpired, run_bounded_sync
    from hermes_cli.urllib_security import url_origin

    origin = url_origin(url)
    private_headers = {name.lower() for name in headers or {} if name.lower() not in {"accept", "user-agent"}}
    private_headers.update({"authorization", "cookie", "proxy-authorization"})

    def scope_credentials(request):
        if url_origin(str(request.url)) != origin:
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
