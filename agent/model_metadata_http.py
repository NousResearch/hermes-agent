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


_THROWAWAY: contextvars.ContextVar[bool] = contextvars.ContextVar("model_metadata_throwaway", default=False)


@contextmanager
def throwaway():
    """For a reader that drops the window after one use: a question that just went unanswered is not asked
    again. A lookup whose answer a chat keeps must stay outside, or it would keep the default for good."""
    token = _THROWAWAY.set(True)
    try:
        yield
    finally:
        _THROWAWAY.reset(token)


def is_throwaway() -> bool:
    return _THROWAWAY.get()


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


def _bounded_probe(fetch, url: str):
    # Context discovery runs during session creation. A socket timeout bounds each read,
    # so a trickling response can still delay the first turn indefinitely. The caller
    # owns the client and closes its pool on expiry, including under the abandoned worker.
    from agent.deadline import DeadlineExpired, run_bounded_sync
    from hermes_cli.urllib_security import url_origin

    label = f"model metadata {url_origin(url)}"
    bounded = run_bounded_sync(fetch, TOTAL_DEADLINE_S, label=label)
    if bounded.timed_out:
        raise DeadlineExpired(label, TOTAL_DEADLINE_S)
    return bounded.value


@contextmanager
def stream(url: str, *, headers=None, params=None, timeout=10.0, verify=None):
    import httpx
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

        response = _bounded_probe(fetch, url)
        try:
            yield response
        finally:
            response.close()


def post_json(url: str, body: dict, *, headers, timeout, verify):
    """Ollama metadata probe. Do not follow redirects or download a rejected probe's body."""
    import httpx

    with httpx.Client(timeout=timeout, headers=headers, verify=verify,
                      event_hooks={"response": [httpx.Response.raise_for_status]}) as client:
        return _bounded_probe(lambda: client.post(url, json=body), url)


def get(url: str, *, headers=None, params=None, timeout=10.0, verify=None):
    with stream(url, headers=headers, params=params, timeout=timeout, verify=verify) as response:
        return response
