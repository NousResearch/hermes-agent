"""Model probes share chat's TLS policy, with scoped redirect credentials, and can be switched off.

Inside :func:`offline` every resolver step marked :func:`offline_skip` is skipped rather than failed: no
request, so no failure cooldown, negative memo or warning is recorded. A reader with no turn to pay for a
probe (an idle session's status-bar meter) gets the resolver's answer from what is already known locally.
"""
from __future__ import annotations

import contextvars
import functools
import logging
import threading
from contextlib import contextmanager
from typing import Optional

logger = logging.getLogger(__name__)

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
    # NOT a ``with`` block: the client may outlive this frame (see the timeout branch below).
    client = httpx.Client(
        verify=resolve_verify() if verify is None else verify,
        timeout=timeout,
        follow_redirects=True,
        event_hooks={"request": [scope_credentials]},
    )
    worker_done = threading.Event()
    # Set once the caller has given up on the probe (deadline or caller interruption): the
    # worker then closes the pool itself, from the thread that owns the connections.
    abandoned = threading.Event()
    close_lock = threading.Lock()
    closed = []

    def close_client():
        """Close the pool at most once, from a thread allowed to: the worker has finished."""
        with close_lock:
            if closed:
                return
            closed.append(True)
        try:
            client.close()
        except Exception:
            logger.debug("model metadata probe: client close failed", exc_info=True)

    def fetch():
        response = None
        try:
            response = client.send(client.build_request("GET", url, headers=headers, params=params), stream=True)
            if response.is_success:  # a rejection closes on its headers, never waits for a body
                response.read()
            return response
        finally:
            cleanup = abandoned.is_set()
            if cleanup:
                # This is the thread that owns the connections, so closing here is FD-safe; a
                # response the caller will never see is released before the pool goes.
                if response is not None:
                    try:
                        response.close()
                    except Exception:
                        logger.debug("model metadata probe: abandoned response close failed", exc_info=True)
                close_client()
            # Set only after this worker's own cleanup: a caller that sees worker_done may close
            # the pool, so that flag must not become visible while we still touch the response.
            worker_done.set()
            if not cleanup and abandoned.is_set():
                # The caller gave up after our check but before worker_done was visible; it saw
                # worker_done unset and relies on us. Our I/O is over, so closing here is safe.
                close_client()

    def release():
        """Release the client without ever closing fds an in-flight worker still owns.

        FD-ownership contract (#29507 / #67142 / #70773): closing a pool from a thread that
        does not own its connections releases raw TLS fds while the worker's OpenSSL BIO still
        caches those integers; the kernel recycles one into the next open() in the process (an
        auth store temp file, a SessionDB handle) and the worker's next TLS write lands in that
        file. Once the worker has finished, close() is safe from any thread; while it runs, only
        shutdown() the sockets here (FD-safe from any thread) and let the worker's own finally
        close the client when it unwinds (see ``abandoned``).
        """
        if worker_done.is_set():
            close_client()
            return
        try:
            from agent.agent_runtime_helpers import force_close_tcp_sockets

            force_close_tcp_sockets(client)
        except Exception:
            logger.debug("model metadata probe: socket shutdown failed", exc_info=True)
        abandoned.set()
        if worker_done.is_set():
            # The worker finished in the gap between the check above and the flag: its finally
            # had already passed the flag check, so nothing is in flight and closing here is safe.
            close_client()

    # Probes run inside requests (session.create resolves the context window through them), and
    # httpx timeouts bound each socket op, not the exchange: a body trickling in under the read
    # timeout, or a hung DNS lookup, would hold the caller for as long as it lasts.
    try:
        bounded = run_bounded_sync(fetch, TOTAL_DEADLINE_S, label=f"model metadata {origin}")
    except BaseException:
        # A worker exception re-raises only after that worker finished, but a caller-side
        # interruption (SIGINT, cancellation) leaves it in flight -- so release the client the
        # same way the deadline branch does, never close() fds a live worker still owns.
        release()
        raise
    if bounded.timed_out:
        release()
        raise DeadlineExpired(f"model metadata {origin}", TOTAL_DEADLINE_S)
    try:
        yield bounded.value
    finally:
        try:
            bounded.value.close()
        finally:
            close_client()

def get(url: str, *, headers=None, params=None, timeout=10.0, verify=None):
    with stream(url, headers=headers, params=params, timeout=timeout, verify=verify) as response:
        return response
