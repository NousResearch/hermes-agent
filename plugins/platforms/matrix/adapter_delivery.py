"""HTTP session setup and tracking for replay-safe Matrix sends."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar

from gateway.platforms._shared import request_never_left
from gateway.platforms.base import gateway_trust_env, safe_proxy_url_for_log

logger = logging.getLogger("gateway.platforms.matrix")


class _SendAttempt:
    headers_started = False

    def never_sent(self, exc: BaseException) -> bool:
        return not self.headers_started and request_never_left(exc)


_active_send: ContextVar[_SendAttempt | None] = ContextVar("matrix_active_send", default=None)


@contextmanager
def track_matrix_send():
    attempt = _SendAttempt()
    token = _active_send.set(attempt)
    try:
        yield attempt
    finally:
        _active_send.reset(token)


def matrix_send_trace():
    import aiohttp

    async def mark_headers_started(_session, _context, _params):
        attempt = _active_send.get()
        if attempt is not None:
            attempt.headers_started = True

    # aiohttp can retry a PUT after losing its response. A final connection error
    # must not erase the earlier attempt, since cron replay gets a new transaction ID.
    trace = aiohttp.TraceConfig()
    trace.on_request_headers_sent.append(mark_headers_started)
    return trace


def _create_matrix_session(proxy_url: str | None):
    """ClientSession whose proxy applies to *all* requests: mautrix's ``HTTPAPI._send()`` never
    forwards per-request ``proxy=``, so it must be session-level (``proxy=`` for HTTP(S),
    ``ProxyConnector`` for SOCKS); with no proxy, ``trust_env`` honours HTTP(S)_PROXY."""
    import aiohttp
    trace_configs = [matrix_send_trace()]
    if not proxy_url:
        return aiohttp.ClientSession(trust_env=gateway_trust_env(), trace_configs=trace_configs)
    if proxy_url.split("://")[0].lower().startswith("socks"):
        try:
            from aiohttp_socks import ProxyConnector
            return aiohttp.ClientSession(
                connector=ProxyConnector.from_url(proxy_url, rdns=True), trace_configs=trace_configs)
        except ImportError:
            logger.warning(
                "aiohttp_socks not installed — SOCKS proxy %s ignored. Run: pip install aiohttp-socks", safe_proxy_url_for_log(proxy_url))
            return aiohttp.ClientSession(trust_env=gateway_trust_env(), trace_configs=trace_configs)
    return aiohttp.ClientSession(proxy=proxy_url, trace_configs=trace_configs)
