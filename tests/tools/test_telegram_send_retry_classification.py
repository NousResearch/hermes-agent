"""The standalone Telegram send retries a chunk only when the failure is transient.

``_telegram_retry_delay`` used to look for a bare status digit anywhere in the exception text, so a
Markdown/HTML parse error that happened to quote ``502`` — or a byte offset that read like ``429`` —
bought two backoff sleeps plus two more identical attempts before the plain-text fallback could run
(#146922). The classification the platform adapter already owns decides now: PTB's ``BadRequest`` is
permanent (it subclasses ``NetworkError``) whatever its message says.

PTB is not installed in this environment and the adapter's classifier falls back to matching the PTB
error classes by name when it cannot import them, so these tests carry the class names PTB uses.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from plugins.platforms.telegram import standalone as senders


class BadRequest(Exception):
    """python-telegram-bot's ``BadRequest``: a Markdown/HTML parse failure raises this."""


class NetworkError(Exception):
    """python-telegram-bot's ``NetworkError``: 5xx and transport failures raise this."""

    retry_after: float | None = None


class TimedOut(NetworkError):
    """python-telegram-bot's ``TimedOut`` — a ``NetworkError`` subclass, as in PTB."""


_PARSE_FAILURE = (
    'Bad Request: can\'t parse entities: Unsupported start tag "b" at byte offset 502 '
    "(https://core.telegram.org/bots/api#formatting-options/429)"
)


def test_a_parse_error_quoting_a_status_digit_is_final():
    """The reported shape: digits in a parse error must not buy a retry (#146922)."""
    assert senders._telegram_retry_delay(BadRequest(_PARSE_FAILURE), 0) is None
    assert senders._telegram_retry_delay(BadRequest(_PARSE_FAILURE), 1) is None


def test_a_parse_error_quoting_flood_control_wording_is_final():
    assert senders._telegram_retry_delay(BadRequest("can't parse entities: too many requests"), 0) is None


@pytest.mark.parametrize("exc", [
    NetworkError("Bad Gateway"),
    NetworkError("502 Bad Gateway"),
    NetworkError("httpx.ConnectError: [Errno 111] Connection refused"),
])
def test_a_transient_transport_failure_still_backs_off(exc):
    assert senders._telegram_retry_delay(exc, 0) == 1.0
    assert senders._telegram_retry_delay(exc, 1) == 2.0


def test_a_raw_socket_error_is_not_retried():
    """It may have failed mid-write, where a resend would duplicate the message."""
    assert senders._telegram_retry_delay(ConnectionResetError("connection reset by peer"), 0) is None


def test_flood_control_still_honours_retry_after():
    exc = NetworkError("Too Many Requests: retry after 7")
    exc.retry_after = 7
    assert senders._telegram_retry_delay(exc, 0) == 7.0


def test_a_connect_timeout_backs_off_because_nothing_was_sent():
    """PTB re-raises httpx.ConnectTimeout as a bare TimedOut; the chained cause proves the
    request never left, so it is retried (#47229) while a read timeout stays final."""
    import httpx
    try:
        try:
            raise httpx.ConnectTimeout("connect timed out")
        except httpx.ConnectTimeout as cause:
            raise TimedOut("Timed out") from cause
    except TimedOut as exc:
        connect = exc
    assert senders._telegram_retry_delay(connect, 0) == 1.0
    assert senders._telegram_retry_delay(TimedOut("Pool timeout: All connections in the connection pool "
                                                  "are occupied. Request was *not* sent"), 1) == 2.0


def _chained(outer, cause):
    try:
        try:
            raise cause
        except Exception as inner:
            raise outer from inner
    except Exception as exc:
        return exc


def test_a_lost_reply_after_the_write_is_final_but_a_refused_connect_retries():
    """PTB wraps httpx transport errors in NetworkError: a read-side reset may follow a posted
    message (unknown -> never resent); a connect error proves nothing left (retried)."""
    import httpx
    reset = _chained(NetworkError("httpx.ReadError: connection reset by peer"),
                     httpx.ReadError("connection reset by peer"))
    assert senders._telegram_retry_delay(reset, 0) is None
    refused = _chained(NetworkError("httpx.ConnectError: refused"), httpx.ConnectError("refused"))
    assert senders._telegram_retry_delay(refused, 0) == 1.0


def test_a_proxy_connect_error_is_unsent_and_retries():
    """A failed HTTP CONNECT tunnel (httpx.ProxyError) never reaches Telegram, so it classifies
    as UNSENT (never_sent=True) and retries just like httpx.ConnectError."""
    import httpx
    from plugins.platforms.telegram import telegram_send_errors as send_errors

    proxy_err = _chained(
        NetworkError("httpx.ProxyError: 503 Service Unavailable"),
        httpx.ProxyError("503 Service Unavailable"),
    )
    assert send_errors.send_error_kind(proxy_err) == send_errors.UNSENT
    assert send_errors.may_have_delivered(proxy_err) is False
    result = send_errors.rich_failure_result(proxy_err, "proxy 503")
    assert result.retryable is True
    assert (result.raw_response or {}).get("never_sent") is True
    assert senders._telegram_retry_delay(proxy_err, 0) == 1.0

    # Text-only wrapped proxy error (without chained httpx.ProxyError instance) also classifies UNSENT.
    wrapped_only = NetworkError("httpx.ProxyError: 503 Service Unavailable")
    assert send_errors.send_error_kind(wrapped_only) == send_errors.UNSENT

    # Contrast: a fronting proxy's HTML "502 Proxy Error" body (e.g. Apache mod_proxy after
    # forwarding the POST to a self-hosted Bot API) must stay LOST and never be resent.
    apache_502 = _chained(
        NetworkError(
            "Bad Gateway (502). Parsing the server response "
            "b'<!DOCTYPE HTML><html><head><title>502 Proxy Error</title></head><body></body></html>' failed"
        ),
        ValueError("invalid json"),
    )
    assert send_errors.send_error_kind(apache_502) == send_errors.LOST
    assert send_errors.may_have_delivered(apache_502) is True
    assert (send_errors.rich_failure_result(apache_502, "apache 502").raw_response or {}).get("never_sent") is None
    assert senders._telegram_retry_delay(apache_502, 0) is None

    # Contrast: a read error after connect remains LOST and never sets never_sent.
    read_err = _chained(
        NetworkError("httpx.ReadError: connection reset by peer"),
        httpx.ReadError("connection reset by peer"),
    )
    assert send_errors.send_error_kind(read_err) == send_errors.LOST
    assert (send_errors.rich_failure_result(read_err, "read reset").raw_response or {}).get("never_sent") is None


def test_an_earlier_request_whose_fallback_is_running_is_not_this_errors_cause():
    """A request sent from an ``except`` block carries the handled error as implicit ``__context__`` (#175460): that makes
    neither a lost answer a request that never left (it would be sent again) nor Telegram's own 5xx a lost answer."""
    import httpx
    from plugins.platforms.telegram import telegram_send_errors as send_errors

    def while_handling(first, second):
        try:
            try:
                raise first
            except Exception:
                raise second
        except Exception as exc:
            return exc

    for never_left in (_chained(NetworkError("httpx.ProxyError: 503 Service Unavailable"), httpx.ProxyError("503 Service Unavailable")),
                       _chained(NetworkError("httpx.ConnectError: refused"), httpx.ConnectError("refused")),
                       _chained(TimedOut("Timed out"), httpx.ConnectTimeout("connect timed out")),
                       TimedOut("Pool timeout: All connections in the connection pool are occupied.")):
        lost = while_handling(never_left, _chained(NetworkError("httpx.ReadError: reset"), httpx.ReadError("reset")))
        assert send_errors.send_error_kind(lost) == send_errors.LOST
        assert (send_errors.rich_failure_result(lost, "reset").raw_response or {}).get("never_sent") is None
        assert senders._telegram_retry_delay(lost, 0) is None
        refused = while_handling(never_left, NetworkError("Bad Gateway"))
        assert send_errors.send_error_kind(refused) == send_errors.SERVER_ERROR


def test_a_timeout_is_never_retried():
    """A timeout may already have reached Telegram, so a retry would duplicate the message."""
    assert senders._telegram_retry_delay(TimedOut("Timed out"), 0) is None
    assert senders._telegram_retry_delay(NetworkError("Request timeout"), 0) is None


class _ParseFailingBot:
    """Bot whose rich-text send never parses; the plain send succeeds."""

    def __init__(self):
        self.modes = []

    async def send_message(self, **kwargs):
        self.modes.append(kwargs.get("parse_mode"))
        if kwargs.get("parse_mode") is not None:
            raise BadRequest(_PARSE_FAILURE)
        return "sent"


@pytest.mark.asyncio
async def test_the_plain_text_fallback_runs_without_burning_the_backoff(monkeypatch):
    """The user-visible half: one rich attempt, then plain text — no 1s+2s of sleeping in between."""
    sleeps = []

    async def _sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(senders, "asyncio", SimpleNamespace(sleep=_sleep))
    bot = _ParseFailingBot()
    assert await senders._telegram_send_text_chunk(bot, 42, "chunk", "MarkdownV2", False, {}) == "sent"
    assert bot.modes == ["MarkdownV2", None]
    assert sleeps == []
