"""Tests for structured send-error classification (SendResult.error_kind).

Covers the platform-neutral ``classify_send_error`` vocabulary in
``gateway/platforms/base.py`` and its wiring into the Telegram adapter's
``send()`` failure path, so consumers can branch on a typed category instead
of substring-matching the raw provider message.
"""

import pytest

from gateway.platforms.base import (
    SEND_ERROR_KINDS,
    BasePlatformAdapter,
    SendResult,
    classify_send_error,
)


class _FakeBadRequest(Exception):
    """Stand-in for a provider BadRequest carrying a message string."""


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Message_too_long", "too_long"),
        ("Bad Request: message is too long", "too_long"),
        ("Bad Request: can't parse entities: unsupported start tag", "bad_format"),
        ("Bad Request: can't find end of the entity", "bad_format"),
        ("Forbidden: bot was blocked by the user", "forbidden"),
        ("Forbidden: user is deactivated", "forbidden"),
        ("Bad Request: not enough rights to send text messages", "forbidden"),
        ("Bad Request: chat not found", "not_found"),
        ("Bad Request: message to edit not found", "not_found"),
        ("Too Many Requests: retry after 12", "rate_limited"),
        ("Flood control exceeded", "rate_limited"),
        ("ConnectError: connection refused", "transient"),
        ("ConnectTimeout", "transient"),
        ("503 Service Unavailable", "transient"),
        ("Error: HTTP status code: 503. Service Unavailable.", "transient"),
        ("HTTP 503", "transient"),
        ("service unavailable", "transient"),
        ("503", "transient"),
        ("Retry after 17, upstream 503", "rate_limited"),
        ("some entirely novel provider message", "unknown"),
        ("", "unknown"),
    ],
)
def test_classify_send_error_text(text, expected):
    assert classify_send_error(None, text) == expected


def test_service_unavailable_classifies_transient_without_authorizing_replay():
    """#177044: a plain 503 classifies as transient (failure semantics / metrics), but the
    inline-retry gate stays closed — an upstream 503 can arrive after the request was already
    accepted, so classification alone must not authorize replay of an ambiguous write."""
    text = "503 Service Unavailable"
    assert classify_send_error(None, text) == "transient"
    # _is_retryable_error reads _RETRYABLE_ERROR_PATTERNS directly, not the classifier table;
    # it must keep returning False for a 503 or _send_with_retry would re-send the write.
    assert BasePlatformAdapter._is_retryable_error(text) is False
    # Rate-limit semantics are untouched: 429 still claims its own row, 503 is not a rate limit.
    assert classify_send_error(None, "429 Too Many Requests") == "rate_limited"


def test_telegram_send_failure_populates_error_kind():
    """Telegram send() failures carry a typed error_kind alongside error."""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from gateway.config import PlatformConfig
    from plugins.platforms.telegram.adapter import TelegramAdapter

    cfg = PlatformConfig(enabled=True, token="fake-token", extra={})
    adapter = TelegramAdapter(cfg)

    # Minimal bot whose send_message raises a parse/entity rejection.
    bot = MagicMock()
    bot.send_message = AsyncMock(
        side_effect=Exception("Bad Request: can't parse entities: bad tag")
    )
    bot.send_chat_action = AsyncMock()
    # Force the legacy (non-rich) path and a connected bot.
    adapter._bot = bot
    adapter._rich_messages_enabled = False

    result = asyncio.run(adapter.send("123", "<b>broken"))
    assert result.success is False
    assert result.error_kind in SEND_ERROR_KINDS
