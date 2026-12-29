"""Telegram edits: a deleted target is terminal and network errors never trigger the plain-text retry."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram.error import BadRequest, NetworkError, RetryAfter

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter


def adapter_with_edit(*errors):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="1:fixture"))
    adapter._bot = SimpleNamespace(
        edit_message_text=AsyncMock(side_effect=[*errors, None]),
        send_message=AsyncMock(),
    )
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("wording", ["Message to edit not found", "Message can't be edited"])
async def test_missing_edit_target_is_terminal_without_plain_retry(wording):
    adapter = adapter_with_edit(BadRequest(wording))
    result = await adapter.edit_message("123", "456", "Partial", finalize=False)
    assert (result.success, result.error_kind, adapter._bot.edit_message_text.await_count) == (False, "not_found", 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("wording", ["Connection error", "Gateway Timeout (504)"])
async def test_network_edit_failure_remains_retryable_without_plain_retry(wording):
    adapter = adapter_with_edit(NetworkError(wording))
    result = await adapter.edit_message("123", "456", "Partial", finalize=False)
    assert (result.success, result.retryable, adapter._bot.edit_message_text.await_count) == (False, True, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("overflow", [False, True], ids=["after-flood-wait", "oversized-final"])
@pytest.mark.parametrize("retryable", [False, True], ids=["dead-target", "network-504"])
async def test_edit_failure_classification_on_alternate_paths(monkeypatch, overflow, retryable):
    error = NetworkError("Gateway Timeout (504)") if retryable else BadRequest("Message can't be edited")
    if overflow:
        adapter = adapter_with_edit(error)
        content = "word " * 1000
    else:
        sleep = AsyncMock()
        monkeypatch.setattr("plugins.platforms.telegram.adapter.asyncio.sleep", sleep)
        adapter = adapter_with_edit(RetryAfter(1), error)
        content = "Partial"

    result = await adapter.edit_message("123", "456", content, finalize=overflow)

    assert not result.success
    assert result.retryable is retryable
    if not retryable:
        assert result.error_kind == "not_found"
    assert adapter._bot.edit_message_text.await_count == (1 if overflow else 2)
    adapter._bot.send_message.assert_not_awaited()
    if not overflow:
        sleep.assert_awaited_once_with(1)


@pytest.mark.asyncio
async def test_parse_error_edits_once_more_as_plain_text():
    adapter = adapter_with_edit(BadRequest("Can't parse entities"))
    result = await adapter.edit_message("123", "456", "Partial", finalize=False)
    assert result.success and adapter._bot.edit_message_text.await_count == 2
    assert "parse_mode" not in adapter._bot.edit_message_text.await_args.kwargs
