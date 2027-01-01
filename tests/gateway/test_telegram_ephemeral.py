"""Bot API ephemeral group whispers (telegram.extra.ephemeral_messages).

The gateway stamps ``metadata["ephemeral_for"]`` on a group busy-ack; the adapter turns it
into ``sendMessage``'s ``ephemeral_message_parameters`` so only the sender sees it, and a
refusal stays final — the plain-text fallback must never post it to the whole group.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_ephemeral import maybe_send_ephemeral


def _make_adapter(enabled=True, api_result=True, api_error=None):
    adapter = TelegramAdapter(PlatformConfig(
        enabled=True, token="fake-token", extra={"ephemeral_messages": True}))
    adapter._ephemeral_messages_enabled = enabled
    bot = MagicMock()
    if api_error is not None:
        bot.do_api_request = AsyncMock(side_effect=api_error)
    else:
        bot.do_api_request = AsyncMock(return_value=api_result)
    bot.send_message = AsyncMock(return_value=MagicMock(message_id=1))
    bot.send_chat_action = AsyncMock()
    bot.edit_message_text = AsyncMock(return_value=MagicMock(message_id=1))
    adapter._bot = bot
    return adapter


class TestMaybeSendEphemeral:
    @pytest.mark.asyncio
    async def test_group_whisper_uses_raw_api(self):
        adapter = _make_adapter()
        result = await maybe_send_ephemeral(adapter, "-100123", "still working", {"ephemeral_for": "42"})

        assert result is not None and result.success
        args, kwargs = adapter._bot.do_api_request.call_args
        assert args[0] == "sendMessage"
        payload = kwargs["api_kwargs"]
        assert payload["chat_id"] == -100123
        assert payload["ephemeral_message_parameters"] == {"receiver_user_id": 42}
        assert payload["parse_mode"] == "MarkdownV2"
        assert "still working" in payload["text"]

    @pytest.mark.asyncio
    async def test_forum_topic_carries_thread_id(self):
        adapter = _make_adapter()
        await maybe_send_ephemeral(adapter, "-100123", "psst", {"ephemeral_for": "42", "thread_id": "77"})

        payload = adapter._bot.do_api_request.call_args.kwargs["api_kwargs"]
        assert payload["message_thread_id"] == 77

    @pytest.mark.asyncio
    async def test_dm_is_not_ephemeral(self):
        adapter = _make_adapter()
        assert await maybe_send_ephemeral(adapter, "860026573", "hello", {"ephemeral_for": "42"}) is None
        adapter._bot.do_api_request.assert_not_called()

    @pytest.mark.asyncio
    async def test_disabled_returns_none(self):
        adapter = _make_adapter(enabled=False)
        assert await maybe_send_ephemeral(adapter, "-100123", "x", {"ephemeral_for": "42"}) is None

    @pytest.mark.asyncio
    async def test_no_receiver_returns_none(self):
        adapter = _make_adapter()
        assert await maybe_send_ephemeral(adapter, "-100123", "x", None) is None


class TestFailureNeverLeaks:
    @pytest.mark.asyncio
    async def test_api_error_is_a_final_refusal(self):
        adapter = _make_adapter(api_error=RuntimeError("nope"))
        result = await maybe_send_ephemeral(adapter, "-100123", "psst", {"ephemeral_for": "42"})

        assert result is not None and not result.success
        assert result.error == "ephemeral_failed"
        assert adapter._send_retry_is_final(result) is True

    @pytest.mark.asyncio
    async def test_rejected_call_is_a_final_refusal(self):
        adapter = _make_adapter(api_result=False)
        result = await maybe_send_ephemeral(adapter, "-100123", "psst", {"ephemeral_for": "42"})

        assert result is not None and not result.success
        assert result.error == "ephemeral_rejected"
        assert adapter._send_retry_is_final(result) is True

    @pytest.mark.asyncio
    async def test_retry_wrapper_never_posts_plain_fallback(self):
        adapter = _make_adapter(api_error=RuntimeError("nope"))
        result = await adapter._send_with_retry(
            "-100123", "psst", metadata={"ephemeral_for": "42"})

        assert not result.success
        adapter._bot.send_message.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_returns_the_whisper_without_a_normal_message(self):
        adapter = _make_adapter()
        result = await adapter.send("-100123", "psst", metadata={"ephemeral_for": "42"})

        assert result.success
        adapter._bot.send_message.assert_not_called()
        adapter._bot.do_api_request.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_dm_send_stays_a_normal_message(self):
        adapter = _make_adapter()
        result = await adapter.send("860026573", "psst", metadata={"ephemeral_for": "42"})

        assert result.success
        adapter._bot.send_message.assert_awaited_once()
        adapter._bot.do_api_request.assert_not_awaited()
