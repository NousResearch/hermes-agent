"""Completion message effects: emoji→id resolution and the two fresh-send paths.

The turn-final gate lives in the stream consumer (only a final send of a turn at least
``message_effect_min_seconds`` old carries ``metadata["message_effect"]``); the adapter
applies the platform limits — private chats only, verified ids only.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_message_effects import MESSAGE_EFFECT_IDS, message_effect_id_for

PLAIN = "Done — all checks passed."
RICH = "## Results\n\n| Case | Status |\n|---|---|\n| rich | ok |"


def _make_adapter(extra=None):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token", extra=dict(extra or {})))
    bot = MagicMock()
    bot.do_api_request = AsyncMock(return_value=SimpleNamespace(message_id=123))
    bot.send_message = AsyncMock(return_value=MagicMock(message_id=1))
    bot.send_chat_action = AsyncMock()
    bot.send_message_draft = AsyncMock(return_value=True)
    bot.edit_message_text = AsyncMock(return_value=MagicMock(message_id=1))
    bot.delete_message = AsyncMock(return_value=True)
    adapter._bot = bot
    return adapter


class TestEffectIdResolution:
    def test_private_chat_resolves_known_emoji(self):
        assert message_effect_id_for("860026573", {"message_effect": "🎉"}) == MESSAGE_EFFECT_IDS["🎉"]

    def test_numeric_id_passes_through(self):
        assert message_effect_id_for("860026573", {"message_effect": "5046509860389126442"}) == "5046509860389126442"

    def test_group_and_channel_skip(self):
        assert message_effect_id_for("-100123", {"message_effect": "🎉"}) is None
        assert message_effect_id_for("@channel", {"message_effect": "🎉"}) is None

    def test_unknown_emoji_skips(self):
        assert message_effect_id_for("123", {"message_effect": "🤖"}) is None

    def test_missing_metadata_skips(self):
        assert message_effect_id_for("123", None) is None
        assert message_effect_id_for("123", {}) is None


class TestLegacySendPath:
    @pytest.mark.asyncio
    async def test_single_chunk_carries_effect(self):
        adapter = _make_adapter()
        result = await adapter.send("860026573", PLAIN, metadata={"message_effect": "🎉"})

        assert result.success
        kwargs = adapter._bot.send_message.call_args.kwargs
        assert kwargs["message_effect_id"] == MESSAGE_EFFECT_IDS["🎉"]

    @pytest.mark.asyncio
    async def test_group_chat_never_carries_effect(self):
        adapter = _make_adapter()
        await adapter.send("-100123", PLAIN, metadata={"message_effect": "🎉"})

        assert "message_effect_id" not in adapter._bot.send_message.call_args.kwargs

    @pytest.mark.asyncio
    async def test_no_metadata_means_no_effect(self):
        adapter = _make_adapter()
        await adapter.send("860026573", PLAIN)

        assert "message_effect_id" not in adapter._bot.send_message.call_args.kwargs

    @pytest.mark.asyncio
    async def test_split_send_skips_effect(self, monkeypatch):
        adapter = _make_adapter()
        sent: list[dict] = []

        async def _capture(chat_id, chunk, index, reply_to, metadata, thread_id, fallback, error_types,
                          message_effect_id=None):
            sent.append({"chunk": chunk, "effect": message_effect_id})
            return SimpleNamespace(message_id=1 + len(sent)), fallback

        monkeypatch.setattr(adapter, "_send_chunk_with_retries", _capture)
        monkeypatch.setattr(adapter, "_record_sent_text", AsyncMock())
        monkeypatch.setattr(adapter, "_retrigger_typing", AsyncMock())

        result = await adapter._send_chunks(
            "860026573", ["first", "second"], [], None, {"message_effect": "🎉"}, adapter._telegram_error_types())

        assert result.success
        assert [row["effect"] for row in sent] == [None, None]


class TestRichSendPath:
    @pytest.mark.asyncio
    async def test_rich_final_carries_effect(self):
        adapter = _make_adapter({"rich_messages": True})
        result = await adapter.send("860026573", RICH, metadata={"message_effect": "🎉"})

        assert result.success
        call = adapter._bot.do_api_request.call_args
        assert call.args[0] == "sendRichMessage"
        assert call.kwargs["api_kwargs"]["message_effect_id"] == MESSAGE_EFFECT_IDS["🎉"]
        adapter._bot.send_message.assert_not_called()

    @pytest.mark.asyncio
    async def test_rich_without_effect_omits_field(self):
        adapter = _make_adapter({"rich_messages": True})
        await adapter.send("860026573", RICH)

        payload = adapter._bot.do_api_request.call_args.kwargs["api_kwargs"]
        assert "message_effect_id" not in payload

    @pytest.mark.asyncio
    async def test_oversized_rich_reply_strips_effect(self, monkeypatch):
        from plugins.platforms.telegram import rich_parts

        adapter = _make_adapter({"rich_messages": True})
        # Not a single-message rich send: the multi-part lane owns it.
        monkeypatch.setattr(adapter, "_should_attempt_rich", lambda *_a, **_k: False)
        parts = ["| a | b |\n|---|---|\n| 1 | 2 |", "| c | d |\n|---|---|\n| 3 | 4 |"]
        monkeypatch.setattr(rich_parts, "_fitting_parts", lambda _adapter, _content: list(parts))

        result = await rich_parts.send_rich_parts(
            adapter, "860026573", RICH, None, {"message_effect": "🎉"})

        assert result.success
        payloads = [call.kwargs["api_kwargs"] for call in adapter._bot.do_api_request.call_args_list]
        assert len(payloads) == 2
        assert all("message_effect_id" not in payload for payload in payloads)
