"""Literal progress suppresses Discord mentions on every transport path."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import pytest
from gateway.config import PlatformConfig
from tests.gateway.test_discord_send import DiscordAdapter

META = {"_literal_text": True, "_interim_send": True, "_suppress_mentions": True, "thread_id": "456"}
TEXT = '{"text": "@everyone <@123> ``` ~~markdown~~"}'


def make_adapter(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from plugins.platforms.discord import adapter as module
    monkeypatch.setattr(module.discord, "AllowedMentions", SimpleNamespace(none=lambda: SimpleNamespace(everyone=False, users=False, roles=False, replied_user=False)))
    a = DiscordAdapter(PlatformConfig(enabled=True, token="fixture"))
    a._client = MagicMock()
    a._record_response_async = AsyncMock(side_effect=lambda reply, result, *args: result)
    a._nonconversational_messages.mark_many = AsyncMock()
    msg = SimpleNamespace(edit=AsyncMock(), id=23)
    channel = SimpleNamespace(id=456, send=AsyncMock(return_value=msg), get_partial_message=MagicMock(return_value=msg))
    a._resolve_channel = AsyncMock(return_value=channel)
    return a, channel, msg


def assert_suppressed(kwargs):
    allowed = kwargs["allowed_mentions"]
    assert allowed.everyone is False and allowed.users is False and allowed.roles is False and allowed.replied_user is False


@pytest.mark.asyncio
async def test_literal_direct_and_edit(monkeypatch, tmp_path):
    a, channel, msg = make_adapter(monkeypatch, tmp_path)
    result = await a.send("123", TEXT, metadata=META)
    assert result.success
    assert_suppressed(channel.send.await_args.kwargs)
    assert a.format_literal_message(TEXT) == channel.send.await_args.kwargs["content"]
    edited = await a.edit_message("123", "23", TEXT, metadata=META)
    assert edited.success
    a._resolve_channel.assert_awaited_with("456")
    assert_suppressed(msg.edit.await_args.kwargs)


class DiscordHTTPError(Exception):
    def __init__(self, status):
        self.status = status


@pytest.mark.asyncio
@pytest.mark.parametrize("error, retryable", [
    (DiscordHTTPError(404), False), (DiscordHTTPError(403), False),
    (DiscordHTTPError(429), True), (DiscordHTTPError(503), True), (TimeoutError(), True),
], ids=["deleted", "forbidden", "rate-limit", "server", "timeout"])
async def test_literal_edit_failure_classification(monkeypatch, tmp_path, error, retryable):
    a, channel, msg = make_adapter(monkeypatch, tmp_path)
    msg.edit.side_effect = error
    result = await a.edit_message("123", "23", TEXT, metadata=META)
    assert not result.success and result.retryable is retryable
    assert bool((result.raw_response or {}).get("delivery_unknown")) is retryable
    channel.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_literal_edit_partial_receipt_is_not_retryable(monkeypatch, tmp_path):
    a, channel, _ = make_adapter(monkeypatch, tmp_path)
    monkeypatch.setattr(a, "MAX_MESSAGE_LENGTH", 100)
    channel.send.side_effect = DiscordHTTPError(404)
    result = await a.edit_message("123", "23", TEXT * 8, metadata=META)
    assert not result.success and not result.retryable
    assert result.raw_response["partial_delivery"] and result.raw_response["message_ids"] == ["23"]
    channel.send.assert_awaited_once()


@pytest.mark.asyncio
async def test_literal_forum_and_overflow(monkeypatch, tmp_path):
    a, channel, msg = make_adapter(monkeypatch, tmp_path)
    forum = SimpleNamespace(id=123, create_thread=AsyncMock(return_value=SimpleNamespace(thread=channel, message=msg)))
    a._resolve_channel = AsyncMock(return_value=forum)
    a._is_forum_parent = lambda c: c is forum
    a.MAX_MESSAGE_LENGTH = 100
    result = await a.send("123", TEXT * 8, metadata={**META, "thread_id": None})
    assert result.success
    assert_suppressed(forum.create_thread.await_args.kwargs)
    assert all(len(call.kwargs["content"]) <= 100 for call in channel.send.await_args_list)
    for call in channel.send.await_args_list:
        assert_suppressed(call.kwargs)
    a._resolve_channel = AsyncMock(return_value=channel)
    channel.send.reset_mock()
    result = await a.edit_message("123", "23", TEXT * 8, metadata=META, finalize=True)
    assert result.success and result.continuation_message_ids
    assert_suppressed(msg.edit.await_args.kwargs)
    for call in channel.send.await_args_list:
        assert_suppressed(call.kwargs)


@pytest.mark.asyncio
async def test_partial_direct_receipts(monkeypatch, tmp_path):
    a, channel, _ = make_adapter(monkeypatch, tmp_path)
    a.MAX_MESSAGE_LENGTH = 100
    channel.send.side_effect = [SimpleNamespace(id=23), RuntimeError("network disconnected")]
    result = await a.send("123", TEXT * 8, metadata=META)
    assert not result.success and result.raw_response["message_ids"] == ["23"]
