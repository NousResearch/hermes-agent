"""Regression coverage for Matrix exclusive addressing in shared rooms (#171275)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.matrix.adapter import MatrixAdapter

ROOM = "!free:example.org"
SELF = "@hermes:example.org"
PEER = "@other:example.org"
HUMAN = "@alice:example.org"


def make_adapter(*, enabled=None, dm=False, free=True, require_mention=True):
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="syt_test", extra={
        "homeserver": "https://matrix.example.org", "user_id": SELF,
        "bot_users": [PEER], **({"exclusive_bot_mentions": enabled} if enabled is not None else {}),
        "free_response_rooms": [ROOM] if free else [], "require_mention": require_mention,
        "auto_thread": False,
    }))
    adapter._is_dm_room = AsyncMock(return_value=dm)
    adapter._resolve_room_identity = AsyncMock(return_value=SimpleNamespace(
        display_name="Shared room", room_topic=None, server_name="example.org", joined_member_count=2 if dm else 3))
    adapter._get_display_name = AsyncMock(return_value="Sender")
    adapter._background_read_receipt = MagicMock()
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("body,extra,sender,expected", [
    (f"{PEER} help", {}, HUMAN, False),
    ("Other help", {"m.mentions": {"user_ids": [PEER]}}, HUMAN, False),
    ("Other help", {"formatted_body": f'<p><a href="https://matrix.to/#/{PEER}">Other</a> help</p>'}, HUMAN, False),
    (f"{PEER}, {SELF}: help", {}, HUMAN, True),
    (f"{PEER} help", {"m.mentions": {"user_ids": [PEER, SELF]}}, HUMAN, True),
    (f"What about {PEER}?", {"m.mentions": {"user_ids": [PEER]}}, HUMAN, True),
    ("What about Other?", {"formatted_body": f'What about <a href="https://matrix.to/#/{PEER}">Other</a>?',
                           "m.mentions": {"user_ids": [PEER]}}, HUMAN, True),
    ("hello everyone", {}, HUMAN, True),
    ("hello everyone", {}, PEER, False),
    (f"{SELF} help", {}, PEER, True),
    ("please help", {"m.mentions": {"user_ids": [SELF]}}, PEER, True),
    ("@hermes:elsewhere.example help", {}, HUMAN, False),
])
async def test_exclusive_addressing_in_free_room(body, extra, sender, expected):
    adapter = make_adapter()
    result = await adapter._resolve_message_context(
        ROOM, sender, "$event", body, {"body": body, "msgtype": "m.text", **extra}, {})
    assert (result is not None) == expected
    assert adapter._background_read_receipt.called == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled,dm,free,require_mention,body,expected", [
    (False, False, True, True, f"{PEER} hello", True),
    (True, True, False, True, f"{PEER} hello", True),
    (True, False, False, False, f"{PEER} hello", False),
    (True, False, False, True, f"{PEER} hello", False),
    (True, False, False, True, f"{SELF} hello", True),
])
async def test_addressing_preserves_dm_and_normal_mention_policy(enabled, dm, free, require_mention, body, expected):
    adapter = make_adapter(enabled=enabled, dm=dm, free=free, require_mention=require_mention)
    result = await adapter._resolve_message_context(ROOM, HUMAN, "$event", body, {"body": body}, {})
    assert (result is not None) == expected


@pytest.mark.asyncio
async def test_opt_out_preserves_unmentioned_peer_messages():
    adapter = make_adapter(enabled=False)
    result = await adapter._resolve_message_context(ROOM, PEER, "$event", "hello", {"body": "hello"}, {})
    assert result is not None


@pytest.mark.asyncio
async def test_reply_fallback_is_not_an_explicit_self_address():
    adapter = make_adapter()
    body = f"> <{SELF}> previous response\n\n{PEER} hello"
    result = await adapter._resolve_message_context(
        ROOM, HUMAN, "$event", body, {"body": body}, {"m.in_reply_to": {"event_id": "$previous"}})
    assert result is None


@pytest.mark.asyncio
async def test_foreign_address_does_not_download_media_in_free_room():
    adapter = make_adapter()
    adapter._download_and_cache_media = AsyncMock()
    await adapter._handle_media_message(
        ROOM, HUMAN, "$media", 0, {"body": f"{PEER} image", "msgtype": "m.image", "url": "mxc://example.org/image"},
        {}, "m.image")
    adapter._download_and_cache_media.assert_not_awaited()


@pytest.mark.asyncio
async def test_percent_encoded_self_pill_passes_mention_gate():
    adapter = make_adapter(free=False)
    content = {"body": "Assistant help", "formatted_body": '<a href="https://matrix.to/#/%40hermes%3Aexample.org">Assistant</a> help'}
    result = await adapter._resolve_message_context(ROOM, HUMAN, "$event", content["body"], content, {})
    assert result is not None
