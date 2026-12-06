"""A Matrix room is a private bot chat ("dm") only when its joined members are provably the bot and one
user (``_resolve_room_identity``). Any other room, an ``m.direct`` room with more members or with an
unknown member list included, is a group, so an admin's /yolo there never switches approvals off on a
session key that other members share."""

from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
from approval.gate import disable_session_yolo, is_session_yolo_enabled
from gateway.config import GatewayConfig, PlatformConfig
from gateway.platforms.event import MessageEvent

ROOM = "!room:example.org"
BOT = "@bot:example.org"
ADMIN = "@admin:example.org"


def _adapter(members):
    from plugins.platforms.matrix.adapter import MatrixAdapter

    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="syt_test_token", extra={
        "homeserver": "https://matrix.example.org", "user_id": BOT}))
    adapter._client = MagicMock()
    adapter._client.get_state_event = AsyncMock(side_effect=Exception("no room state"))
    adapter._client.state_store.has_full_member_list = AsyncMock(return_value=members is not None)
    adapter._client.state_store.get_members = AsyncMock(return_value=members)
    adapter._client.get_joined_members = AsyncMock(side_effect=Exception("members unavailable"))
    adapter._get_display_name = AsyncMock(return_value="Admin")
    adapter._dm_rooms[ROOM] = True  # listed in m.direct
    adapter._background_read_receipt = MagicMock()
    return adapter


@pytest.mark.parametrize(("members", "chat_type"), [
    ([BOT, ADMIN], "dm"),
    ([BOT, ADMIN, "@a:example.org", "@b:example.org", "@c:example.org"], "group"),
    (None, "group"),
], ids=["two-members", "five-members", "count-unknown"])
@pytest.mark.asyncio
async def test_only_a_two_person_direct_room_is_a_private_session(members, chat_type):
    adapter = _adapter(members)
    ctx = await adapter._resolve_message_context(
        ROOM, ADMIN, "$e1", "/yolo", {"msgtype": "m.text", "body": "/yolo"}, {})
    source = ctx[-1]
    assert (source.chat_type, source.shared_session) == (chat_type, False)

    runner = object.__new__(gateway_run.GatewayRunner)
    # One room-keyed session for every member: the shape where /yolo would reach other people.
    runner.session_store, runner.config = None, GatewayConfig(group_sessions_per_user=False)
    key = runner._session_key_for_source(source)
    shared = chat_type == "group"
    try:
        reply = await runner._handle_yolo_command(MessageEvent(text="/yolo", source=source))
        assert is_session_yolo_enabled(key) is not shared
        assert ("shared" in str(reply).lower()) is shared
    finally:
        disable_session_yolo(key)
