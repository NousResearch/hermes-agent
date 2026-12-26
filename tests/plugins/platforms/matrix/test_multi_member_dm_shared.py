"""An unnamed m.direct room is classed "dm" whatever its size (``_resolve_room_identity``). Unless it
provably has at most two members its one room-keyed session may be shared, so the source must say so:
otherwise an admin's /yolo there would switch approvals off for every member. A shared room's /yolo
is sender-scoped: only the admin's own turns bypass approvals, never the whole room's."""

import types

import pytest

import gateway.run as gateway_run
from approval.gate import (
    clear_session, disable_session_yolo, is_session_yolo_enabled, is_session_yolo_enabled_for_actor,
)
from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent

ROOM = "!room:example.org"


def _adapter(member_count):
    from plugins.platforms.matrix.adapter import MatrixAdapter

    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="syt_test_token", extra={
        "homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"}))

    async def _state_value(room_id, event_type, key):
        return None  # unnamed room, no topic, no alias

    async def _member_count(room_id):
        return member_count

    async def _display_name(room_id, user_id):
        return "Admin"

    async def mark_async(thread_id):
        pass

    adapter._get_room_state_value = _state_value
    adapter._get_room_member_count = _member_count
    adapter._get_display_name = _display_name
    adapter._dm_rooms[ROOM] = True  # listed in m.direct
    adapter._threads = types.SimpleNamespace(mark_async=mark_async)
    adapter._background_read_receipt = lambda room_id, event_id: None
    return adapter


@pytest.mark.parametrize(("member_count", "shared"), [(2, False), (5, True), (None, True)],
                         ids=["two-members", "five-members", "count-unknown"])
@pytest.mark.asyncio
async def test_multi_member_direct_room_is_a_shared_session(member_count, shared):
    adapter = _adapter(member_count)
    ctx = await adapter._resolve_message_context(
        ROOM, "@admin:example.org", "$e1", "/yolo", {"msgtype": "m.text", "body": "/yolo"}, {})
    source = ctx[5]
    assert source.chat_type == "dm" and source.shared_session is shared

    runner = object.__new__(gateway_run.GatewayRunner)
    runner.session_store, runner.config = None, None
    key = runner._session_key_for_source(source)
    try:
        reply = await runner._handle_yolo_command(MessageEvent(text="/yolo", source=source))
        assert is_session_yolo_enabled(key) is not shared
        if shared:
            # Sender-scoped: the admin's own turns bypass approvals, another member's still ask.
            assert is_session_yolo_enabled_for_actor(key, source.user_id) is True
            assert is_session_yolo_enabled_for_actor(key, "@member:example.org") is False
        assert "ON" in reply
    finally:
        clear_session(key)
