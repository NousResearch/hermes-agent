"""An iMessage chat GUID with ``;+;`` names a group. When its space is not typed "group" the adapter
keys one "dm" session for the whole chat, so the source must say that session is shared: otherwise an
admin's /yolo there would switch approvals off for every member."""

import pytest

import gateway.run as gateway_run
from approval.gate import disable_session_yolo, is_session_yolo_enabled
from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent
from plugins.platforms.photon.adapter import PhotonAdapter

GROUP_GUID = "any;+;chat100200300"
DM_GUID = "any;-;+15550100100"


async def _source(monkeypatch, space):
    monkeypatch.setenv("PHOTON_PROJECT_ID", "test-project-id")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "test-project-secret")
    adapter = PhotonAdapter(PlatformConfig(enabled=True, token="", extra={}))
    captured: list[MessageEvent] = []

    async def handle(event):
        captured.append(event)

    monkeypatch.setattr(adapter, "handle_message", handle)
    await adapter._dispatch_inbound({
        "messageId": "m1", "platform": "iMessage", "space": space, "sender": {"id": "+15550100100"},
        "content": {"type": "text", "text": "/yolo"}, "timestamp": "2026-05-14T19:06:32.000Z"})
    return captured[0].source


@pytest.mark.parametrize(("space", "chat_type", "shared"), [
    ({"id": GROUP_GUID, "type": "dm"}, "dm", True),
    ({"id": GROUP_GUID}, "dm", True),
    ({"id": DM_GUID, "type": "dm", "phone": "+15550100100"}, "dm", False),
    ({"id": "+15550100100", "type": "dm", "phone": "+15550100100"}, "dm", False),
    ({"id": GROUP_GUID, "type": "group"}, "group", False),
], ids=["group-guid-typed-dm", "group-guid-untyped", "dm-guid", "bare-phone", "typed-group"])
@pytest.mark.asyncio
async def test_group_guid_keyed_as_dm_is_a_shared_session(monkeypatch, space, chat_type, shared):
    source = await _source(monkeypatch, space)
    assert source.chat_type == chat_type and source.shared_session is shared
    if chat_type != "dm":
        return

    runner = object.__new__(gateway_run.GatewayRunner)
    runner.session_store, runner.config = None, None
    key = runner._session_key_for_source(source)
    try:
        reply = await runner._handle_yolo_command(MessageEvent(text="/yolo", source=source))
        assert is_session_yolo_enabled(key) is not shared
        assert ("shared" in str(getattr(reply, "text", reply)).lower()) is shared
    finally:
        disable_session_yolo(key)
