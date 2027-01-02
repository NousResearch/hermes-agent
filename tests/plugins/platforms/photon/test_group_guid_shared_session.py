"""An iMessage chat GUID with ``;+;`` names a group. When its space is not typed "group" the adapter
keys one "dm" session for the whole chat, so the source must say that session is shared: otherwise an
admin's /yolo there would switch approvals off for every member."""

import pytest

import gateway.run as gateway_run
from approval.gate import disable_session_yolo, is_session_yolo_enabled
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session_authority import initialize_session_authority
from gateway.session_ingress_context import native_callback, register_transport_home
from plugins.platforms.photon.adapter import PhotonAdapter

GROUP_GUID = "any;+;chat100200300"
DM_GUID = "any;-;+15550100100"


def _adapter(monkeypatch):
    monkeypatch.setenv("PHOTON_PROJECT_ID", "test-project-id")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "test-project-secret")
    return PhotonAdapter(PlatformConfig(enabled=True, token="", extra={}))


async def _source(monkeypatch, adapter, space):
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
    source = await _source(monkeypatch, _adapter(monkeypatch), space)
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


@pytest.mark.asyncio
async def test_a_message_stored_before_the_flag_is_not_refused_when_replayed(tmp_path, monkeypatch):
    """Photon's stream is at-least-once and the duplicate filter lives in memory, so the restart of an
    upgrade can replay a message whose stored row was written without the flag."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setattr("hermes_state.DEFAULT_DB_PATH", tmp_path / "state.db")
    adapter = _adapter(monkeypatch)
    source = await _source(monkeypatch, adapter, {"id": GROUP_GUID, "type": "dm"})
    monkeypatch.setenv("PHOTON_ALLOWED_USERS", source.user_id)
    runner = gateway_run.GatewayRunner(GatewayConfig(multiplex_profiles=False, sessions_dir=tmp_path / "sessions"))
    adapter.gateway_runner = runner
    runner.adapters = {Platform("photon"): adapter}
    register_transport_home(runner, None, tmp_path)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="test")
    authority._schedule = lambda ref: None  # admitted, never run
    runner._wire_adapter_handlers(adapter)
    receipts = []
    try:
        for flagged in (False, True):
            source.shared_session = flagged
            event = MessageEvent(text="hi", source=source, message_id="m1")
            with native_callback(runner, event, tmp_path):
                receipts.append(await authority.admit_native(event))
    finally:
        runner.session_store.close_all_db_handles()
    assert receipts[0].admission_id == receipts[1].admission_id
