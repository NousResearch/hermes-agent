"""An unnamed m.direct room is classed "dm" whatever its size (``_resolve_room_identity``). Unless it
provably has at most two members its one room-keyed session may be shared, so the source must say so:
otherwise an admin's /yolo there would switch approvals off for every member."""

import types

import pytest

import gateway.run as gateway_run
from approval.gate import disable_session_yolo, is_session_yolo_enabled
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionStore
from gateway.session_authority import initialize_session_authority
from gateway.session_envelope import restore_native_source
from gateway.session_ingress_context import native_callback, register_transport_home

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
        assert ("shared" in reply.lower()) is shared
    finally:
        disable_session_yolo(key)


@pytest.mark.parametrize(("counts", "saved_shared"), [
    pytest.param((2, None, 2), False, id="lookup-failed-once"),
    pytest.param((2, None, 5), True, id="lookup-failed-then-grew"),
    pytest.param((2, 5, None), True, id="grew-then-lookup-failed"),
    pytest.param((None, 2), False, id="first-lookup-failed"),
    pytest.param((None, 5), True, id="first-lookup-failed-in-a-larger-room"),
])
@pytest.mark.asyncio
async def test_an_unknown_member_count_is_not_saved_on_the_route(tmp_path, monkeypatch, counts, saved_shared):
    """The unknown count is a guess for the message at hand. Saved on the route it would outlive the
    failed lookup: a two-person room's background turns would run as a shared chat from then on.
    Goes through admission, which rebuilds the source from its durable envelope before it is saved."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@admin:example.org")
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setattr("hermes_state.DEFAULT_DB_PATH", tmp_path / "state.db")
    config = GatewayConfig(multiplex_profiles=False, sessions_dir=tmp_path / "sessions")
    runner = gateway_run.GatewayRunner(config)
    register_transport_home(runner, None, tmp_path)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="test")
    authority._schedule = lambda ref: None  # admitted, never run
    try:
        for number, member_count in enumerate(counts):
            adapter = _adapter(member_count)
            adapter.gateway_runner = runner
            runner.adapters = {Platform.MATRIX: adapter}
            runner._wire_adapter_handlers(adapter)
            source = (await adapter._resolve_message_context(
                ROOM, "@admin:example.org", f"$e{number}", "hi", {"msgtype": "m.text", "body": "hi"}, {}))[5]
            event = MessageEvent(text="hi", source=source, message_id=f"$e{number}")
            with native_callback(runner, event, tmp_path):
                await authority.admit_native(event)
            row = authority.persistence.admissions.latest_admission(
                session_id=next(iter(authority.sessions)), payload_marker="native_text_v1")
            assert restore_native_source(row.payload).shared_session is (member_count != 2)  # its own turn fails closed
        key = runner._session_key_for_source(source)
        reloaded = SessionStore(config=config, sessions_dir=tmp_path / "sessions")
        for store in (runner.session_store, reloaded):
            assert store.lookup_by_session_key(key).origin.shared_session is saved_shared
        reloaded.close_all_db_handles()
    finally:
        runner.session_store.close_all_db_handles()
