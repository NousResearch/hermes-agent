"""An unnamed m.direct room is classed "dm" whatever its size (``_resolve_room_identity``). Unless it
provably has at most two members its one room-keyed session may be shared, so the source must say so:
otherwise an admin's /yolo there would switch approvals off for every member. A shared room's /yolo
is sender-scoped: only the admin's own turns bypass approvals, never the whole room's."""

import types

import pytest
import pytest_asyncio

import gateway.run as gateway_run
from approval.gate import (
    clear_session, is_session_yolo_enabled, is_session_yolo_enabled_for_actor,
)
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
        if shared:
            # Sender-scoped: the admin's own turns bypass approvals, another member's still ask.
            assert is_session_yolo_enabled_for_actor(key, source.user_id) is True
            assert is_session_yolo_enabled_for_actor(key, "@member:example.org") is False
        assert "ON" in reply
    finally:
        clear_session(key)


@pytest_asyncio.fixture
async def gateway(tmp_path, monkeypatch):
    """A runner and its session authority on a scratch home; admitted messages are never run."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@admin:example.org")
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setattr("hermes_state.DEFAULT_DB_PATH", tmp_path / "state.db")
    runner = gateway_run.GatewayRunner(GatewayConfig(multiplex_profiles=False, sessions_dir=tmp_path / "sessions"))
    register_transport_home(runner, None, tmp_path)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="test")
    authority._schedule = lambda ref: None
    yield runner, authority
    runner.session_store.close_all_db_handles()


async def _admit(gateway, home, member_count, event_id, *, marked=True):
    """One message through the adapter and native admission; returns its source and receipt."""
    runner, authority = gateway
    adapter = _adapter(member_count)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.MATRIX: adapter}
    runner._wire_adapter_handlers(adapter)
    source = (await adapter._resolve_message_context(
        ROOM, "@admin:example.org", event_id, "hi", {"msgtype": "m.text", "body": "hi"}, {}))[5]
    if not marked:
        source.shared_session_assumed = False
    event = MessageEvent(text="hi", source=source, message_id=event_id)
    with native_callback(runner, event, home):
        return source, await authority.admit_native(event)


def _payload(authority, receipt):
    return next(row.payload for row in authority.persistence.admissions.list(
        session_id=receipt.ref.session_id, pending_only=False) if row.admission_id == receipt.admission_id)


@pytest.mark.parametrize(("counts", "saved_shared"), [
    pytest.param((2, None, 2), False, id="lookup-failed-once"),
    pytest.param((2, None, 5), True, id="lookup-failed-then-grew"),
    pytest.param((2, 5, None), True, id="grew-then-lookup-failed"),
    pytest.param((None, 2), False, id="first-lookup-failed"),
    pytest.param((None, 5), True, id="first-lookup-failed-in-a-larger-room"),
])
@pytest.mark.asyncio
async def test_an_unknown_member_count_is_not_saved_on_the_route(tmp_path, gateway, counts, saved_shared):
    """The unknown count is a guess for the message at hand. Saved on the route it would outlive the
    failed lookup: a two-person room's background turns would run as a shared chat from then on.
    Goes through admission, which rebuilds the source from its durable envelope before it is saved."""
    runner, authority = gateway
    for number, member_count in enumerate(counts):
        source, receipt = await _admit(gateway, tmp_path, member_count, f"$e{number}")
        turn = restore_native_source(_payload(authority, receipt))
        assert turn.shared_session is (member_count != 2)  # its own turn fails closed
    key = runner._session_key_for_source(source)
    reloaded = SessionStore(config=runner.config, sessions_dir=tmp_path / "sessions")
    for store in (runner.session_store, reloaded):
        assert store.lookup_by_session_key(key).origin.shared_session is saved_shared
    reloaded.close_all_db_handles()


@pytest.mark.parametrize(("first", "second", "marked"), [
    pytest.param(5, None, True, id="count-then-unknown"),
    pytest.param(None, 5, True, id="unknown-then-count"),
    pytest.param(None, 2, True, id="unknown-then-two"),
    pytest.param(None, None, False, id="row-of-a-version-without-the-marker"),
])
@pytest.mark.asyncio
async def test_a_redelivery_with_another_lookup_result_is_the_same_message(tmp_path, gateway, first, second, marked):
    """The member count is looked up on arrival: the homeserver's redelivery of an event must not be
    refused as a changed message because the lookup went differently this time."""
    _, authority = gateway
    _, committed = await _admit(gateway, tmp_path, first, "$e1", marked=marked)
    before = _payload(authority, committed)
    _, again = await _admit(gateway, tmp_path, second, "$e1")
    assert again.admission_id == committed.admission_id
    assert _payload(authority, again) == before  # the turn keeps what it was admitted with


@pytest.mark.parametrize(("member_count", "stored"), [(None, False), (5, True)], ids=["guess", "known"])
@pytest.mark.asyncio
async def test_a_turn_does_not_write_the_guess_to_its_session_row(tmp_path, gateway, member_count, stored):
    """A turn whose session id moved records its own source on the new row, and a route rebuilt from
    that row takes the flag from there."""
    runner, authority = gateway
    _, receipt = await _admit(gateway, tmp_path, member_count, "$e1")
    source = restore_native_source(_payload(authority, receipt))
    sid = receipt.ref.session_id
    runner.session_store._record_gateway_session_peer(sid, runner._session_key_for_source(source), source)
    assert bool(authority.persistence.sessions.get(sid).origin.get("shared_session")) is stored
