"""Tests for /restart notification — the gateway notifies the requester on comeback."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import gateway.run as gateway_run
from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import build_session_key
from tests.gateway.restart_test_helpers import (
    RestartTestAdapter,
    make_restart_runner,
    make_restart_source,
)


# ── _handle_restart_command writes .restart_notify.json ──────────────────


@pytest.mark.asyncio
async def test_restart_command_writes_notify_file(tmp_path, monkeypatch):
    """When /restart fires, the requester's routing info is persisted to disk."""
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    runner, _adapter = make_restart_runner()
    runner.request_restart = MagicMock(return_value=True)

    source = make_restart_source(chat_id="42")
    event = MessageEvent(
        text="/restart",
        message_type=MessageType.TEXT,
        source=source,
        message_id="m1",
    )

    await runner._handle_restart_command(event)

    notify_path = tmp_path / ".restart_notify.json"
    assert notify_path.exists()
    data = json.loads(notify_path.read_text())
    assert data["platform"] == "telegram"
    assert data["chat_id"] == "42"
    assert data["chat_type"] == "dm"
    assert data["user_id"] == "u1"
    assert data["message_id"] == "m1"
    assert "thread_id" not in data  # no thread → omitted


@pytest.mark.asyncio
async def test_restart_command_uses_atomic_json_writes_for_marker_files(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    calls = []

    def _fake_atomic_json_write(path, payload, **kwargs):
        calls.append((Path(path).name, payload, kwargs))

    # _handle_restart_command lives in gateway/slash_commands.py (extracted from
    # run.py); it uses that module's top-level atomic_json_write import.
    import gateway.slash_commands as gateway_slash
    monkeypatch.setattr(gateway_slash, "atomic_json_write", _fake_atomic_json_write)

    runner, _adapter = make_restart_runner()
    runner.request_restart = MagicMock(return_value=True)

    source = make_restart_source(chat_id="42")
    event = MessageEvent(
        text="/restart",
        message_type=MessageType.TEXT,
        source=source,
        message_id="m1",
    )

    await runner._handle_restart_command(event)

    names = [name for name, _payload, _kwargs in calls]
    assert names == [".restart_notify.json", ".restart_last_processed.json"]
    assert calls[0][1]["chat_id"] == "42"
    assert calls[1][1]["platform"] == "telegram"


@pytest.mark.asyncio
async def test_sethome_updates_running_config_for_same_process_restart(tmp_path, monkeypatch):
    """/sethome persists to env and updates in-memory config before restart."""
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    saved = {}

    def _fake_save_env_value(key, value):
        saved[key] = value

    monkeypatch.setattr("hermes_cli.config.save_env_value", _fake_save_env_value)
    monkeypatch.setattr("gateway.slash_commands.persist_home_channel", lambda home, **kwargs: None)

    runner, _adapter = make_restart_runner()
    source = make_restart_source(chat_id="home-42")
    source.chat_name = "Ops Home"
    event = MessageEvent(
        text="/sethome",
        message_type=MessageType.TEXT,
        source=source,
        message_id="m-home",
    )

    await runner._handle_set_home_command(event)

    home = runner.config.get_home_channel(Platform.TELEGRAM)
    assert saved["TELEGRAM_HOME_CHANNEL"] == "home-42"
    assert home is not None
    assert home.chat_id == "home-42"
    assert home.name == "Ops Home"


@pytest.mark.asyncio
async def test_sethome_preserves_thread_target_for_same_process_restart(tmp_path, monkeypatch):
    """/sethome from a topic/thread stores the thread-aware home target."""
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    saved = {}

    def _fake_save_env_value(key, value):
        saved[key] = value

    monkeypatch.setattr("hermes_cli.config.save_env_value", _fake_save_env_value)
    monkeypatch.setattr("gateway.slash_commands.persist_home_channel", lambda home, **kwargs: None)

    runner, _adapter = make_restart_runner()
    source = make_restart_source(chat_id="parent-42", thread_id="topic-7")
    source.chat_name = "Ops Topic"
    event = MessageEvent(
        text="/sethome",
        message_type=MessageType.TEXT,
        source=source,
        message_id="m-home-thread",
    )

    await runner._handle_set_home_command(event)

    home = runner.config.get_home_channel(Platform.TELEGRAM)
    assert saved["TELEGRAM_HOME_CHANNEL"] == "parent-42"
    assert saved["TELEGRAM_HOME_CHANNEL_THREAD_ID"] == "topic-7"
    assert home is not None
    assert home.chat_id == "parent-42"
    assert home.thread_id == "topic-7"


# ── home-channel startup notifications ─────────────────────────────────────


@pytest.mark.asyncio
async def test_send_home_channel_startup_notification_preserves_thread_metadata(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    runner, adapter = make_restart_runner()
    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM,
        chat_id="parent-42",
        name="Ops Topic",
        thread_id="777",
    )
    # Declare the DM-topic lookup on the adapter CLASS, not the instance.
    # _is_telegram_dm_topic_target resolves _get_dm_topic_info via type(adapter)
    # so a MagicMock auto-attribute (instance-level) is intentionally ignored;
    # a real adapter exposes the method on its class. Mirrors the fake-adapter
    # pattern in test_telegram_topic_mode.py.
    class _DmTopicAdapter(type(adapter)):
        def _get_dm_topic_info(self, chat_id, thread_id):
            return {"name": "Ops Topic"}

    adapter.__class__ = _DmTopicAdapter
    adapter.send = AsyncMock(return_value=SendResult(success=True, message_id="home"))

    delivered = await runner._send_home_channel_startup_notifications()

    assert delivered == {("telegram", "parent-42", "777")}
    adapter.send.assert_called_once_with(
        "parent-42",
        "♻️ Gateway online — Hermes is back and ready.",
        metadata={
            "thread_id": "777",
            "telegram_dm_topic_reply_fallback": True,
            "direct_messages_topic_id": "777",
        },
    )


@pytest.mark.asyncio
async def test_relay_fronted_logical_home_gets_startup_notification(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    runner, _native = make_restart_runner()
    relay = MagicMock()
    relay.fronts_platform.side_effect = lambda platform: platform == Platform.SLACK
    relay.send_for_platform = AsyncMock(return_value=SendResult(success=True, message_id="home"))
    runner.adapters = {Platform.RELAY: relay}
    runner.config.platforms = {
        Platform.RELAY: PlatformConfig(enabled=True),
        Platform.SLACK: PlatformConfig(
            enabled=False,
            home_channel=HomeChannel(
                platform=Platform.SLACK,
                chat_id="D123",
                name="Owner DM",
                user_id="U123",
                scope_id="T123",
            ),
        ),
    }

    delivered = await runner._send_home_channel_startup_notifications()

    assert delivered == {("slack", "D123", None)}
    relay.send_for_platform.assert_awaited_once()
    assert relay.send_for_platform.await_args.args[:3] == (
        Platform.SLACK,
        "D123",
        "♻️ Gateway online — Hermes is back and ready.",
    )
    assert relay.send_for_platform.await_args.kwargs["metadata"]["user_id"] == "U123"
    assert relay.send_for_platform.await_args.kwargs["metadata"]["scope_id"] == "T123"


# ── _send_restart_notification ───────────────────────────────────────────


@pytest.mark.asyncio
async def test_relay_restart_notification_uses_logical_platform_and_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    notify_path = tmp_path / ".restart_notify.json"
    notify_path.write_text(
        json.dumps(
            {
                "platform": "slack",
                "chat_id": "D123",
                "chat_type": "dm",
                "user_id": "U123",
                "scope_id": "T123",
                "delivered_via_upstream_relay": True,
            }
        )
    )

    runner, _native = make_restart_runner()
    relay = MagicMock()
    relay.fronts_platform.side_effect = lambda platform: platform == Platform.SLACK
    relay.send_for_platform = AsyncMock(
        return_value=SendResult(success=True, message_id="restart")
    )
    runner.adapters = {Platform.RELAY: relay}
    runner.config.platforms = {
        Platform.RELAY: PlatformConfig(enabled=True),
        Platform.SLACK: PlatformConfig(enabled=False),
    }

    delivered_target = await runner._send_restart_notification()

    assert delivered_target == ("slack", "D123", None)
    relay.send_for_platform.assert_awaited_once()
    assert relay.send_for_platform.await_args.args[0:2] == (Platform.SLACK, "D123")
    metadata = relay.send_for_platform.await_args.kwargs["metadata"]
    assert metadata["user_id"] == "U123"
    assert metadata["scope_id"] == "T123"
    assert not notify_path.exists()


@pytest.mark.asyncio
async def test_send_restart_notification_logs_warning_on_sendresult_failure(
    tmp_path, monkeypatch, caplog
):
    """Adapter that returns SendResult(success=False) must log a WARNING, not INFO.

    Regression guard: adapter.send() catches provider errors (e.g. Telegram
    "Chat not found") and returns SendResult(success=False) rather than
    raising. The caller previously ignored the return value and always
    logged "Sent restart notification to ..." at INFO — masking real
    delivery failures behind a fake success line.
    """
    from gateway.platforms.base import SendResult

    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    notify_path = tmp_path / ".restart_notify.json"
    notify_path.write_text(json.dumps({
        "platform": "telegram",
        "chat_id": "42",
        "chat_type": "dm",
        "user_id": "u1",
    }))

    runner, adapter = make_restart_runner()
    adapter.send = AsyncMock(
        return_value=SendResult(success=False, error="Chat not found"),
    )

    with caplog.at_level("DEBUG", logger="gateway.run"):
        delivered_target = await runner._send_restart_notification()

    assert delivered_target is None
    # Still cleans up.
    assert not notify_path.exists()




@pytest.mark.asyncio
async def test_shutdown_notifications_use_cached_live_thread_source_when_origin_missing():
    runner, adapter = make_restart_runner()
    source = make_restart_source(chat_id="parent-42", chat_type="group", thread_id="topic-7")
    session_key = build_session_key(source)

    runner._running_agents[session_key] = object()
    runner.session_store._entries[session_key] = MagicMock(origin=None)
    runner._cache_session_source(session_key, source)
    adapter.send = AsyncMock(return_value=SendResult(success=True, message_id="shutdown"))

    await runner._notify_active_sessions_of_shutdown()

    adapter.send.assert_awaited_once()
    chat_id, message = adapter.send.await_args.args
    assert chat_id == "parent-42"
    assert message
    assert adapter.send.await_args.kwargs == {"metadata": {"thread_id": "topic-7", "_interim_send": True}}


@pytest.mark.asyncio
async def test_shutdown_home_channel_broadcast_carries_interim_marker():
    """Active-chat and home-channel shutdown sends are interim sends (#98432): a
    stream-is-the-message adapter must not seal an in-flight answer with the advisory,
    including when the home channel has no thread routing metadata."""
    runner, adapter = make_restart_runner()
    source = make_restart_source(chat_id="active-42", chat_type="dm")
    session_key = build_session_key(source)

    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM,
        chat_id="home-42",
        name="Ops Home",
    )
    runner._running_agents[session_key] = object()
    runner.session_store._entries[session_key] = MagicMock(origin=source)
    adapter.send = AsyncMock(return_value=SendResult(success=True, message_id="m"))

    await runner._notify_active_sessions_of_shutdown()

    targets = [c.args[0] for c in adapter.send.await_args_list]
    assert targets == ["active-42", "home-42"]
    for call in adapter.send.await_args_list:
        assert call.kwargs["metadata"]["_interim_send"] is True


@pytest.mark.asyncio
async def test_shutdown_notifications_are_fully_muted_when_flag_disabled():
    runner, adapter = make_restart_runner()
    source = make_restart_source(chat_id="active-42", chat_type="group", thread_id="topic-7")
    session_key = build_session_key(source)

    runner.config.platforms[Platform.TELEGRAM].gateway_restart_notification = False
    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM,
        chat_id="home-42",
        name="Ops Home",
    )
    runner._running_agents[session_key] = object()
    runner.session_store._entries[session_key] = MagicMock(origin=source)
    adapter.send = AsyncMock()

    await runner._notify_active_sessions_of_shutdown()

    adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_restart_notification_skips_stale_marker_missing_identity(
    tmp_path, monkeypatch
):
    """Old restart markers without complete source identity are discarded."""
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    notify_path = tmp_path / ".restart_notify.json"
    notify_path.write_text(json.dumps({
        "platform": "telegram",
        "chat_id": "123456",
    }))

    runner, adapter = make_restart_runner()
    runner._is_user_authorized = MagicMock(return_value=True)
    adapter.send = AsyncMock()

    assert await runner._send_restart_notification() is None
    runner._is_user_authorized.assert_not_called()
    adapter.send.assert_not_called()
    assert not notify_path.exists()


@pytest.mark.asyncio
async def test_send_restart_notification_allows_identityless_authorized_group(
    tmp_path, monkeypatch
):
    """Chat-scoped authorization supports group markers without a user ID."""
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setenv("TELEGRAM_GROUP_ALLOWED_CHATS", "-100123")
    notify_path = tmp_path / ".restart_notify.json"
    notify_path.write_text(json.dumps({
        "platform": "telegram",
        "chat_id": "-100123",
        "chat_type": "group",
    }))

    runner, adapter = make_restart_runner()
    real_authorize = gateway_run.GatewayRunner._is_user_authorized.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._is_user_authorized = MagicMock(wraps=real_authorize)
    adapter.send = AsyncMock(return_value=SendResult(success=True, message_id="m-1"))

    assert await runner._send_restart_notification() == ("telegram", "-100123", None)
    checked_source = runner._is_user_authorized.call_args.args[0]
    assert checked_source.chat_id == "-100123"
    assert checked_source.user_id is None
    assert checked_source.chat_type == "group"
    adapter.send.assert_called_once()
    assert not notify_path.exists()


@pytest.mark.asyncio
async def test_send_restart_notification_rejects_identityless_unauthorized_group(
    tmp_path, monkeypatch
):
    """An identity-less marker still requires chat-scoped authorization."""
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setenv("TELEGRAM_GROUP_ALLOWED_CHATS", "-100999")
    notify_path = tmp_path / ".restart_notify.json"
    notify_path.write_text(json.dumps({
        "platform": "telegram",
        "chat_id": "-100123",
        "chat_type": "group",
    }))

    runner, adapter = make_restart_runner()
    real_authorize = gateway_run.GatewayRunner._is_user_authorized.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._is_user_authorized = MagicMock(wraps=real_authorize)
    adapter.send = AsyncMock()

    assert await runner._send_restart_notification() is None
    checked_source = runner._is_user_authorized.call_args.args[0]
    assert checked_source.user_id is None
    adapter.send.assert_not_called()
    assert not notify_path.exists()


@pytest.mark.asyncio
async def test_send_restart_notification_skips_unauthorized_marker(tmp_path, monkeypatch):
    """Current markers are re-authorized by requester user_id, not chat_id."""
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    notify_path = tmp_path / ".restart_notify.json"
    notify_path.write_text(json.dumps({
        "platform": "telegram",
        "chat_id": "channel-42",
        "user_id": "user-99",
        "chat_type": "group",
    }))

    runner, adapter = make_restart_runner()
    runner._is_user_authorized = MagicMock(return_value=False)
    adapter.send = AsyncMock()

    assert await runner._send_restart_notification() is None
    checked_source = runner._is_user_authorized.call_args.args[0]
    assert checked_source.chat_id == "channel-42"
    assert checked_source.user_id == "user-99"
    assert checked_source.chat_type == "group"
    adapter.send.assert_not_called()
    assert not notify_path.exists()


@pytest.mark.asyncio
async def test_send_restart_notification_skips_when_authorization_raises(
    tmp_path, monkeypatch
):
    """Authorization failures fail closed instead of sending the ping."""
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    notify_path = tmp_path / ".restart_notify.json"
    notify_path.write_text(json.dumps({
        "platform": "telegram",
        "chat_id": "42",
        "user_id": "u1",
        "chat_type": "dm",
    }))

    runner, adapter = make_restart_runner()
    runner._is_user_authorized = MagicMock(side_effect=RuntimeError("auth boom"))
    adapter.send = AsyncMock()

    assert await runner._send_restart_notification() is None
    adapter.send.assert_not_called()
    assert not notify_path.exists()


_CROSS_PROFILE_ENV = (
    "TELEGRAM_ALLOWED_USERS",
    "TELEGRAM_GROUP_ALLOWED_USERS",
    "TELEGRAM_GROUP_ALLOWED_CHATS",
    "GATEWAY_ALLOWED_USERS",
    "GATEWAY_ALLOW_ALL_USERS",
    "TELEGRAM_ALLOW_ALL_USERS",
)


def _write_side_marker(path: Path, *, chat_type: str | None = "dm") -> None:
    payload = {
        "platform": "telegram",
        "chat_id": "42",
        "user_id": "42",
        "profile": "side",
    }
    if chat_type is not None:
        payload["chat_type"] = chat_type
    path.write_text(json.dumps(payload), encoding="utf-8")


def _register_side_adapter(runner) -> RestartTestAdapter:
    adapter = RestartTestAdapter()
    runner._profile_adapters["side"] = {Platform.TELEGRAM: adapter}
    return adapter


@pytest.fixture
def secondary_restart_profile(tmp_path, monkeypatch):
    """Launch profile allowlists user 7; profile ``side`` allowlists user 42 and owns a down bot."""
    from agent import secret_scope
    from gateway.pairing import PairingStore
    from hermes_cli.profiles import get_profile_dir

    home = tmp_path / "hh"
    side = home / "profiles" / "side"
    side.mkdir(parents=True)
    (home / ".env").write_text("TELEGRAM_ALLOWED_USERS=7\n", encoding="utf-8")
    (side / ".env").write_text("TELEGRAM_ALLOWED_USERS=42\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    for key in _CROSS_PROFILE_ENV:
        monkeypatch.delenv(key, raising=False)
    prev = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)

    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = GatewayConfig(
        multiplex_profiles=True,
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")},
    )
    runner._primary_profile_name = "default"
    runner._profile_bot_platforms = {"side": {Platform.TELEGRAM}}
    primary = RestartTestAdapter()
    runner.adapters = {Platform.TELEGRAM: primary}
    runner._profile_adapters = {"side": {}}
    runner.pairing_store = PairingStore(profile="default")
    runner.pairing_stores = {}

    def _profile_dir(name):
        if name == "side":
            return side
        return get_profile_dir(name)

    try:
        with patch("hermes_cli.profiles.get_profile_dir", side_effect=_profile_dir):
            yield SimpleNamespace(
                runner=runner, home=home, side=side, primary=primary,
                notify=home / ".restart_notify.json",
            )
    finally:
        secret_scope.set_multiplex_active(prev)


@pytest.mark.asyncio
async def test_offline_secondary_keeps_allowlisted_marker_until_reconnect(
    secondary_restart_profile,
):
    """User 42 is allowed only by the secondary profile. While its adapter is down the
    boot pass must not authorize against the launch profile, and the reconnect replay
    sends that marker once."""
    rig = secondary_restart_profile
    _write_side_marker(rig.notify)

    assert await rig.runner._send_restart_notification() is None
    assert rig.notify.exists()
    assert rig.primary.sent == []

    side = _register_side_adapter(rig.runner)
    await rig.runner._replay_restart_notices()
    assert [chat_id for chat_id, _content, _metadata in side.sent_calls] == ["42"]
    assert rig.primary.sent == []
    assert not rig.notify.exists()

    await rig.runner._replay_restart_notices()
    assert len(side.sent_calls) == 1


@pytest.mark.asyncio
async def test_offline_secondary_consumes_marker_missing_chat_type(
    secondary_restart_profile,
):
    """A marker with no chat_type is still consumed while the secondary adapter is down."""
    rig = secondary_restart_profile
    _write_side_marker(rig.notify, chat_type=None)

    assert await rig.runner._send_restart_notification() is None
    assert not rig.notify.exists()
    assert rig.primary.sent == []


@pytest.mark.asyncio
async def test_reconnect_replay_drops_requester_removed_from_secondary_allowlist(
    secondary_restart_profile,
):
    """After the secondary adapter is back, a requester removed from its allowlist is not
    sent and the kept marker is consumed."""
    rig = secondary_restart_profile
    _write_side_marker(rig.notify)
    assert await rig.runner._send_restart_notification() is None
    assert rig.notify.exists()

    side = _register_side_adapter(rig.runner)
    (rig.side / ".env").write_text("TELEGRAM_ALLOWED_USERS=99\n", encoding="utf-8")
    await rig.runner._replay_restart_notices()

    assert side.sent == []
    assert rig.primary.sent == []
    assert not rig.notify.exists()


def _capture_authorized_source(runner):
    """Wrap the real authorization check, returning the mock that records each checked source."""
    real_authorize = gateway_run.GatewayRunner._is_user_authorized.__get__(
        runner, gateway_run.GatewayRunner
    )
    runner._is_user_authorized = MagicMock(wraps=real_authorize)
    return runner._is_user_authorized


@pytest.fixture
def shared_bot_satellite_profile(tmp_path, monkeypatch):
    """Primary bot allows user 777; profile ``ops`` is a shared-bot satellite routed from it
    (empty allowlist, no bot of its own) — the ``test_multiplex_routing_authz`` mux shape."""
    from agent import secret_scope
    from gateway.pairing import PairingStore
    from gateway.profile_routing import parse_profile_routes

    home = tmp_path / "hh"
    (home / "profiles" / "ops").mkdir(parents=True)
    (home / ".env").write_text("TELEGRAM_ALLOWED_USERS=777\n", encoding="utf-8")
    (home / "profiles" / "ops" / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    for key in (*_CROSS_PROFILE_ENV, "GATEWAY_ALLOWED_USERS"):
        monkeypatch.delenv(key, raising=False)
    prev = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)

    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = GatewayConfig(
        multiplex_profiles=True,
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")},
    )
    runner.config.profile_routes = parse_profile_routes(
        [{"name": "admin-dm", "platform": "telegram", "profile": "ops", "chat_id": "777"}])
    runner._primary_profile_name = "default"
    primary = RestartTestAdapter()
    runner.adapters = {Platform.TELEGRAM: primary}
    runner._profile_adapters = {"ops": {}}
    runner.pairing_store = PairingStore(profile="default")
    runner.pairing_stores = {}

    def _profile_dir(name):
        if name == "ops":
            return home / "profiles" / "ops"
        return home

    served = [("default", home), ("ops", home / "profiles" / "ops")]
    try:
        with patch("hermes_cli.profiles.get_profile_dir", side_effect=_profile_dir), \
                patch("hermes_cli.profiles.profiles_to_serve", return_value=served), \
                patch("hermes_cli.profiles.profile_exists", return_value=True):
            yield SimpleNamespace(
                runner=runner, home=home, primary=primary,
                notify=home / ".restart_notify.json",
            )
    finally:
        secret_scope.set_multiplex_active(prev)


@pytest.mark.asyncio
async def test_old_marker_shared_bot_satellite_reauthorizes_via_primary_bot(
    shared_bot_satellite_profile,
):
    """An OLD marker (runtime ``profile=ops`` only, no ``transport_profile``) for a chat the
    primary bot routed to the bot-less satellite ``ops``: user 777 is in the PRIMARY bot's
    allowlist, ``ops`` has none. Delivery borrows the primary adapter as before, and
    re-authorization follows that adapter's owner (the primary), so the notice still sends."""
    rig = shared_bot_satellite_profile
    authorize = _capture_authorized_source(rig.runner)
    rig.notify.write_text(json.dumps({
        "platform": "telegram",
        "chat_id": "777",
        "chat_type": "dm",
        "user_id": "777",
        "profile": "ops",
    }), encoding="utf-8")

    assert await rig.runner._send_restart_notification() == ("telegram", "777", None)
    assert [chat_id for chat_id, _c, _m in rig.primary.sent_calls] == ["777"]
    assert not rig.notify.exists()
    checked_source = authorize.call_args.args[0]
    assert checked_source.profile == "ops"  # runtime retained
    from gateway.session_identity import identity_of
    identity = identity_of(checked_source)
    assert identity is None or identity.transport_profile == "default"


@pytest.mark.asyncio
async def test_named_bot_routes_runtime_to_default_only_named_bot_online(
    secondary_restart_profile,
):
    """The marker ROUTED to runtime ``default`` but RECEIVED by the named ``side`` bot:
    delivery and re-authorization go through ``side`` (its allowlist admits user 42, the
    default profile's does not), while ``source.profile`` keeps the runtime ``default``."""
    rig = secondary_restart_profile
    side = _register_side_adapter(rig.runner)
    rig.runner.adapters = {}  # only the named bot is online; the primary bot is down
    rig.runner._resolve_profile_home_for_source = lambda source: rig.home
    authorize = _capture_authorized_source(rig.runner)
    rig.notify.write_text(json.dumps({
        "platform": "telegram",
        "chat_id": "42",
        "chat_type": "dm",
        "user_id": "42",
        "profile": "default",
        "transport_profile": "side",
    }), encoding="utf-8")

    assert await rig.runner._send_restart_notification() == ("telegram", "42", None)
    assert [chat_id for chat_id, _c, _m in side.sent_calls] == ["42"]
    assert rig.primary.sent == []
    assert not rig.notify.exists()
    checked_source = authorize.call_args.args[0]
    assert checked_source.profile == "default"  # the runtime the turn ran under, retained
    assert checked_source.user_id == "42"


@pytest.mark.asyncio
async def test_old_marker_without_transport_profile_falls_back_to_profile_bot(
    secondary_restart_profile,
):
    """A marker written before ``transport_profile`` existed still answers through the
    ``profile`` bot named on it, never the default profile's."""
    rig = secondary_restart_profile
    side = _register_side_adapter(rig.runner)
    rig.runner._resolve_profile_home_for_source = lambda source: rig.home
    _capture_authorized_source(rig.runner)
    _write_side_marker(rig.notify)  # profile="side", no transport_profile

    assert await rig.runner._send_restart_notification() == ("telegram", "42", None)
    assert [chat_id for chat_id, _c, _m in side.sent_calls] == ["42"]
    assert rig.primary.sent == []
    assert not rig.notify.exists()


def _relay_now_native_runner(tmp_path, monkeypatch, *, slack_allowed: bool):
    """A Relay-delivered /restart marker whose logical platform now resolves to a native adapter."""
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.delenv("GATEWAY_ALLOW_ALL_USERS", raising=False)
    if slack_allowed:
        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U123")
    else:
        monkeypatch.delenv("SLACK_ALLOWED_USERS", raising=False)
    notify_path = tmp_path / ".restart_notify.json"
    notify_path.write_text(json.dumps({
        "platform": "slack",
        "chat_id": "D123",
        "chat_type": "dm",
        "user_id": "U123",
        "scope_id": "T123",
        "delivered_via_upstream_relay": True,
    }), encoding="utf-8")

    runner, _unused = make_restart_runner()
    from gateway.pairing import PairingStore
    runner.pairing_store = PairingStore(profile="default")  # empty store really denies
    native = RestartTestAdapter()
    relay = MagicMock()
    relay.fronts_platform.side_effect = lambda platform: platform == Platform.SLACK
    relay.send_for_platform = AsyncMock(return_value=SendResult(success=True, message_id="r"))
    runner.adapters = {Platform.SLACK: native, Platform.RELAY: relay}
    runner.config.platforms = {
        Platform.RELAY: PlatformConfig(enabled=True),
        Platform.SLACK: PlatformConfig(enabled=True),
    }
    return runner, native, relay, notify_path, _capture_authorized_source(runner)


@pytest.mark.asyncio
async def test_relay_marker_to_native_reauthorizes_locally_and_sends(tmp_path, monkeypatch):
    """Native Slack now allows U123: the marker sends through the native adapter, actual local
    authorization ran with no relay delegation, and no user_id/scope_id metadata crosses."""
    runner, native, relay, notify_path, authorize = _relay_now_native_runner(
        tmp_path, monkeypatch, slack_allowed=True)

    assert await runner._send_restart_notification() == ("slack", "D123", None)
    authorize.assert_called_once()
    checked_source = authorize.call_args.args[0]
    assert checked_source.delivered_via_upstream_relay is False
    assert checked_source.user_id == "U123"
    relay.send_for_platform.assert_not_awaited()
    assert [chat_id for chat_id, _c, _m in native.sent_calls] == ["D123"]
    sent_metadata = native.sent_calls[0][2] or {}
    assert "user_id" not in sent_metadata
    assert "scope_id" not in sent_metadata
    assert not notify_path.exists()


@pytest.mark.asyncio
async def test_relay_marker_to_native_reauthorizes_locally_and_consumes(tmp_path, monkeypatch):
    """Native Slack does NOT allow U123: the local check refuses, nothing sends on either
    transport, and the marker is consumed (the upstream Relay grant does not carry over)."""
    runner, native, relay, notify_path, authorize = _relay_now_native_runner(
        tmp_path, monkeypatch, slack_allowed=False)

    assert await runner._send_restart_notification() is None
    authorize.assert_called_once()
    relay.send_for_platform.assert_not_awaited()
    assert native.sent == []
    assert not notify_path.exists()


def test_restart_notify_payload_persists_transport_profile(tmp_path):
    """The /restart writer persists the RECEIVING bot (``transport_profile_of``) next to the
    runtime ``profile``, so the next process answers through the bot that received the chat."""
    from gateway.session_identity import restore_identity
    from gateway.slash_commands import _restart_notify_payload

    runner, _adapter = make_restart_runner()
    runner.config.multiplex_profiles = True
    runner._primary_profile_name = "default"
    runner._resolve_profile_home_for_source = lambda source: tmp_path
    source = make_restart_source(chat_id="42")
    source.profile = "default"
    restore_identity(source, runner=runner, transport_profile="side")
    event = MessageEvent(text="/restart", message_type=MessageType.TEXT, source=source, message_id="m9")

    payload = _restart_notify_payload(event)

    assert payload["transport_profile"] == "side"
    assert payload["profile"] == "default"


def test_restart_notify_payload_omits_transport_profile_without_identity():
    """No resolved identity (standalone gateway) → no ``transport_profile`` key, as before."""
    from gateway.slash_commands import _restart_notify_payload

    source = make_restart_source(chat_id="42")
    event = MessageEvent(text="/restart", message_type=MessageType.TEXT, source=source, message_id="m9")

    assert "transport_profile" not in _restart_notify_payload(event)
