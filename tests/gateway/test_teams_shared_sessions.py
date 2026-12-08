import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.session import (
    SessionSource,
    build_session_key,
    label_shared_sender,
    session_isolation_policy,
)

TEAMS = Platform("teams")
TELEGRAM = Platform("telegram")


def _source(*, user_id: str, chat_type: str = "group", thread_id: str | None = None, platform=TEAMS):
    return SessionSource(
        platform=platform,
        chat_id=f"dm-{user_id}" if chat_type == "dm" else "chat-1",
        chat_type=chat_type,
        user_id=user_id,
        user_name=f"User {user_id}",
        thread_id=thread_id,
    )


def _config(extra=None, *, group_sessions_per_user=True, thread_sessions_per_user=False):
    return GatewayConfig(
        group_sessions_per_user=group_sessions_per_user,
        thread_sessions_per_user=thread_sessions_per_user,
        platforms={TEAMS: PlatformConfig(enabled=True, extra=extra or {})},
    )


def test_teams_extra_settings_parse_and_override_global_defaults():
    config = GatewayConfig.from_dict({
        "group_sessions_per_user": True,
        "thread_sessions_per_user": True,
        "platforms": {"teams": {"enabled": True, "extra": {
            "group_sessions_per_user": False,
            "thread_sessions_per_user": False,
        }}},
    })

    assert config.platforms[TEAMS].extra == {
        "group_sessions_per_user": False,
        "thread_sessions_per_user": False,
    }
    assert session_isolation_policy(_source(user_id="a"), config) == (False, False)


def test_teams_group_chat_shares_but_dm_stays_per_person():
    config = _config()
    alice = _source(user_id="alice")
    bob = _source(user_id="bob")
    alice_dm = _source(user_id="alice", chat_type="dm")
    bob_dm = _source(user_id="bob", chat_type="dm")

    assert build_session_key(alice, *session_isolation_policy(alice, config)) == build_session_key(
        bob, *session_isolation_policy(bob, config)
    )
    assert build_session_key(alice_dm, *session_isolation_policy(alice_dm, config)) != build_session_key(
        bob_dm, *session_isolation_policy(bob_dm, config)
    )
    group, thread = session_isolation_policy(alice, config)
    assert label_shared_sender(
        alice, "hello", group_sessions_per_user=group, thread_sessions_per_user=thread
    ) == "[User alice] hello"


@pytest.mark.asyncio
async def test_shared_group_key_does_not_bypass_per_sender_admission(monkeypatch):
    from gateway.run_inbound import GatewayInboundMixin
    from gateway.platforms.event import MessageEvent, MessageType

    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "gateway.run", SimpleNamespace(_is_slack_ignored_channel=lambda *args: False))
    config = _config()
    alice, bob = _source(user_id="alice"), _source(user_id="bob")
    assert build_session_key(alice, *session_isolation_policy(alice, config)) == build_session_key(
        bob, *session_isolation_policy(bob, config))
    runner = object.__new__(type("AdmissionRunner", (GatewayInboundMixin,), {}))
    runner.config = config
    runner._hm_pre_gateway_dispatch_hook = lambda event, source: _async_identity(event)
    runner._authorization_home_for_source = lambda source: None
    runner._is_user_authorized_for_source = lambda source: source.user_id == "alice"
    runner._admit_bot_message_for_source = lambda source: True
    runner._admit_bot_chain = lambda event: True
    runner._scale_to_zero_note_real_inbound = lambda: None
    admitted = await runner._hm_admit_event(MessageEvent(source=alice, text="hi", message_type=MessageType.TEXT))
    rejected = await runner._hm_admit_event(MessageEvent(source=bob, text="hi", message_type=MessageType.TEXT))
    assert admitted is not None and admitted[1].user_id == "alice"
    assert rejected is None


async def _async_identity(event):
    return event


def test_teams_channel_threads_share_by_default_and_can_be_isolated():
    alice = _source(user_id="alice", thread_id="thread-1")
    bob = _source(user_id="bob", thread_id="thread-1")

    shared_config = _config()
    assert build_session_key(alice, *session_isolation_policy(alice, shared_config)) == build_session_key(
        bob, *session_isolation_policy(bob, shared_config)
    )

    isolated_config = _config({"thread_sessions_per_user": True})
    assert build_session_key(alice, *session_isolation_policy(alice, isolated_config)) != build_session_key(
        bob, *session_isolation_policy(bob, isolated_config)
    )


def test_non_teams_thread_isolation_remains_gated_by_global_group_setting():
    config = GatewayConfig(group_sessions_per_user=False, thread_sessions_per_user=True)
    alice = _source(user_id="alice", thread_id="thread-1", platform=TELEGRAM)
    bob = _source(user_id="bob", thread_id="thread-1", platform=TELEGRAM)

    assert session_isolation_policy(alice, config) == (False, True)
    assert build_session_key(alice, False, True) == build_session_key(bob, False, True)

    from session_rules.route_entries import Platform as RoutePlatform
    from session_rules.route_entries import SessionSource as RouteSource
    from session_rules.route_entries import build_session_key as route_build_session_key

    route_alice = RouteSource(platform=RoutePlatform.TELEGRAM, chat_id="chat-1", chat_type="group",
                              thread_id="thread-1", user_id="alice")
    route_bob = RouteSource(platform=RoutePlatform.TELEGRAM, chat_id="chat-1", chat_type="group",
                            thread_id="thread-1", user_id="bob")
    assert route_build_session_key(route_alice, False, True) == route_build_session_key(route_bob, False, True)


def test_telegram_still_uses_global_group_policy():
    config = _config({"group_sessions_per_user": False})
    alice = _source(user_id="alice", platform=TELEGRAM)
    bob = _source(user_id="bob", platform=TELEGRAM)

    assert session_isolation_policy(alice, config) == (True, False)
    assert build_session_key(alice, *session_isolation_policy(alice, config)) != build_session_key(
        bob, *session_isolation_policy(bob, config)
    )


def test_teams_aad_identity_stays_out_of_persisted_sender_text():
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.run_inbound import GatewayInboundMixin

    aad = "11111111-2222-3333-4444-555555555555"
    source = _source(user_id=aad)
    source.user_name = "Jane Doe"
    event = MessageEvent(source=source, text="hello", message_type=MessageType.TEXT)
    runner = object.__new__(type("InboundRunner", (GatewayInboundMixin,), {}))
    runner.config = _config()

    persisted_text = runner._prefix_inbound_sender_context(event, source, event.text)

    assert source.user_id == aad  # retained for authorization/routing
    assert aad not in persisted_text
    assert "Jane Doe" in persisted_text
