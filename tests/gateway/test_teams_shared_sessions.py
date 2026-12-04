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
    ) == "[User alice | Teams AAD ID <alice>] hello"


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


def test_telegram_still_uses_global_group_policy():
    config = _config({"group_sessions_per_user": False})
    alice = _source(user_id="alice", platform=TELEGRAM)
    bob = _source(user_id="bob", platform=TELEGRAM)

    assert session_isolation_policy(alice, config) == (True, False)
    assert build_session_key(alice, *session_isolation_policy(alice, config)) != build_session_key(
        bob, *session_isolation_policy(bob, config)
    )
