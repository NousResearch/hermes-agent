"""Tests for gateway /yolo session scoping."""

import os
from types import SimpleNamespace

import pytest

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_context import _SESSION_ACTOR_ID
from approval.context import reset_current_session_key, set_current_session_key
from approval.gate import (
    check_dangerous_command, clear_session, disable_session_yolo, enable_session_yolo,
    enable_session_yolo_for_actor, is_session_yolo_enabled, session_yolo_actors,
    is_session_yolo_enabled_for_actor,
)


@pytest.fixture(autouse=True)
def _clean_yolo_state(monkeypatch):
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    disable_session_yolo("agent:main:telegram:dm:chat-a")
    disable_session_yolo("agent:main:telegram:dm:chat-b")
    yield
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    disable_session_yolo("agent:main:telegram:dm:chat-a")
    disable_session_yolo("agent:main:telegram:dm:chat-b")


def _make_runner():
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.session_store = None
    runner.config = None
    return runner


def _make_event(
    chat_id: str,
    *,
    user_id: str | None = None,
    chat_type: str = "dm",
    thread_id: str | None = None,
) -> MessageEvent:
    source = SessionSource(
        platform=Platform.TELEGRAM,
        user_id=user_id or f"user-{chat_id}",
        chat_id=chat_id,
        user_name="tester",
        chat_type=chat_type,
        thread_id=thread_id,
    )
    return MessageEvent(text="/yolo", source=source)


@pytest.mark.asyncio
async def test_yolo_command_toggles_only_current_session(monkeypatch):
    runner = _make_runner()

    event_a = _make_event("chat-a")
    session_a = runner._session_key_for_source(event_a.source)
    session_b = runner._session_key_for_source(_make_event("chat-b").source)

    await runner._handle_yolo_command(event_a)

    assert is_session_yolo_enabled(session_a) is True
    assert is_session_yolo_enabled(session_b) is False
    assert os.environ.get("HERMES_YOLO_MODE") is None

    await runner._handle_yolo_command(event_a)

    assert is_session_yolo_enabled(session_a) is False
    assert os.environ.get("HERMES_YOLO_MODE") is None


def test_launch_yolo_revocation_survives_the_next_turn(monkeypatch):
    """`hermes chat --yolo` seeds the bypass once; a later `/yolo` off is not re-enabled per turn."""
    from types import SimpleNamespace
    from gateway import session_policy
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext

    runner = _make_runner()
    source = SessionSource(platform=Platform.LOCAL, chat_id="launch-yolo", user_id="u", chat_type="dm")
    key = "agent:main:local:dm:launch-yolo"
    monkeypatch.setattr(session_policy, "policy_for_source",
                        lambda _runner, _source: SimpleNamespace(yolo=True, platform="cli", max_turns=5,
                                                                        skills_prompt=None, ignore_user_config=False))

    def _stop(**_kw):
        raise RuntimeError("stop after the yolo seam")
    runner._resolve_session_agent_runtime = _stop
    runner._pre_agent_fallback_notice = None
    runner._get_system_prompt_for_channel = lambda *a, **k: ""

    def turn():
        TurnRunner(runner, TurnContext(source=source, session_key=key))._run_sync_scoped()

    try:
        turn()
        assert is_session_yolo_enabled(key) is True
        disable_session_yolo(key)
        turn()
        assert is_session_yolo_enabled(key) is False
    finally:
        from approval.gate import clear_session
        clear_session(key)


@pytest.mark.asyncio
async def test_yolo_survives_gateway_restart_and_dies_at_session_boundary(tmp_path):
    """/yolo is persisted on the routing entry: a fresh process re-arms it on the next turn, and a
    conversation boundary (/new, /resume) clears both copies so a restart cannot revive it."""
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from approval.yolo import restore_session_yolo

    def _runner():
        runner = _make_runner()
        runner.session_store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
        runner.session_store._db = None  # JSON routing index: the restart reads it back from disk
        return runner

    event = _make_event("chat-a")
    first = _runner()
    key = first._session_key_for_source(event.source)
    await first._handle_yolo_command(event)
    assert is_session_yolo_enabled(key) is True

    disable_session_yolo(key)  # a new process starts with an empty in-memory approval set
    second = _runner()
    restore_session_yolo(key, second.session_store.get_or_create_session(event.source).yolo)
    assert is_session_yolo_enabled(key) is True

    second._clear_session_boundary_security_state(key)
    assert is_session_yolo_enabled(key) is False
    third = _runner()
    restore_session_yolo(key, third.session_store.get_or_create_session(event.source).yolo)
    assert is_session_yolo_enabled(key) is False


@pytest.mark.asyncio
async def test_owner_yolo_off_is_not_revived_by_the_persisted_restore(tmp_path):
    """The owner's `config.set key=yolo` (TUI/Desktop/`hermes chat` /yolo) writes the route's persisted
    copy too: switching off a persisted /yolo must not be re-armed by the next turn's restore."""
    from types import SimpleNamespace
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_busy_controls import busy_config
    from approval.yolo import restore_session_yolo

    runner = _make_runner()
    runner.session_store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    runner.session_store._db = None
    event = _make_event("chat-a")
    key = runner._session_key_for_source(event.source)
    await runner._handle_yolo_command(event)
    authority = SimpleNamespace(authorize=lambda *_a: None, profile_id=str(tmp_path), runner=runner,
                                sessions={"sid": SimpleNamespace(route=key, source=event.source)})
    connection, ref = SimpleNamespace(actor="a", authority=authority), SimpleNamespace(session_id="sid")

    off = await busy_config(connection, ref, {"session_id": "sid", "key": "yolo", "value": "0"}, write=True)
    assert off["value"] == "0" and is_session_yolo_enabled(key) is False
    restore_session_yolo(key, runner.session_store.get_or_create_session(event.source).yolo)
    assert is_session_yolo_enabled(key) is False


@pytest.mark.parametrize("secondary_profile", [False, True])
@pytest.mark.asyncio
async def test_yolo_command_rechecks_admin_at_side_effect_boundary(secondary_profile):
    runner = _make_runner()
    runner.config = SimpleNamespace(
        platforms={
            Platform.TELEGRAM: SimpleNamespace(
                extra={
                    "allow_admin_from": ["admin-1"],
                    "user_allowed_commands": ["yolo"],
                }
            )
        }
    )

    if secondary_profile:
        runner._primary_profile_name = "primary"
        runner._profile_configs = {"beta": runner.config}
        runner.config = SimpleNamespace(multiplex_profiles=True, platforms={})

    user_event = _make_event("chat-a", user_id="user-1")
    if secondary_profile:
        user_event.source.profile = "beta"
    user_session = runner._session_key_for_source(user_event.source)
    assert runner._check_slash_access(user_event.source, "yolo") is None

    denied = await runner._handle_yolo_command(user_event)

    assert "admin" in denied.lower()
    assert is_session_yolo_enabled(user_session) is False

    admin_event = _make_event("chat-b", user_id="admin-1")
    if secondary_profile:
        admin_event.source.profile = "beta"
    admin_session = runner._session_key_for_source(admin_event.source)
    enabled = await runner._handle_yolo_command(admin_event)

    assert "ON" in enabled
    assert is_session_yolo_enabled(admin_session) is True


@pytest.mark.parametrize(
    ("chat_type", "thread_id", "group_per_user", "thread_per_user"),
    [
        ("group", None, False, False),
        ("thread", "topic-1", True, False),
        ("thread", "topic-1", False, True),
    ],
)
@pytest.mark.asyncio
async def test_yolo_command_scopes_bypass_to_sender_in_shared_sessions(
    monkeypatch, chat_type, thread_id, group_per_user, thread_per_user
):
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    runner = _make_runner()
    runner.config = SimpleNamespace(
        group_sessions_per_user=group_per_user,
        thread_sessions_per_user=thread_per_user,
        platforms={
            Platform.TELEGRAM: SimpleNamespace(
                extra={
                    "group_allow_admin_from": ["admin-1"],
                    "group_user_allowed_commands": ["yolo"],
                }
            )
        },
    )
    admin_event = _make_event(
        "shared-chat", user_id="admin-1", chat_type=chat_type, thread_id=thread_id
    )
    member_event = _make_event(
        "shared-chat", user_id="member-1", chat_type=chat_type, thread_id=thread_id
    )
    shared_session = runner._session_key_for_source(admin_event.source)
    assert runner._session_key_for_source(member_event.source) == shared_session

    try:
        response = await runner._handle_yolo_command(admin_event)
        assert "ON" in response
        # Never the whole-session bypass: only admin-1's own turns get it.
        assert is_session_yolo_enabled(shared_session) is False
        assert session_yolo_actors(shared_session) == frozenset({"admin-1"})

        # The admin's own turn bypasses approvals...
        actor_token = _SESSION_ACTOR_ID.set("admin-1")
        try:
            token = set_current_session_key(shared_session)
            try:
                allowed = check_dangerous_command(
                    "rm -rf /tmp/hermes-yolo-shared-session",
                    "local",
                    approval_callback=lambda *args: "deny",
                )
            finally:
                reset_current_session_key(token)
        finally:
            _SESSION_ACTOR_ID.reset(actor_token)
        assert allowed["approved"] is True

        # ...while another member's turn in the same shared session still asks.
        actor_token = _SESSION_ACTOR_ID.set("member-1")
        try:
            token = set_current_session_key(shared_session)
            try:
                denied = check_dangerous_command(
                    "rm -rf /tmp/hermes-yolo-shared-session",
                    "local",
                    approval_callback=lambda *args: "deny",
                )
            finally:
                reset_current_session_key(token)
        finally:
            _SESSION_ACTOR_ID.reset(actor_token)
        assert denied["approved"] is False

        # The member cannot turn their own bypass on (not an admin of this chat scope).
        member_response = await runner._handle_yolo_command(member_event)
        assert "admin" in member_response.lower()
        assert session_yolo_actors(shared_session) == frozenset({"admin-1"})
    finally:
        clear_session(shared_session)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["ntfy", "a2a"])
async def test_yolo_command_rejects_broadcast_sources_that_report_dm(platform):
    dynamic_platform = Platform(platform)
    runner = _make_runner()
    runner.config = SimpleNamespace(
        platforms={
            dynamic_platform: SimpleNamespace(extra={"allow_admin_from": ["admin-1"]})
        }
    )
    event = MessageEvent(
        text="/yolo",
        source=SessionSource(
            platform=dynamic_platform,
            user_id="admin-1",
            chat_id="shared-topic",
            chat_type="dm",
        ),
    )
    session_key = runner._session_key_for_source(event.source)

    try:
        response = await runner._handle_yolo_command(event)

        assert "shared" in response.lower()
        assert is_session_yolo_enabled(session_key) is False
    finally:
        disable_session_yolo(session_key)


@pytest.mark.parametrize("source", [
    # A participant-less group message keys the whole chat: no sender to scope a bypass to.
    SessionSource(platform=Platform.TELEGRAM, chat_id="g1", chat_type="group"),
    # A webhook route: one fixed sender id for whoever holds the route secret.
    SessionSource(platform=Platform.WEBHOOK, chat_id="webhook:r1:d1", chat_type="webhook", user_id="webhook:r1"),
], ids=["no-participant", "webhook"])
@pytest.mark.asyncio
async def test_yolo_command_refuses_shared_key_shapes_without_a_sender(source):
    """A shape with no authenticated single sender cannot scope the bypass, so enabling YOLO is refused."""
    runner = _make_runner()
    key = runner._session_key_for_source(source)
    response = await runner._handle_yolo_command(MessageEvent(text="/yolo", source=source))
    assert "shared" in response.lower() and is_session_yolo_enabled(key) is False


@pytest.mark.parametrize("source", [
    # A Slack group DM keys "dm" but is shared by every member.
    SessionSource(platform=Platform.SLACK, chat_id="G1", chat_type="dm", user_id="admin-1", shared_session=True),
    # A Discord channel message keys on the auto-thread it opens, shared by default.
    SessionSource(platform=Platform.DISCORD, chat_id="c1", chat_type="group", user_id="admin-1",
                  prospective_thread_id="t1"),
], ids=["slack-group-dm", "discord-auto-thread"])
@pytest.mark.asyncio
async def test_yolo_command_scopes_authenticated_shared_key_shapes(source):
    """An authenticated sender in a shared key shape gets a sender-scoped bypass, never session-wide."""
    runner = _make_runner()
    key = runner._session_key_for_source(source)
    try:
        response = await runner._handle_yolo_command(MessageEvent(text="/yolo", source=source))
        assert "ON" in response
        assert is_session_yolo_enabled(key) is False
        assert session_yolo_actors(key) == frozenset({"admin-1"})
        assert is_session_yolo_enabled_for_actor(key, "admin-1") is True
        assert is_session_yolo_enabled_for_actor(key, "member-1") is False
    finally:
        clear_session(key)


@pytest.mark.asyncio
async def test_shared_actor_yolo_persists_restores_and_clears_at_boundary(tmp_path):
    """A shared-session /yolo is persisted per sender on the routing entry, survives a real disk round
    trip into a freshly opened store (the restart path), and dropped from both copies at a boundary."""
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from approval.yolo import restore_gateway_yolo

    runner = _make_runner()
    runner.session_store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    runner.session_store._db = None  # JSON routing index: a restart reads it back from disk
    runner.config = SimpleNamespace(group_sessions_per_user=True, thread_sessions_per_user=False, platforms={})
    admin_event = _make_event("shared-chat", user_id="admin-1", chat_type="channel", thread_id="topic-1")
    member_event = _make_event("shared-chat", user_id="member-1", chat_type="channel", thread_id="topic-1")
    key = runner._session_key_for_source(admin_event.source)
    assert runner._session_key_for_source(member_event.source) == key

    await runner._handle_yolo_command(admin_event)
    written = runner.session_store.get_or_create_session(admin_event.source)
    assert written.yolo is not True and written.yolo_actors == ["admin-1"]

    # A fresh process: reopen the SAME directory with a new store, never reusing the written entry.
    reopened = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    reopened._db = None
    restored_entry = reopened.lookup_by_session_key(key) or reopened.get_or_create_session(admin_event.source)
    assert restored_entry.yolo is not True and restored_entry.yolo_actors == ["admin-1"]

    clear_session(key)  # the fresh process starts with an empty in-memory state
    restore_gateway_yolo(key, restored_entry.yolo, persisted_actors=restored_entry.yolo_actors)
    assert is_session_yolo_enabled(key) is False
    assert is_session_yolo_enabled_for_actor(key, "admin-1") is True
    assert is_session_yolo_enabled_for_actor(key, "member-1") is False

    runner._clear_session_boundary_security_state(key)
    assert session_yolo_actors(key) == frozenset()
    after = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    after._db = None
    cleared_entry = after.lookup_by_session_key(key) or after.get_or_create_session(admin_event.source)
    assert cleared_entry.yolo_actors == [] and cleared_entry.yolo is not True


@pytest.mark.asyncio
async def test_shared_actor_toggle_reconciles_a_legacy_session_wide_grant(tmp_path):
    """A persisted whole-session ``yolo=True`` (a grant predating sender scoping) must not survive the
    shared session's first /yolo: the revocation is persisted BEFORE the toggle reports success, so a
    restore after restart cannot revive the session-wide bypass over the sender-scoped one."""
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from approval.yolo import restore_gateway_yolo

    runner = _make_runner()
    store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    store._db = None
    runner.session_store = store
    runner.config = SimpleNamespace(group_sessions_per_user=True, thread_sessions_per_user=False, platforms={})
    admin_event = _make_event("shared-chat", user_id="admin-1", chat_type="channel", thread_id="topic-1")
    key = runner._session_key_for_source(admin_event.source)

    try:
        store.get_or_create_session(admin_event.source)
        assert store.set_session_yolo(key, True) is not False  # legacy whole-session grant on disk

        response = await runner._handle_yolo_command(admin_event)
        assert "ON" in response
        assert session_yolo_actors(key) == frozenset({"admin-1"})

        persisted = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
        persisted._db = None
        restored_entry = persisted.lookup_by_session_key(key) or persisted.get_or_create_session(admin_event.source)
        assert restored_entry.yolo is not True  # reconciled: the legacy grant died with this toggle
        assert restored_entry.yolo_actors == ["admin-1"]

        clear_session(key)
        restore_gateway_yolo(key, restored_entry.yolo, persisted_actors=restored_entry.yolo_actors)
        assert is_session_yolo_enabled(key) is False  # a restart cannot revive the session-wide bypass
        assert is_session_yolo_enabled_for_actor(key, "admin-1") is True
    finally:
        clear_session(key)


@pytest.mark.asyncio
async def test_borrowed_and_mixed_sender_turns_fail_closed_on_attribution(monkeypatch):
    """The gate attributes a turn through ``turn_requester`` (verified live requester), never the raw
    session actor env: an automation wake that runs as the route's last speaker — or a mixed-sender
    turn whose input was folded in from another sender — has no single requester and fails closed,
    while the sender's own un-borrowed turn still gets their bypass."""
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")  # a gateway presence surface: nobody auto-approves below
    from gateway.session_context import _SESSION_TURN_EVENT

    key = "agent:main:test:borrowed-attribution"
    enable_session_yolo_for_actor(key, "admin-1")
    try:
        # Borrowed sender: session_automation marks the wake; the raw actor env still says "admin-1".
        borrowed_token = _SESSION_TURN_EVENT.set(
            SimpleNamespace(_borrowed_sender=True, turn_origin=lambda: None))
        actor_token = _SESSION_ACTOR_ID.set("admin-1")
        key_token = set_current_session_key(key)
        try:
            denied = check_dangerous_command(
                "rm -rf /tmp/hermes-yolo-borrowed", "local", approval_callback=lambda *args: "deny",
            )
        finally:
            reset_current_session_key(key_token)
            _SESSION_ACTOR_ID.reset(actor_token)
            _SESSION_TURN_EVENT.reset(borrowed_token)
        assert denied["approved"] is False

        # Control: the same sender's own turn (not borrowed) keeps their bypass.
        own_token = _SESSION_TURN_EVENT.set(
            SimpleNamespace(_borrowed_sender=False, turn_origin=lambda: None))
        actor_token = _SESSION_ACTOR_ID.set("admin-1")
        key_token = set_current_session_key(key)
        try:
            allowed = check_dangerous_command(
                "rm -rf /tmp/hermes-yolo-borrowed", "local", approval_callback=lambda *args: "deny",
            )
        finally:
            reset_current_session_key(key_token)
            _SESSION_ACTOR_ID.reset(actor_token)
            _SESSION_TURN_EVENT.reset(own_token)
        assert allowed["approved"] is True
    finally:
        clear_session(key)


@pytest.mark.asyncio
async def test_shared_actor_yolo_off_only_clears_that_sender(tmp_path):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    runner = _make_runner()
    runner.session_store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    runner.session_store._db = None
    runner.config = SimpleNamespace(group_sessions_per_user=True, thread_sessions_per_user=False, platforms={})
    admin_event = _make_event("shared-chat", user_id="admin-1", chat_type="channel", thread_id="topic-1")
    key = runner._session_key_for_source(admin_event.source)

    try:
        await runner._handle_yolo_command(admin_event)
        enable_session_yolo_for_actor(key, "member-1")
        assert session_yolo_actors(key) == frozenset({"admin-1", "member-1"})

        response = await runner._handle_yolo_command(admin_event)

        assert "OFF" in response
        assert is_session_yolo_enabled_for_actor(key, "admin-1") is False
        assert is_session_yolo_enabled_for_actor(key, "member-1") is True
        assert session_yolo_actors(key) == frozenset({"member-1"})
    finally:
        clear_session(key)


@pytest.mark.asyncio
async def test_yolo_off_is_never_refused():
    """A bypass already on (set before the guard existed) can be switched off by anyone allowed /yolo."""
    runner = _make_runner()
    runner.config = SimpleNamespace(group_sessions_per_user=False, platforms={
        Platform.TELEGRAM: SimpleNamespace(extra={"group_allow_admin_from": ["admin-1"],
                                                  "group_user_allowed_commands": ["yolo"]})})
    event = _make_event("shared-chat", user_id="member-1", chat_type="group")
    key = runner._session_key_for_source(event.source)
    enable_session_yolo(key)
    response = await runner._handle_yolo_command(event)
    assert "OFF" in response and is_session_yolo_enabled(key) is False


@pytest.mark.asyncio
async def test_yolo_checks_guard_the_direction_actually_written(monkeypatch):
    """A non-admin whose /yolo saw the bypass still on (a concurrent turn-off had saved OFF but not yet
    cleared the live flag) is turning it OFF: the toggle must write OFF, never re-read the flag after
    the clear and turn the bypass back on unchecked."""
    import approval.gate
    runner = _make_runner()
    runner.config = SimpleNamespace(platforms={
        Platform.TELEGRAM: SimpleNamespace(extra={"allow_admin_from": ["admin-1"], "user_allowed_commands": ["yolo"]})})
    event = _make_event("chat-a", user_id="user-1")
    key = runner._session_key_for_source(event.source)
    reads = iter([True])  # the handler's read sees the flag still on; every later read sees it cleared
    real = approval.gate.is_session_yolo_enabled
    monkeypatch.setattr(approval.gate, "is_session_yolo_enabled", lambda k: next(reads, None) or real(k))

    response = await runner._handle_yolo_command(event)

    assert "OFF" in response and real(key) is False
