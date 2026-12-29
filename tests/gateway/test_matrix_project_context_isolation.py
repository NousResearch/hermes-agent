"""Matrix Project A / Project B context-isolation regressions."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import (
    SessionContext,
    SessionEntry,
    SessionSource,
    SessionStore,
    build_session_context_prompt,
    build_session_key,
)
from persistence.conversation.messages import NewMessage

PROJECT_A_ROOM_ID = "!projectA:example.org"
PROJECT_B_ROOM_ID = "!projectB:example.org"
PROJECT_A_NAME = "Project - Project A"
PROJECT_B_NAME = "Project - Project B"
PROJECT_A_TOPIC = "Architecture and deploy plan for Project A"
PROJECT_B_TOPIC = "Migration and branch plan for Project B"
PROJECT_A_ALIAS = "#project-a:example.org"
PROJECT_B_ALIAS = "#project-b:example.org"
SENDER = "@alice:example.org"


def _make_adapter():
    from plugins.platforms.matrix.adapter import MatrixAdapter

    adapter = MatrixAdapter(
        PlatformConfig(
            enabled=True,
            token="test-token",
            extra={"homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"},
        )
    )
    adapter._user_id = "@bot:example.org"
    adapter._require_mention = False
    adapter._auto_thread = False
    adapter._matrix_session_scope = "room"
    adapter._text_batch_delay_seconds = 0
    adapter._background_read_receipt = MagicMock()
    adapter._get_display_name = AsyncMock(return_value="Alice")
    adapter._client = _FakeMatrixClient()
    return adapter


class _FakeMatrixClient:
    def __init__(self):
        self.state_store = MagicMock()
        self.state_store.get_members = AsyncMock(return_value=["@bot:example.org", SENDER])

    async def get_state_event(self, room_id, event_type):
        rid = str(room_id)
        state = {
            PROJECT_A_ROOM_ID: {
                "m.room.name": {"content": {"name": PROJECT_A_NAME}},
                "m.room.topic": {"content": {"topic": PROJECT_A_TOPIC}},
                "m.room.canonical_alias": {"content": {"alias": PROJECT_A_ALIAS}},
            },
            PROJECT_B_ROOM_ID: {
                "m.room.name": {"content": {"name": PROJECT_B_NAME}},
                "m.room.topic": {"content": {"topic": PROJECT_B_TOPIC}},
                "m.room.canonical_alias": {"content": {"alias": PROJECT_B_ALIAS}},
            },
        }
        value = state.get(rid, {}).get(str(event_type))
        if value is None:
            raise KeyError((rid, event_type))
        return value


async def _source_for(adapter, room_id: str, event_id: str = "$event"):
    ctx = await adapter._resolve_message_context(
        room_id=room_id,
        sender=SENDER,
        event_id=event_id,
        body="What is next?",
        source_content={"body": "What is next?"},
        relates_to={},
    )
    assert ctx is not None
    return ctx[-1]


def _matrix_event(room_id: str, event_id: str, body: str = "What is next?"):
    event = MagicMock()
    event.room_id = room_id
    event.sender = SENDER
    event.event_id = event_id
    event.timestamp = int(time.time() * 1000)
    event.server_timestamp = event.timestamp
    event.content = {"msgtype": "m.text", "body": body}
    return event


def _context_for(source: SessionSource) -> SessionContext:
    return SessionContext(
        source=source,
        connected_platforms=[Platform.MATRIX],
        home_channels={},
        session_key=build_session_key(source),
        session_id="session-test",
    )


@pytest.mark.asyncio
async def test_matrix_session_scope_auto_and_thread_preserve_synthetic_threads():
    adapter = _make_adapter()
    # Override member_count to 3 so the named project room is NOT classified as
    # a DM (the DM fix uses member_count <= 2 as the primary DM signal).
    adapter._get_room_member_count = AsyncMock(return_value=3)
    adapter._auto_thread = True
    adapter._matrix_session_scope = "auto"
    auto_source = await _source_for(adapter, PROJECT_B_ROOM_ID, "$auto")
    assert auto_source.thread_id == "$auto"

    adapter._matrix_session_scope = "thread"
    thread_source = await _source_for(adapter, PROJECT_B_ROOM_ID, "$thread")
    assert thread_source.thread_id == "$thread"

    real_thread = await adapter._resolve_message_context(
        room_id=PROJECT_B_ROOM_ID,
        sender=SENDER,
        event_id="$reply",
        body="thread reply",
        source_content={"body": "thread reply"},
        relates_to={"rel_type": "m.thread", "event_id": "$root"},
    )
    assert real_thread is not None
    assert real_thread[-1].thread_id == "$root"


@pytest.mark.asyncio
async def test_matrix_project_context_survives_concurrent_messages():
    from gateway.run import GatewayRunner
    from gateway.session_context import get_session_env

    async def observe(room_id: str):
        adapter = _make_adapter()
        source = await _source_for(adapter, room_id, f"${room_id}")
        context = _context_for(source)
        runner = object.__new__(GatewayRunner)
        tokens = runner._set_session_env(context)
        try:
            await asyncio.sleep(0)
            return SimpleNamespace(
                chat_id=get_session_env("HERMES_SESSION_CHAT_ID"),
                chat_name=get_session_env("HERMES_SESSION_CHAT_NAME"),
                session_key=get_session_env("HERMES_SESSION_KEY"),
            )
        finally:
            runner._clear_session_env(tokens)

    observed_a, observed_b = await asyncio.gather(
        observe(PROJECT_A_ROOM_ID),
        observe(PROJECT_B_ROOM_ID),
    )

    assert observed_a.chat_id == PROJECT_A_ROOM_ID
    assert observed_b.chat_id == PROJECT_B_ROOM_ID
    assert observed_a.chat_name == PROJECT_A_NAME
    assert observed_b.chat_name == PROJECT_B_NAME
    assert observed_a.session_key != observed_b.session_key


@pytest.mark.asyncio
async def test_matrix_inbound_handler_emits_project_b_metadata_not_project_a():
    adapter = _make_adapter()
    captured = []

    async def capture(event):
        captured.append(event)

    adapter.handle_message = capture

    await adapter._on_room_message(_matrix_event(PROJECT_B_ROOM_ID, "$project-b"))

    assert len(captured) == 1
    source = captured[0].source
    assert source.chat_id == PROJECT_B_ROOM_ID
    assert source.chat_name == PROJECT_B_NAME
    assert source.chat_topic == PROJECT_B_TOPIC
    assert source.message_id == "$project-b"
    assert PROJECT_A_NAME not in repr(source.to_dict())


@pytest.mark.asyncio
async def test_matrix_inbound_handler_keeps_project_a_and_b_distinct():
    adapter = _make_adapter()
    captured = []

    async def capture(event):
        captured.append(event)

    adapter.handle_message = capture

    await adapter._on_room_message(_matrix_event(PROJECT_A_ROOM_ID, "$project-a", "A"))
    await adapter._on_room_message(_matrix_event(PROJECT_B_ROOM_ID, "$project-b", "B"))

    assert [event.source.chat_id for event in captured] == [
        PROJECT_A_ROOM_ID,
        PROJECT_B_ROOM_ID,
    ]
    assert [event.source.chat_name for event in captured] == [
        PROJECT_A_NAME,
        PROJECT_B_NAME,
    ]
    assert build_session_key(captured[0].source) != build_session_key(captured[1].source)


def _make_matrix_source(room_id: str, room_name: str, topic: str) -> SessionSource:
    return SessionSource(
        platform=Platform.MATRIX,
        chat_id=room_id,
        chat_name=room_name,
        chat_type="group",
        user_id=SENDER,
        user_name="Alice",
        chat_topic=topic,
    )


def _entry(source: SessionSource, session_id: str, title: str | None = None) -> SessionEntry:
    return SessionEntry(
        session_key=build_session_key(source),
        session_id=session_id,
        created_at=datetime.now(),
        updated_at=datetime.now(),
        origin=source,
        display_name=title or source.chat_name,
        platform=Platform.MATRIX,
        chat_type="group",
    )


def _make_runner(current_source: SessionSource, entries: list[SessionEntry]):
    from gateway.run import GatewayRunner

    class _Runner(GatewayRunner):
        persistence = None  # the storage interface handle the session slash commands read, set below

    runner = object.__new__(_Runner)
    runner.config = GatewayConfig(platforms={Platform.MATRIX: PlatformConfig(enabled=True)})
    adapter = MagicMock()
    adapter._matrix_session_scope = "room"
    adapter.is_joined_member = AsyncMock(return_value=True)
    runner.adapters = {Platform.MATRIX: adapter}
    runner.session_store = MagicMock()
    runner.session_store._entries = {entry.session_key: entry for entry in entries}
    current = next((e for e in entries if e.origin and e.origin.chat_id == current_source.chat_id), entries[0])
    runner.session_store.get_or_create_session.return_value = current
    runner.session_store.switch_session.return_value = current
    runner.session_store.load_transcript.return_value = [{"role": "user", "content": "hello"}]
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._release_running_agent_state = MagicMock()
    runner._clear_session_boundary_security_state = MagicMock()
    runner._evict_cached_agent = MagicMock()
    runner._queue_depth = MagicMock(return_value=0)
    titles = {entry.session_id: entry.display_name for entry in entries}
    runner.persistence = SimpleNamespace(aio=SimpleNamespace(
        sessions=SimpleNamespace(
            list_sessions=AsyncMock(return_value=tuple(
                SimpleNamespace(session=SimpleNamespace(session_id=entry.session_id, title=entry.display_name),
                                preview="")
                for entry in entries)),
            get_title=AsyncMock(side_effect=titles.get),
            get=AsyncMock(return_value=None),
            resolve_by_title=AsyncMock(return_value=None)),
        lineage=SimpleNamespace(resolve_resume_target=AsyncMock(side_effect=lambda sid: sid)),
        bindings=SimpleNamespace(handoff_head=AsyncMock(side_effect=lambda sid: (None, sid))),  # no local owner
        usage=SimpleNamespace(recent_route=AsyncMock(return_value=None))))
    return runner


def _stored(runner, rows: dict[str, dict]) -> None:
    """Make *rows* (session id -> stored session row) what the storage interface returns by id."""
    async def get(session_id):
        row = rows.get(session_id)
        return None if row is None else SimpleNamespace(session_id=session_id, as_session_row=lambda: row)
    runner.persistence.aio.sessions.get = AsyncMock(side_effect=get)


def _row(entry: SessionEntry) -> dict[str, dict]:
    """The stored row a live *entry* has, by session id."""
    origin = entry.origin
    assert origin is not None
    return {entry.session_id: {
        "id": entry.session_id, "source": origin.platform.value, "user_id": origin.user_id, "chat_id": origin.chat_id,
        "chat_type": origin.chat_type, "thread_id": origin.thread_id, "session_key": entry.session_key}}


def _event(text: str, source: SessionSource) -> MessageEvent:
    return MessageEvent(text=text, source=source, message_id="$cmd")


@pytest.mark.asyncio
async def test_matrix_status_reports_current_matrix_room_scope():
    source_a = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    source_b = _make_matrix_source(PROJECT_B_ROOM_ID, PROJECT_B_NAME, PROJECT_B_TOPIC)
    entry_b = _entry(source_b, "session-b", "Project B Plan")
    runner = _make_runner(source_b, [_entry(source_a, "session-a", "Project A Plan"), entry_b])

    result = await runner._handle_status_command(_event("/status", source_b))

    assert "Matrix scope:" in result
    assert PROJECT_B_NAME in result
    assert PROJECT_B_ROOM_ID in result
    assert "session_scope: room" in result
    session_key = build_session_key(source_b)
    assert session_key not in result
    assert session_key[:8] not in result
    assert "session_key: sha256:" in result
    assert PROJECT_A_NAME not in result
    assert PROJECT_A_ROOM_ID not in result


@pytest.mark.asyncio
async def test_matrix_resume_quoted_title_same_room():
    source_b = _make_matrix_source(PROJECT_B_ROOM_ID, PROJECT_B_NAME, PROJECT_B_TOPIC)
    entry_b = _entry(source_b, "session-b-old", "Project B Plan")
    runner = _make_runner(source_b, [entry_b])
    runner.session_store.get_or_create_session.return_value = _entry(
        source_b, "session-b-current", "Current Project B"
    )
    runner.session_store.switch_session.return_value = entry_b
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-b-old"
    _stored(runner, _row(entry_b))

    result = await runner._handle_resume_command(
        _event('/resume "Project B Plan"', source_b)
    )

    assert "Resumed session" in result
    runner.persistence.aio.sessions.resolve_by_title.assert_called_once_with("Project B Plan")


@pytest.mark.asyncio
async def test_matrix_resume_cross_room_requires_explicit_flag_and_warns():
    source_a = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    source_b = _make_matrix_source(PROJECT_B_ROOM_ID, PROJECT_B_NAME, PROJECT_B_TOPIC)
    entry_a = _entry(source_a, "session-a", "Project A Plan")
    entry_b = _entry(source_b, "session-b", "Project B Plan")
    runner = _make_runner(source_b, [entry_a, entry_b])
    runner.session_store.switch_session.return_value = entry_a
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-a"
    _stored(runner, _row(entry_a))

    result = await runner._handle_resume_command(
        _event("/resume --cross-room Project A Plan", source_b)
    )

    assert "Cross-room resume" in result
    assert PROJECT_B_NAME in result
    runner.session_store.switch_session.assert_called_once()


BOB = "@bob:example.org"


def _switched_to(runner) -> list[str]:
    return [call.args[1] for call in runner.session_store.switch_session.call_args_list]


def _room_b_caller(user_id: str | None) -> SessionSource:
    return replace(_make_matrix_source(PROJECT_B_ROOM_ID, PROJECT_B_NAME, PROJECT_B_TOPIC), user_id=user_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False], ids=["live-origin", "persisted-row"])
@pytest.mark.parametrize("caller, allowed", [(SENDER, True), (BOB, False)], ids=["owner", "other-user"])
async def test_matrix_cross_room_resume_reaches_only_the_callers_own_session(live, caller, allowed):
    """``--cross-room`` lifts the room boundary for the caller's OWN session (the documented use:
    reach your project session from another room). It gives no access to another participant's
    session: resuming that loads their transcript and appends to it."""
    source_a = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    caller_b = _room_b_caller(caller)
    entry_a = _entry(source_a, "session-a", "Project A Plan")
    entry_b = _entry(caller_b, "session-b", "Project B Plan")
    runner = _make_runner(caller_b, [entry_a, entry_b] if live else [entry_b])
    runner.session_store.switch_session.return_value = entry_a
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-a"
    _stored(runner, {"session-a": {"id": "session-a", "source": "matrix", "user_id": SENDER,
                                   "chat_id": PROJECT_A_ROOM_ID, "chat_type": "group",
                                   "session_key": entry_a.session_key}})

    result = await runner._handle_resume_command(_event("/resume --cross-room Project A Plan", caller_b))

    assert _switched_to(runner) == (["session-a"] if allowed else [])
    assert ("Cross-room resume" in result) is allowed


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False], ids=["live-origin", "persisted-row"])
async def test_matrix_cross_room_resume_stays_on_matrix_sessions(live):
    """A session of another platform is not a Matrix room to cross into, whoever its user id names."""
    caller_b = _room_b_caller(SENDER)
    telegram = SessionSource(platform=Platform.TELEGRAM, chat_id="4242", chat_type="dm", user_id=SENDER)
    entry_t = replace(_entry(telegram, "session-t", "Private notes"), platform=Platform.TELEGRAM, chat_type="dm")
    entry_b = _entry(caller_b, "session-b", "Project B Plan")
    runner = _make_runner(caller_b, [entry_b, entry_t] if live else [entry_b])
    runner.session_store.get_or_create_session.return_value = entry_b
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-t"
    _stored(runner, {"session-t": {"id": "session-t", "source": "telegram", "user_id": SENDER, "chat_id": "4242"}})

    result = await runner._handle_resume_command(_event("/resume --cross-room Private notes", caller_b))

    runner.session_store.switch_session.assert_not_called()
    assert "different user or chat" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("admins, allowed", [([BOB], True), ([], False)], ids=["configured-admin", "no-admin"])
async def test_matrix_cross_room_resume_of_another_users_session_takes_a_configured_admin(admins, allowed):
    source_a = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    caller_b = _room_b_caller(BOB)
    entry_a = _entry(source_a, "session-a", "Project A Plan")
    runner = _make_runner(caller_b, [entry_a, _entry(caller_b, "session-b", "Project B Plan")])
    runner.config = GatewayConfig(platforms={Platform.MATRIX: PlatformConfig(
        enabled=True, extra={"group_allow_admin_from": admins} if admins else {})})
    runner.session_store.switch_session.return_value = entry_a
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-a"

    await runner._handle_resume_command(_event("/resume --cross-room Project A Plan", caller_b))

    assert _switched_to(runner) == (["session-a"] if allowed else [])


@pytest.mark.asyncio
async def test_matrix_cross_room_resume_keeps_an_earlier_session_of_a_shared_room():
    """A shared room key is one session for every member, so an earlier session of the room (no
    longer routed, hence no live origin) stays reachable for a member who did not open it."""
    alice = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    bob = replace(alice, user_id=BOB, user_name="Bob")
    current = _entry(bob, "session-current", "Current")
    runner = _make_runner(bob, [current])
    runner.config.group_sessions_per_user = False
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-old"
    _stored(runner, {"session-old": {"id": "session-old", "source": "matrix", "user_id": SENDER,
                                     "chat_id": PROJECT_A_ROOM_ID, "chat_type": "group"}})

    await runner._handle_resume_command(_event("/resume --cross-room Old plan", bob))

    assert _switched_to(runner) == ["session-old"]


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False], ids=["live-origin", "persisted-row"])
@pytest.mark.parametrize("chat_type, thread, opener, same_room, allowed", [
    ("dm", "$handoff", "system:handoff", True, True),  # /handoff thread of the caller's own DM
    ("dm", None, SENDER, True, True),  # direct room with several members: one session for the room
    ("group", "$cron", "system:cron", True, True),  # a thread is shared by default
    ("group", None, SENDER, True, False),  # a co-member's per-user session
    ("dm", "$handoff", "system:handoff", False, False),  # a room the caller is not known to be in
    ("group", "$cron", "system:cron", False, False),
])
async def test_matrix_cross_room_resume_of_a_room_keyed_session_needs_the_same_room(
        live, chat_type, thread, opener, same_room, allowed):
    """A DM room, a shared room and a shared thread are keyed on the room, so the stored user is only
    who opened the session; being in that room is what gives access to it."""
    bob = replace(_make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC),
                  user_id=BOB, chat_type=chat_type)
    target = replace(bob, user_id=opener, thread_id=thread,
                     chat_id=PROJECT_A_ROOM_ID if same_room else PROJECT_B_ROOM_ID)
    current, wanted = _entry(bob, "session-current", "Current"), _entry(target, "session-t", "Plan")
    wanted.session_key = "other-lane:" + wanted.session_key  # a DM room has one key: keep both entries in the routing table
    runner = _make_runner(bob, [current, wanted] if live else [current])
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-t"
    _stored(runner, {"session-t": {"id": "session-t", "source": "matrix", "user_id": opener, "thread_id": thread,
                                   "chat_id": target.chat_id, "chat_type": chat_type}})

    await runner._handle_resume_command(_event("/resume --cross-room Plan", bob))

    assert _switched_to(runner) == (["session-t"] if allowed else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False], ids=["live-origin", "persisted-row"])
@pytest.mark.parametrize("flag", ["", "--cross-room "])
@pytest.mark.parametrize("then, now", [("dm", "group"), ("group", "dm")], ids=["room-grew", "room-shrank"])
@pytest.mark.parametrize("caller, allowed", [(BOB, False), (SENDER, True)], ids=["other-member", "owner"])
async def test_matrix_resume_after_the_room_changed_size(live, flag, then, now, caller, allowed):
    """Matrix reads a room with two members as a DM, so inviting or losing a member changes the
    room's type. That gives nobody the sessions another member had before the change."""
    alice_then = replace(_make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC), chat_type=then)
    caller_now = replace(alice_then, user_id=caller, chat_type=now)
    current, wanted = _entry(caller_now, "session-current", "Current"), _entry(alice_then, "session-t", "Plan")
    wanted.session_key = "other-lane:" + wanted.session_key
    runner = _make_runner(caller_now, [current, wanted] if live else [current])
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-t"
    _stored(runner, {"session-t": {"id": "session-t", "source": "matrix", "user_id": SENDER,
                                   "chat_id": PROJECT_A_ROOM_ID, "chat_type": then}})

    await runner._handle_resume_command(_event(f"/resume {flag}Plan", caller_now))

    # Without a live origin a plain /resume asks for the flag, on every Matrix session.
    assert _switched_to(runner) == (["session-t"] if allowed and (live or flag) else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id, unreadable", [(None, False), (SENDER, True)], ids=["no-user-id", "unreadable-row"])
async def test_matrix_cross_room_resume_without_proof_is_refused(user_id, unreadable):
    caller = _room_b_caller(user_id)
    runner = _make_runner(caller, [_entry(caller, "session-b", "Project B Plan")])
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-a"
    _stored(runner, {"session-a": {"id": "session-a", "source": "matrix", "user_id": user_id,
                                   "chat_id": PROJECT_A_ROOM_ID, "chat_type": "group"}})
    if unreadable:
        # The title lookup reads the id first, then the ownership check reads the row.
        runner.persistence.aio.sessions.get = AsyncMock(side_effect=[None, OSError("unreadable")])

    await runner._handle_resume_command(_event("/resume --cross-room Project A Plan", caller))

    assert _switched_to(runner) == []


@pytest.mark.asyncio
async def test_matrix_resume_refusal_for_another_users_session_names_no_room_and_no_flag():
    source_a = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    caller_b = _room_b_caller(BOB)
    runner = _make_runner(caller_b, [_entry(source_a, "session-a", "Project A Plan"),
                                     _entry(caller_b, "session-b", "Project B Plan")])
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-a"

    result = await runner._handle_resume_command(_event("/resume Project A Plan", caller_b))

    runner.session_store.switch_session.assert_not_called()
    assert PROJECT_A_NAME not in result and PROJECT_A_ROOM_ID not in result
    assert "--cross-room" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("per_user", [True, False])
async def test_matrix_same_room_resume_follows_the_room_session_key(per_user):
    """In a per-user room (``group_sessions_per_user``, the default) a co-member's session is
    theirs: another participant may neither resume nor list it. A shared room key is one session
    for everyone, so there any member may."""
    alice = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    bob = replace(alice, user_id=BOB, user_name="Bob")
    entry_alice = _entry(alice, "session-alice", "Alice notes")
    entry_alice.session_key = "other-lane:" + build_session_key(alice, per_user)
    runner = _make_runner(bob, [entry_alice, _entry(bob, "session-bob", "Bob notes")])
    runner.config.group_sessions_per_user = per_user
    runner.session_store.get_or_create_session.return_value = _entry(bob, "session-bob", "Bob notes")
    runner.session_store.switch_session.return_value = entry_alice
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-alice"
    _stored(runner, _row(entry_alice))

    visible = await runner._resume_row_visible(bob, {"id": "session-alice"}, allow_all=False)
    await runner._handle_resume_command(_event("/resume Alice notes", bob))

    assert visible is not per_user
    assert _switched_to(runner) == ([] if per_user else ["session-alice"])


class _RoomAMembers(_FakeMatrixClient):
    """A homeserver that lists *joined* in Project A, or refuses the read when it is None. The state
    store still names the sender as a member: only the server knows who is in the room now."""

    def __init__(self, joined):
        super().__init__()
        self.joined = joined

    async def get_joined_members(self, room_id):
        if self.joined is None or str(room_id) != PROJECT_A_ROOM_ID:
            raise PermissionError("not in the room")
        return {user: SimpleNamespace(displayname="") for user in self.joined}


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False], ids=["live-origin", "persisted-row"])
@pytest.mark.parametrize("joined, allowed", [([SENDER, BOB], True), ([BOB], False), (None, False)],
                         ids=["still-joined", "left", "unreadable"])
@pytest.mark.parametrize("chat_type, thread, group_per_user, thread_per_user", [
    ("group", "$auto", True, False),  # an auto-created thread is shared by default
    ("group", None, False, False),
    ("group", None, True, False),  # a per-user room
    ("group", "$auto", False, True),  # a thread of a shared room is shared whatever the thread setting
    ("dm", None, True, False),
    ("", None, True, False),  # a stored row may lack the chat type
])
async def test_matrix_cross_room_resume_from_another_room_needs_membership(
        live, joined, allowed, chat_type, thread, group_per_user, thread_per_user):
    """The opener reaches their session from another room while they are still in its room: it can
    hold what the other members wrote, including after the opener left."""
    opened = replace(_make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC),
                     chat_type=chat_type, thread_id=thread)
    caller = _room_b_caller(SENDER)
    current, wanted = _entry(caller, "session-b", "Project B Plan"), _entry(opened, "session-a", "Plan")
    wanted.session_key = build_session_key(opened, group_per_user, thread_per_user)
    runner = _make_runner(caller, [current, wanted] if live else [current])
    runner.config.group_sessions_per_user = group_per_user
    runner.config.thread_sessions_per_user = thread_per_user
    adapter = _make_adapter()
    adapter._client = _RoomAMembers(joined)
    runner.adapters = {Platform.MATRIX: adapter}
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-a"
    _stored(runner, _row(wanted))

    await runner._handle_resume_command(_event("/resume --cross-room Plan", caller))

    assert _switched_to(runner) == (["session-a"] if allowed else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False], ids=["live-origin", "persisted-row"])
@pytest.mark.parametrize("flag", ["", "--cross-room "])
@pytest.mark.parametrize("now_type", ["group", "dm"], ids=["same-size", "room-shrank"])
@pytest.mark.parametrize("thread", [None, "$t"])
async def test_matrix_per_user_session_stays_private_after_the_room_is_shared(live, flag, now_type, thread):
    """Turning ``group_sessions_per_user`` or ``thread_sessions_per_user`` off shares the lane from
    then on, not the members' earlier sessions."""
    alice = replace(_make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC), thread_id=thread)
    bob = replace(alice, user_id=BOB, user_name="Bob", chat_type=now_type)
    current, private = _entry(bob, "session-now", "Now"), _entry(alice, "session-alice", "Alice notes")
    private.session_key = build_session_key(alice, True, True)
    runner = _make_runner(bob, [current, private] if live else [current])
    runner.config.group_sessions_per_user = False
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-alice"
    _stored(runner, _row(private))

    visible = await runner._resume_row_visible(bob, {"id": "session-alice"}, allow_all=False)
    await runner._handle_resume_command(_event(f"/resume {flag}Alice notes", bob))

    assert visible is False
    assert _switched_to(runner) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False], ids=["live-origin", "persisted-row"])
@pytest.mark.parametrize("was_per_user", [False, True], ids=["shared-key", "co-members-key"])
async def test_matrix_thread_of_a_shared_room_is_shared_whatever_the_thread_setting(live, was_per_user):
    """With ``group_sessions_per_user`` off a thread has one key for all members even when
    ``thread_sessions_per_user`` is on. A session kept from when the room was per-user stays private."""
    alice = replace(_make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC), thread_id="$t")
    bob = replace(alice, user_id=BOB, user_name="Bob")
    current, earlier = _entry(bob, "session-now", "Now"), _entry(alice, "session-old", "Plan")
    current.session_key = build_session_key(bob, False, True)
    earlier.session_key = build_session_key(alice, was_per_user, True)
    stored = _row(earlier)
    earlier.session_key = "other-lane:" + earlier.session_key  # keep both entries in the routing table
    runner = _make_runner(bob, [current, earlier] if live else [current])
    runner.config.group_sessions_per_user, runner.config.thread_sessions_per_user = False, True
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-old"
    _stored(runner, stored)

    visible = await runner._resume_row_visible(bob, {"id": "session-old"}, allow_all=False)
    await runner._handle_resume_command(_event("/resume --cross-room Plan", bob))

    assert visible is (live and not was_per_user)
    assert _switched_to(runner) == ([] if was_per_user else ["session-old"])


@pytest.mark.asyncio
async def test_matrix_cross_room_resume_from_another_thread_of_the_same_room_asks_no_membership():
    """Writing in the room already shows the caller is in it, so an unreadable list changes nothing."""
    opened = replace(_make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC), thread_id="$auto")
    caller = replace(opened, thread_id="$other")
    wanted = _entry(opened, "session-a", "Plan")
    runner = _make_runner(caller, [_entry(caller, "session-now", "Now"), wanted])
    _stored(runner, _row(wanted))
    adapter = _make_adapter()
    adapter._client = _RoomAMembers(None)
    runner.adapters = {Platform.MATRIX: adapter}
    runner.persistence.aio.sessions.resolve_by_title.return_value = "session-a"

    await runner._handle_resume_command(_event("/resume --cross-room Plan", caller))

    assert _switched_to(runner) == ["session-a"]


class _RealStore:
    """The real session store and state.db behind ``_handle_resume_command``; only Matrix is faked."""

    def __init__(self, tmp_path):
        self.config = GatewayConfig(platforms={Platform.MATRIX: PlatformConfig(enabled=True)})
        self.sessions = SessionStore(tmp_path / "sessions", self.config)

    def talk(self, source, title=None) -> str:
        """One turn on *source*'s lane, recorded the way the end of a turn does."""
        entry = self.sessions.get_or_create_session(source)
        db = self.sessions._persistence_for_key(entry.session_key)
        db.messages.append(entry.session_id, NewMessage(role="user", content="hello"))
        if title:
            db.sessions.set_title(entry.session_id, title)
        self.sessions.update_session(entry.session_key)
        return entry.session_id

    async def resume(self, source, args, joined=(), client=None) -> str:
        """``/resume <args>`` from *source*; the session its lane is on afterwards."""
        runner = _make_runner(source, [_entry(source, "unused")])
        key = self.sessions._generate_session_key(source)
        runner.config, runner.session_store = self.config, self.sessions
        runner.persistence = self.sessions._persistence_for_key(key)
        adapter = _make_adapter()
        adapter._client = client or _RoomAMembers(joined)
        runner.adapters = {Platform.MATRIX: adapter}
        self.reply = await runner._handle_resume_command(_event(f"/resume {args}", source))
        return self.sessions.lookup_by_session_key(key).session_id


def _shared_since(tmp_path):
    """Alice's per-user session of Project A, carried on by the room's shared lane after the setting
    changed; her per-user route still names it."""
    store = _RealStore(tmp_path)
    alice = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    bob = replace(alice, user_id=BOB, user_name="Bob")
    plan = store.talk(alice, title="Plan")
    store.config.group_sessions_per_user = False
    assert store.talk(alice) == plan and store.talk(bob) == plan
    return store, bob, plan


@pytest.mark.asyncio
@pytest.mark.parametrize("joined, allowed", [([SENDER, BOB], True), ([BOB], False)], ids=["still-joined", "left"])
async def test_matrix_session_the_shared_room_carried_on_needs_membership(tmp_path, joined, allowed):
    store, _bob, plan = _shared_since(tmp_path)
    elsewhere = _room_b_caller(SENDER)
    store.talk(elsewhere)

    assert (await store.resume(elsewhere, "--cross-room Plan", joined) == plan) is allowed


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["", "--cross-room "])
async def test_matrix_session_the_shared_room_carried_on_is_open_to_its_members(tmp_path, flag):
    store, bob, plan = _shared_since(tmp_path)
    store.sessions.reset_session(store.sessions._generate_session_key(bob))
    assert store.talk(bob) != plan

    assert await store.resume(bob, f"{flag}Plan") == plan


@pytest.mark.asyncio
async def test_matrix_session_moved_into_a_shared_thread_follows_that_thread(tmp_path):
    """Alice takes her own session into a thread Bob opened. While her first route names it she can
    take it on to another room, as long as she is still in the thread's room."""
    store = _RealStore(tmp_path)
    alice = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    in_thread, elsewhere = replace(alice, thread_id="$bob"), _room_b_caller(SENDER)
    plan = store.talk(alice, title="Plan")
    store.talk(replace(in_thread, user_id=BOB))
    store.talk(elsewhere)
    assert await store.resume(in_thread, "--cross-room Plan") == plan

    assert await store.resume(elsewhere, "--cross-room Plan", [BOB]) != plan
    assert await store.resume(elsewhere, "--cross-room Plan", [SENDER, BOB]) == plan


@pytest.mark.asyncio
async def test_matrix_session_moved_to_another_room_is_not_the_first_rooms(tmp_path):
    """Alice's old route in Project A still names a session she took to a thread of Project B. Once
    Project A is shared, that route gives its members nothing."""
    store = _RealStore(tmp_path)
    alice = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    in_b, bob = replace(_room_b_caller(SENDER), thread_id="$b"), replace(alice, user_id=BOB)
    plan = store.talk(alice, title="Plan")
    store.talk(in_b)
    store.talk(bob)
    assert await store.resume(in_b, "--cross-room Plan", [SENDER]) == plan
    store.config.group_sessions_per_user = False
    store.talk(bob)
    store.sessions.reset_session(store.sessions._generate_session_key(bob))

    assert await store.resume(bob, "Plan", [SENDER, BOB]) != plan


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["", "--cross-room "])
async def test_matrix_old_route_gives_its_owner_no_way_around_membership(tmp_path, flag):
    """The same for Alice herself: she left Project B, where the session lives on."""
    store = _RealStore(tmp_path)
    alice = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    in_b = replace(_room_b_caller(SENDER), thread_id="$b")
    plan = store.talk(alice, title="Plan")
    store.talk(replace(in_b, user_id=BOB))
    assert await store.resume(in_b, "--cross-room Plan", [SENDER]) == plan
    store.config.group_sessions_per_user = False
    store.sessions.reset_session(store.sessions._generate_session_key(alice))
    assert store.talk(alice) != plan

    # _RoomAMembers refuses to list Project B
    assert await store.resume(alice, f"{flag}Plan", [SENDER]) != plan


@pytest.mark.asyncio
async def test_matrix_plain_resume_does_not_name_the_room_of_an_old_route(tmp_path):
    store = _RealStore(tmp_path)
    alice = _make_matrix_source(PROJECT_B_ROOM_ID, PROJECT_B_NAME, PROJECT_B_TOPIC)
    in_thread = replace(_make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC), thread_id="$bob")
    bob = replace(in_thread, user_id=BOB, user_name="Bob")
    plan = store.talk(alice, title="Plan")
    store.talk(bob)
    adapter_b = _FakeMatrixClient()
    adapter_b.get_joined_members = AsyncMock(return_value={SENDER: None})
    assert await store.resume(in_thread, "--cross-room Plan", client=adapter_b) == plan
    other_thread = replace(bob, thread_id="$other")
    store.talk(other_thread)

    assert await store.resume(other_thread, "Plan") != plan

    assert PROJECT_B_NAME not in store.reply and PROJECT_B_ROOM_ID not in store.reply


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False], ids=["live-origin", "persisted-row"])
async def test_matrix_listing_shows_the_rooms_routed_sessions(live):
    alice = _make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC)
    wanted = _entry(alice, "session-a", "Plan")
    runner = _make_runner(alice, [wanted] if live else [_entry(alice, "session-now", "Now")])
    _stored(runner, _row(wanted))

    assert await runner._resume_row_visible(alice, {"id": "session-a"}, allow_all=False) is live


@pytest.mark.asyncio
async def test_matrix_handoff_thread_opened_per_user_is_open_once_threads_are_shared(tmp_path):
    store = _RealStore(tmp_path)
    store.config.thread_sessions_per_user = True
    bob = replace(_make_matrix_source(PROJECT_A_ROOM_ID, PROJECT_A_NAME, PROJECT_A_TOPIC),
                  user_id=BOB, thread_id="$handoff")
    store.talk(bob)
    plan = store.talk(replace(bob, user_id="system:handoff"), title="Plan")

    store.config.thread_sessions_per_user = False
    store.sessions.reset_session(store.sessions._generate_session_key(bob))
    store.talk(bob)

    assert await store.resume(bob, "--cross-room Plan") == plan
