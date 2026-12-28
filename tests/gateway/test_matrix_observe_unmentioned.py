"""Matrix observe mode (Telegram ``observe_unmentioned_group_messages`` parity).

In an explicitly allowlisted, mention-gated room, a message the mention gate drops is stored in the
room's shared session as an ``observed`` row and starts no turn; an addressed turn lands on that same
session (sender kept for admission/slash access) and the gateway hands the model the observed rows as
a context-only block. Off by default; DMs, free-response rooms and unauthorized senders are untouched.
"""

import logging
import re
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageType
from gateway.session import SessionSource, SessionStore, build_session_key

ROOM = "!team:example.org"
OTHER_ROOM = "!other:example.org"
ALICE = "@alice:example.org"
BOB = "@bob:example.org"
OBSERVE = {"observe_unmentioned_group_messages": True, "observe_allowed_rooms": [ROOM]}

_ENV = (
    "MATRIX_REQUIRE_MENTION", "MATRIX_FREE_RESPONSE_ROOMS", "MATRIX_ALLOWED_ROOMS", "MATRIX_ALLOWED_USERS",
    "MATRIX_AUTO_THREAD", "MATRIX_SESSION_SCOPE", "MATRIX_OBSERVE_UNMENTIONED_GROUP_MESSAGES",
    "MATRIX_OBSERVE_ALLOWED_ROOMS", "MATRIX_ALLOW_ALL_USERS", "GATEWAY_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS",
    "MATRIX_MENTION_PATTERNS",
)


@pytest.fixture(autouse=True)
def _clean_matrix_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


class _Store:
    """Records what the observe path writes (the real store is exercised in the E2E test below)."""

    def __init__(self):
        self.sources, self.rows = [], []

    def get_or_create_session(self, source):
        self.sources.append(source)
        return SimpleNamespace(session_id=f"sess:{build_session_key(source)}")

    def append_to_transcript(self, session_id, row):
        self.rows.append((session_id, row))


def _adapter(store=None, **extra):
    from plugins.platforms.matrix.adapter import MatrixAdapter

    config = PlatformConfig(enabled=True, token="syt_test", extra={
        "homeserver": "https://matrix.example.org", "user_id": "@hermes:example.org",
        "allowed_users": [ALICE, BOB], **extra})
    adapter = MatrixAdapter(config)
    adapter._text_batch_delay_seconds = 0
    adapter.handle_message = AsyncMock()
    adapter._startup_ts = time.time() - 10
    adapter._session_store = store if store is not None else _Store()
    adapter._dm_rooms[ROOM] = False
    adapter._dm_rooms[OTHER_ROOM] = False
    return adapter


_ids = iter(range(10_000))


def _event(body, sender=ALICE, room_id=ROOM, msgtype="m.text", thread_id=None, mentioned=False, **content):
    content = {"body": body, "msgtype": msgtype, **content}
    if mentioned:
        content["m.mentions"] = {"user_ids": ["@hermes:example.org"]}
    if thread_id:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    return SimpleNamespace(sender=sender, event_id=f"$e{next(_ids)}", room_id=room_id,
                           timestamp=int(time.time() * 1000), content=content)


def _dispatched(adapter):
    return [call.args[0] for call in adapter.handle_message.await_args_list]


async def _assert_routed_as_without_observe(adapter, event, extra, dm=False):
    """A turn observe mode does not cover is dispatched exactly as with the feature off."""
    plain = _adapter(**{k: v for k, v in extra.items() if k not in OBSERVE})
    if dm:
        plain._dm_rooms[event.room_id] = True
    await plain._on_room_message(event)
    (dispatched,), (expected,) = _dispatched(adapter), _dispatched(plain)
    assert dispatched.channel_prompt is None and dispatched.reply_expected is None
    assert dispatched.source.to_dict() == expected.source.to_dict()


# ── Off by default: zero behaviour change ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_default_off_stores_nothing_and_leaves_addressed_turns_untouched():
    adapter = _adapter()
    await adapter._on_room_message(_event("lunch at noon?"))
    await adapter._on_room_message(_event("@hermes:example.org what's up", mentioned=True))

    assert adapter._session_store.rows == []
    (event,) = _dispatched(adapter)
    assert event.source.shared_session is False
    assert event.channel_prompt is None and event.reply_expected is None
    assert event.source.thread_id == event.message_id  # auto_thread (default) still opens a thread


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [
    {"observe_unmentioned_group_messages": True},  # no explicit room list: observe nothing
    {"observe_unmentioned_group_messages": True, "observe_allowed_rooms": [OTHER_ROOM]},
    {"observe_allowed_rooms": [ROOM]},  # list without the switch
])
async def test_observation_needs_the_switch_and_an_explicit_room_entry(extra):
    adapter = _adapter(**extra)
    await adapter._on_room_message(_event("lunch at noon?"))
    assert adapter._session_store.rows == []
    adapter.handle_message.assert_not_awaited()


# ── Observed chatter ───────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_unmentioned_room_message_is_observed_without_dispatch():
    adapter = _adapter(**OBSERVE)
    before = time.time()
    event = _event("lunch at noon?")
    await adapter._on_room_message(event)

    adapter.handle_message.assert_not_awaited()
    ((_sid, row),) = adapter._session_store.rows
    assert row["observed"] is True and row["role"] == "user"
    assert row["content"] == f"[alice|{ALICE}]\nlunch at noon?"
    assert row["message_id"] == event.event_id
    assert before <= row["timestamp"] <= time.time()  # epoch float: the durable writer trusts it
    (source,) = adapter._session_store.sources
    # The principal survives; only the routing is declared shared.
    assert (source.user_id, source.shared_session, source.thread_id) == (ALICE, True, None)
    assert build_session_key(source) == f"agent:main:matrix:group:{ROOM}"


@pytest.mark.asyncio
async def test_reply_fallback_is_stripped_and_long_bodies_are_capped():
    from plugins.platforms.matrix.group_observe import OBSERVED_MAX_CHARS

    adapter = _adapter(**OBSERVE)
    await adapter._on_room_message(_event(
        f"> <{BOB}> earlier line\n\nagreed", **{"m.relates_to": {"m.in_reply_to": {"event_id": "$x"}}}))
    await adapter._on_room_message(_event("x" * (OBSERVED_MAX_CHARS + 50)))

    first, second = (row["content"] for _sid, row in adapter._session_store.rows)
    assert first == f"[alice|{ALICE}]\nagreed"
    assert second.split("\n", 1)[1] == "x" * OBSERVED_MAX_CHARS + " …[truncated]"


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["unauthorized", "media", "empty", "self", "dm", "free_room", "no_require_mention"])
async def test_never_observed(case):
    extra = dict(OBSERVE)
    if case == "free_room":
        extra["free_response_rooms"] = [ROOM]
    if case == "no_require_mention":
        extra["require_mention"] = False
    adapter = _adapter(**extra)
    event = {
        "unauthorized": lambda: _event("hi all", sender="@mallory:example.org"),
        "media": lambda: _event("cat.png", msgtype="m.image", url="mxc://example.org/cat"),
        "empty": lambda: _event("   "),  # e.g. an E2EE event with no decrypted body
        "self": lambda: _event("my own echo", sender="@hermes:example.org"),
    }.get(case, lambda: _event("hi all"))()
    if case == "dm":
        adapter._dm_rooms[ROOM] = True
    adapter._download_and_cache_media = AsyncMock()

    await adapter._on_room_message(event)

    assert adapter._session_store.rows == []
    adapter._download_and_cache_media.assert_not_awaited()  # gate-before-download still holds
    if case in {"dm", "free_room", "no_require_mention"}:  # answered as before, on the normal session
        await _assert_routed_as_without_observe(adapter, event, extra, dm=case == "dm")


# ── "*" wildcard: every mention-gated group room ─────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("rooms", [["*"], "*"])  # YAML list or the MATRIX_OBSERVE_ALLOWED_ROOMS csv form
async def test_wildcard_observes_every_group_room(rooms):
    adapter = _adapter(observe_unmentioned_group_messages=True, observe_allowed_rooms=rooms)
    await adapter._on_room_message(_event("lunch at noon?"))
    await adapter._on_room_message(_event("standup moved", room_id=OTHER_ROOM, sender=BOB))

    adapter.handle_message.assert_not_awaited()
    assert [build_session_key(s) for s in adapter._session_store.sources] == [
        f"agent:main:matrix:group:{ROOM}", f"agent:main:matrix:group:{OTHER_ROOM}"]


@pytest.mark.asyncio
async def test_wildcard_from_env(monkeypatch):
    monkeypatch.setenv("MATRIX_OBSERVE_UNMENTIONED_GROUP_MESSAGES", "true")
    monkeypatch.setenv("MATRIX_OBSERVE_ALLOWED_ROOMS", "*")
    adapter = _adapter()
    await adapter._on_room_message(_event("standup moved", room_id=OTHER_ROOM))
    assert len(adapter._session_store.rows) == 1


@pytest.mark.asyncio
async def test_wildcard_stays_inside_allowed_rooms():
    adapter = _adapter(observe_unmentioned_group_messages=True, observe_allowed_rooms=["*"], allowed_rooms=[ROOM])
    await adapter._on_room_message(_event("lunch at noon?"))
    await adapter._on_room_message(_event("not ours", room_id=OTHER_ROOM))
    await adapter._on_room_message(_event("@hermes:example.org hi", room_id=OTHER_ROOM, mentioned=True))

    ((_sid, row),) = adapter._session_store.rows
    assert row["content"].endswith("lunch at noon?")
    adapter.handle_message.assert_not_awaited()  # allowed_rooms still drops the other room outright


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["dm", "free_room", "no_require_mention"])
async def test_wildcard_never_observes_dms_or_ungated_rooms(case):
    extra = {"observe_unmentioned_group_messages": True, "observe_allowed_rooms": ["*"]}
    if case == "free_room":
        extra["free_response_rooms"] = [ROOM]
    if case == "no_require_mention":
        extra["require_mention"] = False
    adapter = _adapter(**extra)
    if case == "dm":
        adapter._dm_rooms[ROOM] = True
    event = _event("hi all")
    await adapter._on_room_message(event)

    assert adapter._session_store.rows == []
    await _assert_routed_as_without_observe(adapter, event, extra, dm=case == "dm")


# ── What counts as addressing the bot ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_plain_localpart_name_addresses_the_bot_by_default():
    """``@ada:server`` answers ``Ada, ...`` with no pill or m.mentions: the localpart is matched
    as a whole word, case-insensitively."""
    adapter = _adapter(user_id="@ada:example.org", **OBSERVE)
    await adapter._on_room_message(_event("Ada, what's due this week?"))

    (event,) = _dispatched(adapter)
    assert event.text == "Ada, what's due this week?" and event.source.shared_session is True
    assert adapter._session_store.rows == []


@pytest.mark.asyncio
async def test_display_name_alone_is_not_a_mention_by_default():
    """Display name "Ada" on ``@hermes:server``: a plain "Ada" is chatter unless mention_patterns says so."""
    adapter = _adapter(**OBSERVE)
    adapter._get_display_name = AsyncMock(return_value="Ada")
    await adapter._on_room_message(_event("Ada, what's due this week?"))

    adapter.handle_message.assert_not_awaited()
    assert len(adapter._session_store.rows) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["yaml", "env_json", "env_csv"])
async def test_mention_patterns_make_a_plain_display_name_address_the_bot(monkeypatch, source):
    extra = dict(OBSERVE)
    if source == "yaml":
        extra["mention_patterns"] = [r"\bada\b"]
    else:
        monkeypatch.setenv("MATRIX_MENTION_PATTERNS", '["\\\\bada\\\\b"]' if source == "env_json" else r"\bada\b,^helper\b")
    adapter = _adapter(**extra)
    await adapter._on_room_message(_event("Ada, what's due this week?"))
    await adapter._on_room_message(_event("adapter docs are done", sender=BOB))  # word boundary: chatter

    (event,) = _dispatched(adapter)
    assert event.text == "Ada, what's due this week?" and event.source.user_id == ALICE
    assert event.source.shared_session is True and "observed Matrix group context" in event.channel_prompt
    ((_sid, row),) = adapter._session_store.rows
    assert row["content"].endswith("adapter docs are done")


# ── Addressed turns land on the observed session ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_mention_in_observed_room_routes_onto_the_shared_session():
    adapter = _adapter(**OBSERVE)
    await adapter._on_room_message(_event("lunch at noon?"))
    await adapter._on_room_message(_event("@hermes:example.org book it", sender=BOB, mentioned=True))

    (event,) = _dispatched(adapter)
    assert event.text == "book it"
    assert (event.source.user_id, event.user_id) == (BOB, BOB)  # admission + actor see the sender
    assert event.source.shared_session is True and event.reply_expected is True
    assert "observed Matrix group context" in event.channel_prompt
    # auto_thread is on by default, yet the turn stays in the room session holding the chatter.
    assert event.source.thread_id is None
    ((observed_sid, _row),) = adapter._session_store.rows
    assert observed_sid == f"sess:{build_session_key(event.source)}"


@pytest.mark.asyncio
async def test_command_in_observed_room_keeps_raw_text_and_sender():
    adapter = _adapter(**OBSERVE)
    await adapter._on_room_message(_event("/new", sender=BOB))

    (event,) = _dispatched(adapter)
    assert event.message_type == MessageType.COMMAND and event.text == "/new"
    assert event.source.user_id == BOB and event.source.shared_session is True
    assert adapter._session_store.rows == []


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_sessions_per_user", [False, True])
@pytest.mark.parametrize("group_sessions_per_user", [True, False])
async def test_observed_text_and_command_share_one_key(group_sessions_per_user, thread_sessions_per_user):
    """Room and real-thread lanes: observed chatter, an addressed text turn and a command from a
    different member resolve to ONE key under every per-user isolation setting."""
    for thread_id in (None, "$root"):
        adapter = _adapter(**OBSERVE)
        await adapter._on_room_message(_event("chatter", thread_id=thread_id, sender=ALICE))
        await adapter._on_room_message(_event("@hermes:example.org go", thread_id=thread_id, sender=BOB, mentioned=True))
        await adapter._on_room_message(_event("/model", thread_id=thread_id, sender=ALICE))
        sources = [*adapter._session_store.sources, *(e.source for e in _dispatched(adapter))]
        keys = {build_session_key(SessionSource.from_dict(s.to_dict()), group_sessions_per_user=group_sessions_per_user,
                                  thread_sessions_per_user=thread_sessions_per_user) for s in sources}
        expected = f"agent:main:matrix:group:{ROOM}" + (f":{thread_id}" if thread_id else "")
        assert keys == {expected}, thread_id
        assert len(_dispatched(adapter)) == 2


@pytest.mark.asyncio
async def test_thread_require_mention_drop_inside_a_bot_thread_is_observed_into_that_thread():
    adapter = _adapter(thread_require_mention=True, **OBSERVE)
    await adapter._threads.mark_async("$root")
    await adapter._on_room_message(_event("side note", thread_id="$root", sender=BOB))

    adapter.handle_message.assert_not_awaited()
    (source,) = adapter._session_store.sources
    assert build_session_key(source) == f"agent:main:matrix:group:{ROOM}:$root"


def test_two_members_never_merge_into_one_batched_turn():
    """The shared session keeps the sender in the text-batch key, once (base ``shared_sender_suffix``)."""
    from gateway.platforms.event import MessageEvent

    adapter = _adapter(**OBSERVE)
    keys = [adapter._text_batch_key(MessageEvent(text="hi", source=SessionSource(
        platform=Platform.MATRIX, chat_id=ROOM, chat_type="group", user_id=uid, shared_session=True)))
        for uid in (ALICE, BOB)]
    assert keys[0] != keys[1] and [key.count(":from:") for key in keys] == [1, 1]


# ── Real store + gateway history builder ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_observed_rows_persist_and_reach_the_addressed_turn_as_context_only(tmp_path, caplog):
    from gateway.run import _OBSERVED_GROUP_CONTEXT_HEADER, _build_gateway_agent_history, \
        _wrap_current_message_with_observed_context

    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    adapter = _adapter(store=store, **OBSERVE)
    caplog.set_level(logging.WARNING)
    try:
        await adapter._on_room_message(_event("deploy is at 5", sender=ALICE))
        await adapter._on_room_message(_event("@hermes:example.org when is deploy?", sender=BOB, mentioned=True))
        (event,) = _dispatched(adapter)
        history = store.load_transcript(store.get_or_create_session(event.source).session_id)
    finally:
        store.close_all_db_handles()

    assert [row["content"] for row in history if row.get("observed")] == [f"[alice|{ALICE}]\ndeploy is at 5"]
    assert "Ignoring corrupt message timestamp" not in caplog.text
    replay, observed = _build_gateway_agent_history(history, channel_prompt=event.channel_prompt)
    assert replay == [] and observed == f"[alice|{ALICE}]\ndeploy is at 5"
    wrapped = _wrap_current_message_with_observed_context(event.text, observed)
    assert wrapped.startswith(_OBSERVED_GROUP_CONTEXT_HEADER) and wrapped.endswith(event.text)
    # Without the observe prompt (feature off) the same rows replay as ordinary turns, as before.
    replay_off, observed_off = _build_gateway_agent_history(history, channel_prompt=None)
    assert observed_off is None and len(replay_off) == 1


def test_gateway_authorizes_the_routed_turn_by_its_real_sender(monkeypatch):
    """Routing onto the shared session must not cost an allowed member admission (user_id kept)."""
    from gateway.run import GatewayRunner

    monkeypatch.setenv("MATRIX_ALLOWED_USERS", BOB)
    runner = object.__new__(GatewayRunner)
    runner.pairing_store = SimpleNamespace(is_approved=lambda *_a, **_kw: False)
    routed = SessionSource(platform=Platform.MATRIX, chat_id=ROOM, chat_type="group", user_id=BOB,
                           user_name="bob", shared_session=True)
    assert runner._is_user_authorized(routed) is True
    assert runner._is_user_authorized(SessionSource(
        platform=Platform.MATRIX, chat_id=ROOM, chat_type="group", user_id="@mallory:example.org",
        shared_session=True)) is False


def test_yaml_bridge_carries_the_observe_keys(monkeypatch):
    import os

    from plugins.platforms.matrix.adapter import _apply_yaml_config
    from plugins.platforms.matrix.group_observe import ObserveSettings

    for name in ("MATRIX_OBSERVE_UNMENTIONED_GROUP_MESSAGES", "MATRIX_OBSERVE_ALLOWED_ROOMS"):
        monkeypatch.setenv(name, "")  # restored (unset) at teardown even though the bridge writes it
        monkeypatch.delenv(name)
    cfg = {"observe_unmentioned_group_messages": True, "observe_allowed_rooms": [ROOM, OTHER_ROOM]}
    _apply_yaml_config({"matrix": cfg}, cfg)
    assert os.environ["MATRIX_OBSERVE_UNMENTIONED_GROUP_MESSAGES"] == "true"
    assert os.environ["MATRIX_OBSERVE_ALLOWED_ROOMS"] == f"{ROOM},{OTHER_ROOM}"
    settings = ObserveSettings.from_config(PlatformConfig(enabled=True, extra={}))
    assert settings == ObserveSettings(enabled=True, rooms=frozenset({ROOM, OTHER_ROOM}))


@pytest.mark.parametrize("raw", [[r"\bada\b", r"^helper\b"], r"\bad{1,2}a\b"])
def test_yaml_bridge_carries_mention_patterns(monkeypatch, raw):
    """``matrix.mention_patterns`` bridges as JSON (Telegram parity): a YAML string with a comma
    stays one pattern, a list stays a list, and the adapter compiles it from the env rung."""
    from plugins.platforms.matrix.adapter import _apply_yaml_config
    from plugins.platforms.matrix.mention_patterns import compile_matrix_mention_patterns

    monkeypatch.setenv("MATRIX_MENTION_PATTERNS", "")
    monkeypatch.delenv("MATRIX_MENTION_PATTERNS")
    cfg = {"mention_patterns": raw}
    _apply_yaml_config({"matrix": cfg}, cfg)
    compiled = compile_matrix_mention_patterns(PlatformConfig(enabled=True, extra={}))
    assert [p.pattern for p in compiled] == (raw if isinstance(raw, list) else [raw])
    assert all(p.flags & re.IGNORECASE for p in compiled)
