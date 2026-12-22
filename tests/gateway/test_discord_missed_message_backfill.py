"""Tests for Discord missed-message startup backfill."""

import asyncio
import datetime as dt
import sys
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome


def _ensure_discord_mock():
    if "discord" in sys.modules and hasattr(sys.modules["discord"], "__file__"):
        return

    discord_mod = MagicMock()
    discord_mod.Intents.default.return_value = MagicMock()
    discord_mod.Client = MagicMock
    discord_mod.File = MagicMock
    discord_mod.DMChannel = type("DMChannel", (), {})
    discord_mod.Thread = type("Thread", (), {})
    discord_mod.ForumChannel = type("ForumChannel", (), {})
    discord_mod.ui = SimpleNamespace(View=object, button=lambda *a, **k: (lambda fn: fn), Button=object)
    discord_mod.ButtonStyle = SimpleNamespace(success=1, primary=2, secondary=2, danger=3, green=1, grey=2, blurple=2, red=3)
    discord_mod.Color = SimpleNamespace(orange=lambda: 1, green=lambda: 2, blue=lambda: 3, red=lambda: 4, purple=lambda: 5)
    discord_mod.Interaction = object
    discord_mod.Embed = MagicMock
    discord_mod.Object = lambda *, id: SimpleNamespace(id=id)
    discord_mod.app_commands = SimpleNamespace(
        describe=lambda **kwargs: (lambda fn: fn),
        choices=lambda **kwargs: (lambda fn: fn),
        Choice=lambda **kwargs: SimpleNamespace(**kwargs),
    )

    ext_mod = MagicMock()
    commands_mod = MagicMock()
    commands_mod.Bot = MagicMock
    ext_mod.commands = commands_mod

    sys.modules.setdefault("discord", discord_mod)
    sys.modules.setdefault("discord.ext", ext_mod)
    sys.modules.setdefault("discord.ext.commands", commands_mod)


_ensure_discord_mock()

import discord
from plugins.platforms.discord.adapter import (
    DiscordAdapter,
    _apply_yaml_config,
)


class FakeChannel:
    def __init__(self, channel_id=123, history_messages=None, parent_id=None):
        self.id = channel_id
        self.parent_id = parent_id
        self.name = "wiki-inbox"
        self.guild = SimpleNamespace(id=777, name="emo")
        self.topic = None
        self._history_messages = list(history_messages or [])

    def history(self, **kwargs):
        async def _gen():
            for message in self._history_messages:
                yield message

        return _gen()


@pytest.fixture
def adapter(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = PlatformConfig(enabled=True, token="fake-token")
    adapter = DiscordAdapter(config)
    bot_user = SimpleNamespace(id=999, bot=True, display_name="Hermes", name="hermes")
    adapter._client = SimpleNamespace(user=bot_user, get_channel=lambda _id: None)
    adapter._ready_event.set()
    adapter._handle_message = AsyncMock(return_value=True)
    monkeypatch.setenv("DISCORD_MISSED_MESSAGE_BACKFILL", "true")
    monkeypatch.setenv("DISCORD_ALLOW_ALL_USERS", "true")
    return adapter


def make_message(*, message_id=1, author_id=42, content="please ingest", reactions=None, channel=None, mentions=None):
    channel = channel or FakeChannel()
    return SimpleNamespace(
        id=message_id,
        content=content,
        reactions=list(reactions or []),
        author=SimpleNamespace(id=author_id, bot=False, display_name="Emo", name="emo"),
        channel=channel,
        guild=getattr(channel, "guild", None),
        created_at=datetime.now(dt.UTC),
        attachments=[],
        mentions=list(mentions or []),
        reference=None,
        type=discord.MessageType.default,
    )


def make_bot_message(*, message_id=1, content="please ingest", channel=None, mentions=None):
    message = make_message(
        message_id=message_id,
        content=content,
        channel=channel,
        mentions=mentions,
    )
    message.author.bot = True
    return message


@pytest.mark.asyncio
async def test_configured_bot_sender_is_left_for_shared_ingress_policy(adapter, monkeypatch):
    bot_user = adapter._client.user
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", "mentions")
    message = make_bot_message(
        message_id=98,
        content=f"<@{bot_user.id}> run this",
        mentions=[bot_user],
    )

    assert await adapter._should_backfill_discord_message(message) is True


@pytest.mark.asyncio
async def test_should_not_backfill_message_with_non_down_bot_response(adapter):
    bot_reply = SimpleNamespace(
        id=2,
        content="Done — captured it.",
        author=SimpleNamespace(id=999, bot=True),
        reference=SimpleNamespace(message_id=1),
        created_at=datetime.now(dt.UTC),
    )
    channel = FakeChannel(history_messages=[bot_reply])
    message = make_message(message_id=1, channel=channel)

    assert await adapter._should_backfill_discord_message(message) is False


@pytest.mark.asyncio
async def test_parent_channel_unreferenced_bot_message_does_not_suppress_backfill(adapter):
    unrelated_bot_post = SimpleNamespace(
        id=2,
        content="Done — captured a different item.",
        author=SimpleNamespace(id=999, bot=True),
        reference=None,
        created_at=datetime.now(dt.UTC),
    )
    channel = FakeChannel(history_messages=[unrelated_bot_post])
    message = make_message(message_id=1, channel=channel)

    assert await adapter._should_backfill_discord_message(message) is True


@pytest.mark.asyncio
async def test_thread_unreferenced_bot_message_does_not_mask_request(adapter):
    bot_post = SimpleNamespace(
        id=2,
        content="Done — captured a different request.",
        author=SimpleNamespace(id=999, bot=True),
        reference=None,
        created_at=datetime.now(dt.UTC),
    )
    thread = FakeChannel(channel_id=456, parent_id=123, history_messages=[bot_post])
    message = make_message(message_id=1, channel=thread)

    assert await adapter._should_backfill_discord_message(message) is True


@pytest.mark.asyncio
async def test_backfills_when_only_down_notice_exists(adapter):
    down_notice = SimpleNamespace(
        id=2,
        content="The agent is down right now.",
        author=SimpleNamespace(id=999, bot=True),
        reference=SimpleNamespace(message_id=1),
        created_at=datetime.now(dt.UTC),
    )
    channel = FakeChannel(history_messages=[down_notice])
    message = make_message(message_id=1, channel=channel)

    assert await adapter._should_backfill_discord_message(message) is True


@pytest.mark.asyncio
async def test_generic_unavailable_response_counts_as_completed(adapter):
    bot_reply = SimpleNamespace(
        id=2,
        content="That package is unavailable on this platform.",
        author=SimpleNamespace(id=999, bot=True),
        reference=SimpleNamespace(message_id=1),
        created_at=datetime.now(dt.UTC),
    )
    channel = FakeChannel(history_messages=[bot_reply])
    message = make_message(message_id=1, channel=channel)

    assert await adapter._should_backfill_discord_message(message) is False


@pytest.mark.asyncio
async def test_run_backfill_dispatches_unaddressed_messages(adapter, monkeypatch):
    bot_user = adapter._client.user
    message = make_message(
        message_id=1,
        content=f"<@{bot_user.id}> please ingest",
        mentions=[bot_user],
    )

    async def fake_candidates(_channels):
        yield message

    monkeypatch.setenv("DISCORD_MISSED_MESSAGE_BACKFILL_CHANNELS", "123")
    monkeypatch.setattr(adapter, "_iter_missed_message_backfill_candidates", fake_candidates)
    monkeypatch.setattr(adapter, "_should_backfill_discord_message", AsyncMock(return_value=True))
    monkeypatch.setattr(adapter, "_missed_message_backfill_max_dispatches", lambda: 10)
    monkeypatch.setattr(adapter, "_missed_message_backfill_channels", lambda: {"123"})
    monkeypatch.setattr("asyncio.sleep", AsyncMock())

    await adapter._run_missed_message_backfill()

    adapter._handle_message.assert_awaited_once_with(
        message,
        role_authorized=False,
        recovered=True,
    )


@pytest.mark.asyncio
async def test_repeated_ready_coalesces_instead_of_cancelling_active_recovery(adapter):
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_recovery():
        started.set()
        await release.wait()

    first = asyncio.create_task(slow_recovery())
    adapter._missed_message_backfill_task = first
    await started.wait()

    second = adapter._ensure_missed_message_backfill_task()

    assert second is first
    assert first.cancelled() is False
    release.set()
    await first


@pytest.mark.asyncio
async def test_recovered_mention_reuses_live_auth_and_mention_gates(adapter, monkeypatch):
    bot_user = adapter._client.user
    monkeypatch.delenv("DISCORD_ALLOW_ALL_USERS", raising=False)
    denied = make_message(
        message_id=1,
        author_id=41,
        content=f"<@{bot_user.id}> denied",
        mentions=[bot_user],
    )
    allowed = make_message(
        message_id=2,
        content=f"<@{bot_user.id}> allowed",
        mentions=[bot_user],
    )

    monkeypatch.setattr(
        adapter,
        "_is_allowed_user",
        lambda user_id, *_a, **_kw: user_id == str(allowed.author.id),
    )

    assert await adapter._dispatch_recovered_message(denied) is False
    assert await adapter._dispatch_recovered_message(allowed) is True
    adapter._handle_message.assert_awaited_once_with(
        allowed,
        role_authorized=False,
        recovered=True,
    )


def test_missed_message_backfill_config_stays_per_adapter():
    first_extra = _apply_yaml_config(
        {},
        {
            "missed_message_backfill": {
                "enabled": True,
                "channels": ["111"],
                "window_seconds": 60,
                "limit": 5,
                "max_dispatches": 2,
            }
        },
    )
    second_extra = _apply_yaml_config(
        {},
        {
            "missed_message_backfill": {
                "enabled": False,
                "channels": ["222"],
                "window_seconds": 120,
                "limit": 6,
                "max_dispatches": 3,
            }
        },
    )

    first = DiscordAdapter(PlatformConfig(enabled=True, token="one", extra=first_extra or {}))
    second = DiscordAdapter(PlatformConfig(enabled=True, token="two", extra=second_extra or {}))

    assert first._missed_message_backfill_enabled() is True
    assert first._missed_message_backfill_channels() == {"111"}
    assert first._missed_message_backfill_window_seconds() == 60
    assert first._missed_message_backfill_limit() == 5
    assert first._missed_message_backfill_max_dispatches() == 2
    assert second._missed_message_backfill_enabled() is False
    assert second._missed_message_backfill_channels() == {"222"}
    assert second._missed_message_backfill_window_seconds() == 120
    assert second._missed_message_backfill_limit() == 6
    assert second._missed_message_backfill_max_dispatches() == 3


def test_explicit_empty_backfill_channel_list_disables_the_scan(monkeypatch):
    """``channels: []`` is the operator saying "scan nothing" — it must not fall through to the
    allowed ∪ free-response default (which would scan channels they disabled). The default
    ``channels: ""`` still falls through."""
    monkeypatch.setenv("DISCORD_ALLOWED_CHANNELS", "555")
    explicit = DiscordAdapter(PlatformConfig(
        enabled=True, token="one", extra={"missed_message_backfill": {"enabled": True, "channels": []}}))
    assert explicit._missed_message_backfill_channels() == set()
    default = DiscordAdapter(PlatformConfig(
        enabled=True, token="two", extra={"missed_message_backfill": {"enabled": True, "channels": ""}}))
    assert "555" in default._missed_message_backfill_channels()


def test_recovery_ledger_prunes_expired_rows(adapter):
    old = (datetime.now(dt.UTC) - dt.timedelta(days=31)).isoformat()

    def insert_old_rows(conn):
        conn.execute(
            "INSERT INTO discord_messages "
            "(message_id, status, updated_at) VALUES ('old-message', 'responded', ?)",
            (old,),
        )
        conn.execute(
            "INSERT INTO discord_recovery_scans "
            "(scan_id, started_at, completed_at, status, channels, window_seconds, limit_count) "
            "VALUES ('old-scan', ?, ?, 'success', '[]', 3600, 10)",
            (old, old),
        )

    adapter._with_discord_recovery_db(insert_old_rows)
    adapter._discord_recovery_store._initialized = False
    adapter._with_discord_recovery_db(lambda _conn: None)

    def count_old(conn):
        messages = conn.execute(
            "SELECT COUNT(*) FROM discord_messages WHERE message_id='old-message'"
        ).fetchone()[0]
        scans = conn.execute(
            "SELECT COUNT(*) FROM discord_recovery_scans WHERE scan_id='old-scan'"
        ).fetchone()[0]
        return messages, scans

    assert adapter._with_discord_recovery_db(count_old) == (0, 0)


@pytest.mark.asyncio
async def test_send_offloads_final_delivery_ledger_write(adapter, monkeypatch):
    channel = FakeChannel(channel_id=123)
    channel.send = AsyncMock(return_value=SimpleNamespace(id=9011))
    channel.fetch_message = AsyncMock()
    adapter._client.get_channel = lambda _channel_id: channel

    def slow_record(**_kwargs):
        import time
        time.sleep(0.1)

    monkeypatch.setattr(adapter, "_record_discord_response", slow_record)
    sending = asyncio.create_task(
        adapter.send(
            "123",
            "done",
            reply_to="104",
            metadata={"notify": True},
        )
    )
    await asyncio.sleep(0.01)

    assert sending.done() is False
    assert (await sending).success is True


def test_final_delivery_remains_complete_after_processing_hook(adapter):
    message = make_message(message_id=91)
    event = MessageEvent(
        text=message.content,
        message_type=MessageType.TEXT,
        raw_message=message,
        message_id=str(message.id),
    )

    adapter._record_discord_processing_start(event, emoji_ack=False)
    adapter._record_discord_response(
        reply_to="91",
        result=SimpleNamespace(success=True, message_id="9004"),
        content="Done",
        final=True,
    )
    adapter._record_discord_processing_complete(event, ProcessingOutcome.SUCCESS)

    assert adapter._discord_message_is_persistently_complete("91") is True


@pytest.mark.asyncio
async def test_unthreaded_final_reply_records_recovery_completion(adapter):
    """The ledger anchor must survive reply_to_mode=off's visual suppression."""
    adapter._reply_to_mode = "off"
    channel = FakeChannel(channel_id=123)
    channel.send = AsyncMock(return_value=SimpleNamespace(id=9005))
    adapter._client.get_channel = lambda _channel_id: channel
    message = make_message(message_id=92, channel=channel)
    adapter._record_discord_message_seen(message, status="processing")

    result = await adapter.send(
        "123",
        "Done",
        metadata={"notify": True, "reply_to_message_id": "92"},
    )

    assert result.success is True
    assert channel.send.await_args.kwargs["reference"] is None
    assert adapter._discord_message_is_persistently_complete("92") is True


@pytest.mark.asyncio
async def test_iter_candidates_keeps_latest_messages_when_window_exceeds_limit(adapter, monkeypatch):
    class RealisticChannel(FakeChannel):
        def history(self, **kwargs):
            async def _gen():
                messages = list(self._history_messages)
                if not kwargs["oldest_first"]:
                    messages.reverse()
                for message in messages[:kwargs["limit"]]:
                    yield message

            return _gen()

    channel = RealisticChannel(
        channel_id=123,
        history_messages=[
            make_message(message_id=1),
            make_message(message_id=2),
            make_message(message_id=3),
            make_message(message_id=4),
        ],
    )
    adapter._client.get_channel = lambda _channel_id: channel
    monkeypatch.setattr(adapter, "_missed_message_backfill_limit", lambda: 3)

    got = []
    async for msg in adapter._iter_missed_message_backfill_candidates({"123"}):
        got.append(msg.id)

    assert got == [2, 3, 4]


@pytest.mark.asyncio
async def test_iter_candidates_skips_obfuscated_channel_on_explicit_ids(adapter, monkeypatch):
    """A channel the bot lost VIEW_CHANNEL on (Discord obfuscation) is dropped even when
    listed by explicit id — history reads on it always fail (#90154)."""
    from gateway.platforms.helpers import DISCORD_CHANNEL_OBFUSCATED_FLAG

    visible = FakeChannel(channel_id=1, history_messages=[make_message(message_id=11)])
    hidden = FakeChannel(channel_id=2, history_messages=[make_message(message_id=22)])
    hidden.name = "___hidden___"
    hidden.flags = SimpleNamespace(value=DISCORD_CHANNEL_OBFUSCATED_FLAG)
    adapter._client.get_channel = lambda channel_id: {1: visible, 2: hidden}[channel_id]

    got = [msg.id async for msg in adapter._iter_missed_message_backfill_candidates({"1", "2"})]

    assert got == [11]


def test_success_outcome_completes_row_without_reply_anchor(adapter):
    """A delivered final with no Discord reply anchor (reply_to_mode=off, streamed edit, media-only
    reply) must still complete the ledger row, or backfill re-dispatches it on every reconnect."""
    message = make_message(message_id=93)
    event = MessageEvent(text=message.content, message_type=MessageType.TEXT, raw_message=message, message_id="93")

    adapter._record_discord_processing_start(event, emoji_ack=False)
    adapter._record_discord_processing_complete(event, ProcessingOutcome.SUCCESS)
    assert adapter._discord_message_is_persistently_complete("93") is True

    failed = make_message(message_id=94)
    failed_event = MessageEvent(text=failed.content, message_type=MessageType.TEXT, raw_message=failed, message_id="94")
    adapter._record_discord_processing_start(failed_event, emoji_ack=False)
    adapter._record_discord_processing_complete(failed_event, ProcessingOutcome.FAILURE)
    assert adapter._discord_message_is_persistently_complete("94") is False


@pytest.mark.asyncio
async def test_redispatch_of_one_message_is_bounded(adapter, monkeypatch):
    """A row that never completes is dispatched at most max_attempts times across scans, and a scan
    must not erase the in-flight claim of a dispatch that has not finished yet."""
    bot_user = adapter._client.user
    message = make_message(message_id=95, content=f"<@{bot_user.id}> please ingest", mentions=[bot_user])

    async def fake_candidates(_channels):
        yield message

    monkeypatch.setattr(adapter, "_iter_missed_message_backfill_candidates", fake_candidates)
    monkeypatch.setattr(adapter, "_missed_message_backfill_channels", lambda: {"123"})
    monkeypatch.setattr(adapter, "_missed_message_backfill_max_attempts", lambda: 2)

    # Dispatch leaves the row 'processing' (turn still running): back-to-back scans re-offer it.
    async def dispatch_and_stay_processing(msg, **_kwargs):
        adapter._record_discord_message_seen(msg, status="processing")
        return True

    adapter._handle_message = AsyncMock(side_effect=dispatch_and_stay_processing)
    for _ in range(3):
        adapter._dedup.discard("95")
        await adapter._run_missed_message_backfill()
    assert adapter._handle_message.await_count == 1  # active claim survives the scan's 'discovered' write

    # Claim expired (turn died): the lifetime cap still bounds total re-dispatch.
    def _expire(conn):
        conn.execute("UPDATE discord_messages SET status='failed' WHERE message_id='95'")
    adapter._with_discord_recovery_db(_expire)
    adapter._handle_message = AsyncMock(return_value=True)
    for _ in range(4):
        adapter._dedup.discard("95")
        await adapter._run_missed_message_backfill()
        adapter._with_discord_recovery_db(_expire)
    assert adapter._handle_message.await_count == 1  # attempts: 1 (above) + 1 == max_attempts


@pytest.mark.asyncio
async def test_stored_cursor_cannot_widen_scan_window_or_leak_into_threads(adapter):
    """after = max(cursor, now - window): an old cursor must not resurrect messages outside the window,
    and a parent channel's cursor is never applied to its child threads."""
    class RecordingChannel(FakeChannel):
        def __init__(self, *args, threads=(), **kwargs):
            super().__init__(*args, **kwargs)
            self.threads = list(threads)
            self.seen_after = []

        def history(self, **kwargs):
            self.seen_after.append(kwargs["after"])
            return super().history(**kwargs)

    thread = RecordingChannel(channel_id=456, parent_id=123)
    channel = RecordingChannel(channel_id=123, threads=[thread])
    window_floor = datetime.now(dt.UTC) - dt.timedelta(hours=1)
    old_cursor = ((int((window_floor - dt.timedelta(hours=11)).timestamp() * 1000) - 1420070400000) << 22)
    fresh_cursor = ((int((window_floor + dt.timedelta(minutes=30)).timestamp() * 1000) - 1420070400000) << 22)

    adapter._advance_discord_recovery_cursor("123", str(old_cursor))
    async for _ in adapter._iter_channel_and_thread_messages(channel, limit=10, after=window_floor, seen_channels=set()):
        pass
    assert channel.seen_after == [window_floor]  # stale cursor ignored
    assert thread.seen_after == [window_floor]  # parent's cursor not inherited

    adapter._advance_discord_recovery_cursor("123", str(fresh_cursor))
    async for _ in adapter._iter_channel_and_thread_messages(channel, limit=10, after=window_floor, seen_channels=set()):
        pass
    assert not isinstance(channel.seen_after[-1], dt.datetime)  # newer cursor narrows (discord.Object)
    assert thread.seen_after[-1] == window_floor


@pytest.mark.asyncio
async def test_native_steer_queued_as_a_turn_records_no_chat_message_row(adapter, monkeypatch):
    """A native /steer that falls back to a queued turn has no chat message: the interaction it came
    from must not become a backfill row once that turn runs and completes."""
    from gateway.run import _AGENT_PENDING_SENTINEL, _dequeue_pending_event
    from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

    channel = FakeChannel()
    interaction = SimpleNamespace(
        id=55555, channel=channel, channel_id=channel.id, guild_id=777, created_at=datetime.now(dt.UTC),
        user=SimpleNamespace(id=42, name="test", display_name="Test"))
    monkeypatch.setattr(adapter, "_slash_role_grant", lambda _: False)
    event = adapter._build_slash_event(interaction, "/steer follow-up marker")
    runner_type, runner, ctx, _ = _chain_runner_and_ctx({"final_response": "done", "messages": []})
    ctx.source, ctx.session_key = event.source, adapter._event_session_key(event)
    runner._delivery_adapter_for = runner._intake_adapter_for = lambda source: adapter
    runner._session_state(ctx.session_key).turn.agent = _AGENT_PENDING_SENTINEL

    await runner_type._busy_steer_command(runner, event, ctx.session_key, event.source)
    queued = _dequeue_pending_event(adapter, ctx.session_key)
    assert queued.text == "follow-up marker"
    await runner_type._run_agent_queued_followup(
        runner, ctx, adapter, queued.text, queued, "", {"interrupted": True, "messages": []}, None)

    rows = adapter._with_discord_recovery_db(lambda conn: conn.execute(
        "SELECT message_id, status FROM discord_messages").fetchall())
    assert rows == []


def _turn_event(message):
    from gateway.config import Platform
    from gateway.session import SessionSource
    source = SessionSource(platform=Platform.DISCORD, chat_id=str(message.channel.id), chat_type="group")
    return MessageEvent(text=message.content, message_type=MessageType.TEXT, source=source,
                        raw_message=message, message_id=str(message.id))


@pytest.mark.asyncio
async def test_abandoned_turn_releases_its_backfill_claim_on_owner_loop(adapter):
    """A turn whose coroutine is closed (GC, any thread) must not leave the message claimed as
    'processing' for 10 minutes: the owner loop records the failure, so backfill re-offers it."""
    from gateway.session import build_session_key
    from contextvars import Context, ContextVar
    scope = ContextVar("discord_scope", default="closer")
    scope.set("owner")
    recorded = []
    complete = adapter._record_discord_processing_complete

    def record(event, outcome):
        recorded.append(scope.get())
        return complete(event, outcome)

    adapter._record_discord_processing_complete = record
    message = make_message(message_id=96)
    event = _turn_event(message)
    adapter.config.typing_indicator = False
    entered, gate = asyncio.Event(), asyncio.Event()

    async def suspend(_event):
        entered.set()
        await gate.wait()

    adapter._message_handler = suspend
    turn = adapter._process_message_in_task(event, build_session_key(event.source))
    # Step the coroutine by hand (no Task may own it once closed), past the start hook's
    # worker-thread write, until it parks in the handler.
    waiting = turn.send(None)
    while not entered.is_set():
        done, _ = await asyncio.wait({waiting}, timeout=5)
        assert done, "start hook did not finish"
        waiting = turn.send(None)
    assert await adapter._should_backfill_discord_message(message) is False
    # Write the completion in the context that registered the message, not the closing thread.
    await asyncio.to_thread(Context().run, turn.close)
    deadline = asyncio.get_running_loop().time() + 5
    while not await adapter._should_backfill_discord_message(message):
        assert asyncio.get_running_loop().time() < deadline, "abandoned message still claimed"
        await asyncio.sleep(0.05)
    assert recorded == ["owner"]


@pytest.mark.asyncio
async def test_abandoning_a_superseded_turn_keeps_the_newer_claim(adapter):
    message = make_message(message_id=97)
    older, newer = _turn_event(message), _turn_event(message)
    await adapter.on_processing_start(older)
    await adapter.on_processing_start(newer)  # a re-dispatch of the same message took over
    await asyncio.to_thread(adapter.on_processing_abandoned, older)
    for _ in range(3):
        await asyncio.sleep(0)
    await asyncio.gather(*adapter._background_tasks)
    status = adapter._with_discord_recovery_db(lambda conn: conn.execute(
        "SELECT status FROM discord_messages WHERE message_id='97'").fetchone()[0])
    assert status == "processing"


def _hold_start_write(adapter, message_id):
    """Block the start hook's worker-thread write for one message until released."""
    import threading
    entered, release, landed = threading.Event(), threading.Event(), threading.Event()
    original = adapter._record_discord_processing_start

    def held(event, *, emoji_ack):
        if str(event.message_id) != message_id or entered.is_set():
            return original(event, emoji_ack=emoji_ack)
        entered.set()
        assert release.wait(5), "start write never released"
        original(event, emoji_ack=emoji_ack)
        landed.set()
    adapter._record_discord_processing_start = held
    return entered, release, landed


async def _close_during_start_write(adapter, event, entered):
    from gateway.session import build_session_key

    async def handler(_event):
        raise AssertionError("handler must not run")
    adapter._message_handler = handler
    turn = adapter._process_message_in_task(event, build_session_key(event.source))
    waiting = turn.send(None)
    deadline = asyncio.get_running_loop().time() + 5
    while not entered.is_set():  # step by hand until the start write is in its worker thread
        assert asyncio.get_running_loop().time() < deadline, "start write never began"
        await asyncio.wait({waiting}, timeout=0.01)
        if waiting.done():
            waiting = turn.send(None)
    await asyncio.to_thread(turn.close)
    for _ in range(3):
        await asyncio.sleep(0)
    # Let any abandonment write that does not wait for the start write land first.
    if adapter._background_tasks:
        await asyncio.wait(set(adapter._background_tasks), timeout=0.5)


def _status(adapter, message_id):
    return adapter._with_discord_recovery_db(lambda conn: conn.execute(
        "SELECT status FROM discord_messages WHERE message_id=?", (message_id,)).fetchone()[0])


@pytest.mark.asyncio
async def test_abandoning_during_the_start_write_still_releases_the_claim(adapter):
    """Closed while the start hook's 'processing' write is in its worker thread: the abandonment's
    failure write must land after it, or backfill skips the message for 10 minutes."""
    message = make_message(message_id=98)
    event = _turn_event(message)
    adapter.config.typing_indicator = False
    entered, release, landed = _hold_start_write(adapter, "98")
    await _close_during_start_write(adapter, event, entered)
    release.set()
    assert await asyncio.to_thread(landed.wait, 5)
    deadline = asyncio.get_running_loop().time() + 5
    while not await adapter._should_backfill_discord_message(message):
        assert asyncio.get_running_loop().time() < deadline, f"left claimed: {_status(adapter, '98')}"
        await asyncio.sleep(0.05)
    assert "98" not in adapter._turn_claims()


@pytest.mark.asyncio
async def test_start_write_of_an_abandoned_turn_cannot_clobber_a_newer_turn(adapter):
    message = make_message(message_id=99)
    older, newer = _turn_event(message), _turn_event(message)
    adapter.config.typing_indicator = False
    entered, release, landed = _hold_start_write(adapter, "99")
    await _close_during_start_write(adapter, older, entered)

    async def redispatch():  # a re-dispatch of the message takes over and completes
        await adapter.on_processing_start(newer)
        await adapter.on_processing_complete(newer, ProcessingOutcome.SUCCESS)
    newer_turn = asyncio.ensure_future(redispatch())
    await asyncio.wait({newer_turn}, timeout=0.5)  # may run ahead of the held start write
    release.set()
    await newer_turn
    assert await asyncio.to_thread(landed.wait, 5)
    if adapter._background_tasks:
        await asyncio.gather(*adapter._background_tasks)
    assert _status(adapter, "99") == "responded"


@pytest.mark.asyncio
async def test_cancelled_start_write_cannot_restore_processing(adapter):
    event = _turn_event(make_message(message_id=100))
    entered, release, landed = _hold_start_write(adapter, "100")
    start = asyncio.create_task(adapter.on_processing_start(event))
    assert await asyncio.to_thread(entered.wait, 5)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start
    finish = asyncio.create_task(adapter.on_processing_complete(event, ProcessingOutcome.CANCELLED))
    try:
        await asyncio.wait({finish}, timeout=0.2)
    finally:
        release.set()
    await asyncio.wait_for(finish, timeout=5)
    assert await asyncio.to_thread(landed.wait, 5)
    assert _status(adapter, "100") == "cancelled"
