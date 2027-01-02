"""Tests for gateway.chat_mute — the /mute per-chat silence store and gate.

The mute is a harness-level state command: while a chat is muted the gateway drops
conversational messages deterministically (idle and mid-run), and slash commands
(notably the second /mute that unmutes) always pierce it.
"""
from __future__ import annotations

import dataclasses
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import chat_mute
from gateway.chat_mute import clear_chat_mute, is_muted, parse_mute_duration, set_chat_mute
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import MessageEvent
from gateway.session import SessionEntry, SessionSource, build_session_key


@pytest.fixture(autouse=True)
def _isolated_store(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_mute, "get_process_hermes_home", lambda: tmp_path)
    yield tmp_path


def test_mute_intervals_judge_arrival_expire_and_fail_open(tmp_path):
    set_chat_mute("telegram:c1", duration_seconds=600, at=1000.0)
    assert is_muted("telegram:c1", at=1000.0) and is_muted("telegram:c1", at=1599.0)
    assert not is_muted("telegram:c1", at=999.0)  # sent before /mute arrived
    assert not is_muted("telegram:c1", at=1600.0)  # the timed mute ran out
    assert not is_muted("telegram:c2", at=1200.0) and not is_muted("work:telegram:c1", at=1200.0)
    # /mute <duration> while muted moves the end, never the start: text sent at 1010 and still in a
    # text batch stays muted. An unmute closes the interval at its arrival, and a later re-mute keeps
    # the earlier interval for messages a batch hands over late.
    set_chat_mute("telegram:c1", duration_seconds=60, at=1020.0)
    assert is_muted("telegram:c1", at=1010.0) and not is_muted("telegram:c1", at=1080.0)
    set_chat_mute("telegram:c1", at=1100.0)
    assert clear_chat_mute("telegram:c1", at=1150.0) is True
    assert clear_chat_mute("telegram:c1", at=1160.0) is False
    set_chat_mute("telegram:c1", at=1200.0)
    assert is_muted("telegram:c1", at=1010.0) and is_muted("telegram:c1", at=1120.0)
    assert not is_muted("telegram:c1", at=1170.0) and is_muted("telegram:c1", at=1250.0)
    set_chat_mute("telegram:c3", duration_seconds=0, at=2000.0)
    assert not is_muted("telegram:c3", at=2000.0)  # zero is an instant expiry, never indefinite
    # An unreadable store (bad JSON, bad UTF-8) reads as "nothing muted", never an exception.
    for junk in (b"{not json", b"\xff\xfe\x00garbage"):
        (tmp_path / ".chat_mutes.json").write_bytes(junk)
        assert not is_muted("telegram:c1")


@pytest.mark.asyncio
async def test_a_text_batch_never_spans_a_mute_toggle():
    """Telegram-style batching holds text a moment but runs /mute at once: /mute dispatches the text
    still waiting, on its own, so it and the text after the toggle get their own verdicts."""
    from plugins.platforms.discord.adapter import DiscordAdapter
    from tests.waiting import async_wait_until

    adapter = object.__new__(DiscordAdapter)
    adapter._platform = adapter.platform = Platform.DISCORD
    adapter.config = PlatformConfig(enabled=True, token="***")
    adapter._pending_text_batches, adapter._pending_text_batch_tasks = {}, {}
    adapter._text_batch_delay_seconds = adapter._text_batch_split_delay_seconds = 30.0
    adapter._active_sessions, adapter._pending_messages, adapter._background_tasks = {}, {}, set()
    adapter.handle_message = AsyncMock()
    runner = _runner()
    runner._intake_adapter_for = lambda source: adapter

    def chat(text):
        return MessageEvent(text=text, source=SessionSource(platform=Platform.DISCORD, chat_id="c9", chat_type="dm"))

    adapter._enqueue_text_event(chat("before"))
    assert "/mute" in await runner._handle_message(chat("/mute"))
    adapter._enqueue_text_event(chat("after"))
    await async_wait_until(lambda: adapter.handle_message.await_count == 1, timeout=5, what="the earlier text ran")
    assert adapter.handle_message.await_args.args[0].text == "before"
    assert adapter._pending_text_batches[adapter._text_batch_key(chat("after"))].text == "after"
    for task in adapter._pending_text_batch_tasks.values():
        task.cancel()


@pytest.mark.asyncio
async def test_mute_from_one_member_splits_every_members_text_batch():
    """In a shared group session text batches are per sender; /mute from one member still splits
    another member's waiting text from what that member sends after the toggle, and each batch
    gets its own verdict (the earlier text runs, the later text is dropped)."""
    from plugins.platforms.discord.adapter import DiscordAdapter
    from tests.waiting import async_wait_until

    adapter = object.__new__(DiscordAdapter)
    adapter._platform = adapter.platform = Platform.DISCORD
    adapter.config = PlatformConfig(enabled=True, token="***", extra={"group_sessions_per_user": False})
    adapter._pending_text_batches, adapter._pending_text_batch_tasks = {}, {}
    adapter._text_batch_delay_seconds = adapter._text_batch_split_delay_seconds = 30.0
    adapter._active_sessions, adapter._pending_messages, adapter._background_tasks = {}, {}, set()
    adapter.handle_message = AsyncMock()
    runner = _runner()
    runner._intake_adapter_for = lambda source: adapter

    def chat(text, user_id, at, chat_id="g9"):
        event = MessageEvent(text=text, source=SessionSource(
            platform=Platform.DISCORD, chat_id=chat_id, chat_type="group", user_id=user_id))
        event._received_at = at
        return event

    now = time.time()
    adapter._enqueue_text_event(chat("alice before", "alice", now - 1))
    adapter._enqueue_text_event(chat("carol before", "carol", now - 1))
    adapter._enqueue_text_event(chat("other chat", "alice", now - 1, chat_id="g8"))
    assert "/mute" in await runner._handle_message(chat("/mute", "bob", now))
    after = chat("alice after", "alice", now + 1)
    adapter._enqueue_text_event(after)
    await async_wait_until(lambda: adapter.handle_message.await_count == 2, timeout=5, what="the earlier text ran")
    assert sorted(call.args[0].text for call in adapter.handle_message.await_args_list) == ["alice before", "carol before"]
    assert sorted(event.text for event in adapter._pending_text_batches.values()) == ["alice after", "other chat"]
    assert runner._mute_drops(after)
    for task in adapter._pending_text_batch_tasks.values():
        task.cancel()


@pytest.mark.parametrize(
    "arg,expected",
    [
        ("", (True, None)),
        ("30", (True, 1800.0)),
        ("2h", (True, 7200.0)),
        ("3 days", (True, 259200.0)),
        ("0", (False, None)),
        ("garbage", (False, None)),
    ],
)
def test_parse_mute_duration(arg, expected):
    assert parse_mute_duration(arg) == expected


def _source(bot=None) -> SessionSource:
    return SessionSource(platform=Platform.TELEGRAM, user_id="u1", chat_id="c1",
                         user_name="tester", chat_type="dm", profile=bot)


def _event(text: str, bot=None, received_at=None) -> MessageEvent:
    event = MessageEvent(text=text, source=_source(bot), message_id="m1")
    if received_at is not None:
        event._received_at = received_at
    return event


def _runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")})
    adapter = MagicMock()
    adapter.send = AsyncMock()
    adapter._pending_messages = {}
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    # The receiving bot's profile (its own resolver is tested with voice mode): None = default bot.
    runner._adapter_profile_for_source = lambda source: source.profile
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = SessionEntry(
        session_key=build_session_key(_source()), session_id="sess-1",
        created_at=datetime.now(), updated_at=datetime.now(),
        platform=Platform.TELEGRAM, chat_type="dm", total_tokens=0,
    )
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._session_db = MagicMock()
    runner._session_db.get_session_title.return_value = None
    runner._is_user_authorized = lambda _source: True
    runner._handle_message_with_agent = AsyncMock(return_value="agent reply")
    return runner


@pytest.mark.asyncio
async def test_muted_chat_drops_text_by_arrival_while_commands_and_queued_turns_pierce():
    """/mute through the real handler silences a person's text by when it ARRIVED: text sent just
    before /mute still runs, text sent while muted stays dropped after the second /mute. /status
    still dispatches, a turn the gateway already accepted (a /queue) is never re-judged, and a
    second bot in the same chat keeps its own state."""
    runner = _runner()
    runner._handle_status_command = AsyncMock(return_value="status ok")
    early = _event("sent before the mute", received_at=time.time() - 5)  # still in a text batch

    assert "/mute" in await runner._handle_message(_event("/mute"))
    late = _event("hello there")
    assert await runner._handle_message(late) is None
    runner._handle_message_with_agent.assert_not_awaited()
    assert await runner._handle_message(_event("/status")) == "status ok"
    queued = runner._queued_turn_event(_event("/queue later"), "later", False)
    runner._enqueue_fifo(build_session_key(_source()), queued, runner.adapters[Platform.TELEGRAM])
    assert await runner._handle_message(queued) == "agent reply"
    assert await runner._handle_message(_event("hi other bot", bot="work")) == "agent reply"
    # Flushed now, and rewritten by a plugin on the way (a dataclasses.replace copy): still pre-mute.
    assert await runner._handle_message(dataclasses.replace(early, text="rewritten")) == "agent reply"

    assert "listening" in await runner._handle_message(_event("/mute"))
    runner._handle_message_with_agent.reset_mock()
    assert await runner._handle_message(late) is None  # flushed after the unmute: still dropped
    assert await runner._handle_message(_event("hello again")) == "agent reply"


@pytest.mark.asyncio
async def test_muted_chat_text_never_reaches_a_running_turn_but_answers_its_approval():
    """Mid-run, a muted chat's text neither steers, interrupts nor queues behind the turn; a bare
    "yes" to the approval the running turn is blocked on still answers it."""
    runner = _runner()
    runner._is_user_authorized_for_source = lambda _s: True
    runner._admit_bot_message_for_source = lambda _s: True
    runner._admit_bot_chain = lambda _e: True
    runner._effective_busy_input_mode = MagicMock(side_effect=AssertionError("reached busy routing"))
    runner._queue_or_replace_pending_event = MagicMock()
    runner._route_plaintext_approval_while_busy = AsyncMock(return_value=False)
    set_chat_mute("telegram:c1")
    key = build_session_key(_source())

    event = _event("stop talking")
    assert await runner._handle_active_session_busy_message(event, key) is True
    assert (event.gateway_status, event.gateway_drop_reason) == ("DROP", "muted")
    assert not event._gateway_accepted
    runner._queue_or_replace_pending_event.assert_not_called()
    runner._route_plaintext_approval_while_busy.assert_awaited_once()
    runner._route_plaintext_approval_while_busy.return_value = True
    approval = _event("yes")
    assert await runner._handle_active_session_busy_message(approval, key)
    assert (approval.gateway_status, approval.gateway_drop_reason) == ("ACK", None)
