"""Regression tests for active-session TEXT follow-up queueing.

When the agent is actively running, rapid text follow-ups should survive as
one next-turn pending message instead of clobbering each other. In
``busy_text_mode=queue`` those active follow-ups first pass through a short
debounce so bursty multi-message thoughts are merged before the active drain
hands off the next turn.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    BasePlatformAdapter,
    SendResult,
    merge_pending_message_event,
)
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key


def _make_event(
    text: str,
    chat_id: str = "12345",
    *,
    chat_type: str = "dm",
    user_id: str = "u1",
    user_name: str | None = None,
    thread_id: str | None = None,
    reply_to_message_id: str | None = None,
    reply_to_text: str | None = None,
    reply_to_author_id: str | None = None,
    reply_to_author_name: str | None = None,
    reply_to_is_own_message: bool = False,
) -> MessageEvent:
    source = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id=chat_id,
        chat_type=chat_type,
        user_id=user_id,
        user_name=user_name,
        thread_id=thread_id,
    )
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=source,
        message_id=f"msg-{text[:8]}",
        reply_to_message_id=reply_to_message_id,
        reply_to_text=reply_to_text,
        reply_to_author_id=reply_to_author_id,
        reply_to_author_name=reply_to_author_name,
        reply_to_is_own_message=reply_to_is_own_message,
    )


class _DummyAdapter(BasePlatformAdapter):  # type: ignore[misc]
    async def connect(self, *, is_reconnect: bool = False):
        pass

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return None

    async def send(self, *args, **kwargs):
        return SendResult(success=True, message_id="x")


def _make_initialized_adapter() -> BasePlatformAdapter:
    return _DummyAdapter(PlatformConfig(enabled=True, token="***"), Platform.TELEGRAM)


def _make_adapter() -> BasePlatformAdapter:
    """Build a BasePlatformAdapter without running its heavy __init__."""
    adapter = object.__new__(_DummyAdapter)
    adapter.config = PlatformConfig(enabled=True, token="***")
    adapter.platform = Platform.TELEGRAM
    adapter._message_handler = AsyncMock(return_value=None)
    adapter._busy_session_handler = None
    adapter._active_sessions = {}
    adapter._pending_messages = {}
    adapter._session_tasks = {}
    adapter._background_tasks = set()
    adapter._post_delivery_callbacks = {}
    adapter._expected_cancelled_tasks = set()
    adapter._fatal_error_code = None
    adapter._fatal_error_message = None
    adapter._fatal_error_retryable = True
    adapter._fatal_error_handler = None
    adapter._running = True
    adapter._busy_text_mode = "queue"
    adapter._busy_text_debounce_seconds = 0.1
    adapter._busy_text_hard_cap_seconds = 1.0
    adapter._text_debounce = {}
    adapter._auto_tts_default = False
    adapter._auto_tts_enabled_chats = set()
    adapter._auto_tts_disabled_chats = set()
    adapter._typing_paused = set()
    return adapter


def _debounced_event(adapter: BasePlatformAdapter, session_key: str) -> MessageEvent:
    return adapter._text_debounce[session_key].event


@pytest.mark.asyncio
async def test_non_dm_message_does_not_wait_for_topic_recovery_executor(monkeypatch):
    """Group messages must not queue behind the shared thread pool.

    Topic recovery only applies to Telegram DM topic mode. Offloading that
    no-op check for every group message makes ingress wait behind unrelated
    blocking jobs when the default executor is saturated.
    """
    adapter = _make_adapter()
    recovery = MagicMock(return_value=None)
    adapter.set_topic_recovery_fn(recovery)
    executor_called = False
    never_release = asyncio.Event()

    async def _blocked_to_thread(*args, **kwargs):
        nonlocal executor_called
        executor_called = True
        await never_release.wait()

    monkeypatch.setattr(asyncio, "to_thread", _blocked_to_thread)

    await asyncio.wait_for(
        adapter.handle_message(_make_event("/status", chat_type="group")),
        timeout=1.0,
    )
    await asyncio.sleep(0)

    assert executor_called is False
    recovery.assert_not_called()


@pytest.mark.asyncio
async def test_dm_topic_recovery_stays_offloaded(monkeypatch):
    """Real Telegram DM topic recovery must still run outside the event loop."""
    adapter = _make_adapter()
    recovery = MagicMock(return_value="topic-222")
    adapter.set_topic_recovery_fn(recovery)
    offloaded = False

    async def _inline_to_thread(func, *args, **kwargs):
        nonlocal offloaded
        offloaded = True
        return func(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _inline_to_thread)
    event = _make_event("hello", chat_type="dm", thread_id="1")
    original_source = event.source

    await adapter.handle_message(event)
    await asyncio.sleep(0)

    assert offloaded is True
    assert recovery.call_count == 1
    assert recovery.call_args.args[0] is original_source
    assert event.source.thread_id == "topic-222"


@pytest.mark.asyncio
async def test_rapid_text_followups_accumulate_instead_of_replacing():
    """Rapid TEXT follow-ups must all survive in the pending event."""
    adapter = _make_adapter()
    adapter._busy_text_mode = ""  # direct-merge behavior, no debounce
    first = _make_event("part one")
    session_key = build_session_key(first.source)
    adapter._active_sessions[session_key] = asyncio.Event()

    await adapter.handle_message(_make_event("part two"))
    await adapter.handle_message(_make_event("part three"))

    pending = adapter._pending_messages[session_key]
    assert pending.text == "part two\npart three"
    assert not adapter._active_sessions[session_key].is_set()


@pytest.mark.asyncio
async def test_debounce_resets_timer_on_new_arrival():
    adapter = _make_adapter()
    adapter._busy_text_debounce_seconds = 0.1

    first = _make_event("one")
    session_key = build_session_key(first.source)
    adapter._active_sessions[session_key] = asyncio.Event()

    await adapter.handle_message(first)
    task1 = adapter._text_debounce[session_key].task
    assert task1 is not None
    assert not task1.done()

    await adapter.handle_message(_make_event("two"))
    task2 = adapter._text_debounce[session_key].task
    assert task2 is not None
    assert task2 is not task1
    await asyncio.sleep(0)
    assert task1.cancelled() or task1.done()
    assert adapter._text_debounce[session_key].task is task2

    await adapter.handle_message(_make_event("three"))
    task3 = adapter._text_debounce[session_key].task
    assert task3 is not None
    assert task3 is not task2

    await asyncio.sleep(0.2)
    assert session_key not in adapter._text_debounce
    assert adapter._pending_messages[session_key].text == "one\ntwo\nthree"


@pytest.mark.asyncio
async def test_debounced_replies_to_different_messages_keep_each_reply():
    """A merged turn keeps one reply: a plain message joined by a reply takes that reply, and a
    reply to another message waits as its own turn instead of losing its quote."""
    adapter = _make_adapter()
    session_key = build_session_key(_make_event("x").source)
    adapter._active_sessions[session_key] = asyncio.Event()

    def reply(text, target):
        event = _make_event(text)
        event.reply_to_message_id, event.reply_to_text = target, f"quoted {target}"
        return event

    for event in (_make_event("one"), reply("two", "x"), reply("three", "y"), reply("four", "x")):
        await adapter.handle_message(event)
    assert await adapter._flush_text_debounce_now(session_key) is False  # the slot holds x
    pending = adapter._pending_messages.pop(session_key)  # the drain takes the next turn
    assert (pending.text, pending.reply_to_message_id, pending.reply_to_text) == ("one\ntwo\nfour", "x", "quoted x")
    assert await adapter._flush_text_debounce_now(session_key) is True
    queued = adapter._pending_messages[session_key]
    assert (queued.text, queued.reply_to_message_id, queued.reply_to_text) == ("three", "y", "quoted y")


@pytest.mark.asyncio
async def test_debounced_turns_that_fit_nowhere_wait_in_arrival_order():
    """With the slot and the buffer both holding other replies, a further reply or another
    sender's message waits as its own turn instead of being dropped or taking a wrong quote."""
    adapter = _make_adapter()
    adapter.config.extra["group_sessions_per_user"] = False  # one shared room session
    session_key = adapter._event_session_key(_make_event("x", chat_type="group"))
    adapter._active_sessions[session_key] = asyncio.Event()

    def message(text, user_id, target=None):
        event = _make_event(text, chat_type="group", user_id=user_id)
        if target:
            event.reply_to_message_id, event.reply_to_text = target, f"quoted {target}"
        return event

    for event in (message("about x", "u1", "x"), message("about y", "u1", "y"),
                  message("mine", "u2"), message("about z", "u1", "z")):
        await adapter.handle_message(event)
    turns = []
    for _ in range(5):  # each turn's exit: flush the buffer if it fits, then the drain takes the slot
        await adapter._flush_text_debounce_now(session_key)
        if (turn := adapter._pending_messages.pop(session_key, None)) is None:
            break
        turns.append((turn.text, turn.source.user_id, turn.reply_to_text))
    assert turns == [("about x", "u1", "quoted x"), ("about y", "u1", "quoted y"),
                     ("mine", "u2", None), ("about z", "u1", "quoted z")]


@pytest.mark.asyncio
async def test_debounced_text_never_replaces_a_queued_location():
    """``merge_pending_message_event`` replaces a slot it cannot join, so debounced text waits
    for the drain to take a queued location instead of overwriting it."""
    adapter = _make_adapter()
    location = _make_event("pin")
    location.message_type = MessageType.LOCATION
    session_key = build_session_key(location.source)
    adapter._active_sessions[session_key] = asyncio.Event()

    await adapter.handle_message(location)
    await adapter.handle_message(_make_event("near here"))
    assert await adapter._flush_text_debounce_now(session_key) is False
    assert adapter._pending_messages.pop(session_key) is location
    assert await adapter._flush_text_debounce_now(session_key) is True
    assert adapter._pending_messages[session_key].text == "near here"


@pytest.mark.asyncio
async def test_control_and_clarify_messages_bypass_text_debounce():
    adapter = _make_adapter()
    started: list[str] = []

    def _fake_start(event, session_key, *, interrupt_event=None):
        started.append(event.text)
        return True

    adapter._start_session_processing = _fake_start  # type: ignore[method-assign]

    await adapter.handle_message(_make_event("/status"))
    assert started == ["/status"]
    assert adapter._text_debounce == {}

    answer = _make_event("clarify answer")
    session_key = build_session_key(answer.source)
    adapter._active_sessions[session_key] = asyncio.Event()
    adapter._message_handler = AsyncMock(return_value=None)

    with patch("approval.clarify_gateway.get_pending_for_session", return_value=object()):
        await adapter.handle_message(answer)

    adapter._message_handler.assert_awaited_once_with(answer)
    assert session_key not in adapter._text_debounce
    assert session_key not in adapter._pending_messages


@pytest.mark.asyncio
async def test_queue_debounce_preserves_same_reply_context():
    adapter = _make_adapter()
    first = _make_event(
        "one",
        reply_to_message_id="reply-1",
        reply_to_text="quoted",
        reply_to_author_id="author-1",
        reply_to_author_name="Author One",
        reply_to_is_own_message=True,
    )
    session_key = build_session_key(first.source)
    adapter._active_sessions[session_key] = asyncio.Event()

    await adapter.handle_message(first)
    await adapter.handle_message(
        _make_event(
            "two",
            reply_to_message_id="reply-1",
            reply_to_text="quoted",
            reply_to_author_id="author-1",
            reply_to_author_name="Author One",
            reply_to_is_own_message=True,
        )
    )

    merged = _debounced_event(adapter, session_key)
    assert merged.text == "one\ntwo"
    assert merged.message_id == "msg-two"
    assert (
        merged.reply_to_message_id,
        merged.reply_to_text,
        merged.reply_to_author_id,
        merged.reply_to_author_name,
        merged.reply_to_is_own_message,
    ) == ("reply-1", "quoted", "author-1", "Author One", True)
    adapter._discard_text_debounce(session_key)


@pytest.mark.asyncio
async def test_queue_debounce_splits_incompatible_reply_contexts():
    adapter = _make_adapter()
    first = _make_event(
        "one",
        reply_to_message_id="reply-1",
        reply_to_text="first quote",
        reply_to_author_id="author-1",
        reply_to_author_name="Author One",
    )
    session_key = build_session_key(first.source)
    adapter._active_sessions[session_key] = asyncio.Event()

    await adapter.handle_message(first)
    await adapter.handle_message(
        _make_event(
            "two",
            reply_to_message_id="reply-2",
            reply_to_text="second quote",
            reply_to_author_id="author-2",
            reply_to_author_name="Author Two",
        )
    )

    pending = adapter._pending_messages[session_key]
    queued = _debounced_event(adapter, session_key)
    assert pending.text == "one"
    assert (
        pending.reply_to_message_id,
        pending.reply_to_text,
        pending.reply_to_author_id,
        pending.reply_to_author_name,
    ) == ("reply-1", "first quote", "author-1", "Author One")
    assert queued.text == "two"
    assert (
        queued.reply_to_message_id,
        queued.reply_to_text,
        queued.reply_to_author_id,
        queued.reply_to_author_name,
    ) == ("reply-2", "second quote", "author-2", "Author Two")
    adapter._discard_text_debounce(session_key)


_QUOTED_IMAGE_CASES = pytest.mark.parametrize("media_urls,media_types", [
    ([], []),
    (["/tmp/q.png"], ["image/png"]),
])


def _reply_to_earlier(event: MessageEvent, media_urls: list[str], media_types: list[str]) -> MessageEvent:
    event.media_urls, event.media_types = list(media_urls), list(media_types)
    event.reply_to_message_id, event.reply_to_text = "$earlier", "earlier answer"
    event.reply_to_author_id, event.reply_to_author_name = "u2", "Alice"
    return event


def _merged_view(event: MessageEvent) -> tuple:
    return (
        event.text, event.media_urls, event.reply_to_message_id, event.reply_to_text,
        event.reply_to_author_id, event.reply_to_author_name, event.reply_to_is_own_message,
    )


@pytest.mark.parametrize("media_urls,media_types,merged_text", [
    ([], [], "one\ntwo"),
    (["/tmp/q.png"], ["image/png"], "one\n\ntwo"),
])
def test_pending_message_merge_keeps_incoming_reply_context(media_urls, media_types, merged_text):
    pending = {"session": _make_event("one")}

    merge_pending_message_event(
        pending, "session", _reply_to_earlier(_make_event("two"), media_urls, media_types), merge_text=True,
    )

    assert _merged_view(pending["session"]) == (
        merged_text, media_urls, "$earlier", "earlier answer", "u2", "Alice", False,
    )


@_QUOTED_IMAGE_CASES
@pytest.mark.asyncio
async def test_busy_text_debounce_keeps_incoming_reply_context(media_urls, media_types):
    adapter = _make_adapter()
    first = _make_event("one")
    session_key = build_session_key(first.source)
    adapter._active_sessions[session_key] = asyncio.Event()

    await adapter.handle_message(first)
    await adapter.handle_message(_reply_to_earlier(_make_event("two"), media_urls, media_types))
    await adapter._flush_text_debounce_now(session_key)

    pending = adapter._pending_messages[session_key]
    assert (pending.message_id, *_merged_view(pending)) == (
        "msg-two", "one\ntwo", media_urls, "$earlier", "earlier answer", "u2", "Alice", False,
    )


@pytest.mark.asyncio
async def test_queue_debounce_does_not_drop_a_reply_to_a_third_message():
    adapter = _make_adapter()
    events = [_make_event(text, reply_to_message_id=f"reply-{text}") for text in ("one", "two", "three")]
    session_key = build_session_key(events[0].source)
    adapter._active_sessions[session_key] = asyncio.Event()

    for event in events:
        await adapter.handle_message(event)
        await adapter._flush_text_debounce_now(session_key)

    queued = (adapter._pending_messages[session_key].text, _debounced_event(adapter, session_key).text)
    adapter._discard_text_debounce(session_key)
    assert queued == ("one", "two\nthree")
