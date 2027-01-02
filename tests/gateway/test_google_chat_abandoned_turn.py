"""An abandoned Google Chat turn (its coroutine closed by GC, on any thread) retires its own
"thinking" card: the next reply must not patch into it, and a newer turn's card is left alone."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.i18n import t
from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
import gateway.session_context_refs as refs
from gateway.session import SessionSource, build_session_key
from tests.gateway.test_google_chat import _base_config
from plugins.platforms.google_chat.adapter import GoogleChatAdapter

CHAT = "spaces/S"


def _adapter(tmp_path):
    from plugins.platforms.google_chat.adapter import _ThreadCountStore
    adapter = GoogleChatAdapter(_base_config())
    adapter._loop = asyncio.get_running_loop()
    adapter._chat_api = MagicMock()
    adapter._thread_count_store = _ThreadCountStore(tmp_path / "counts.json")
    adapter.config.typing_indicator = False  # the card is placed by hand below
    return adapter


def _event(message_id):
    source = SessionSource(platform=Platform("google_chat"), chat_id=CHAT, chat_type="dm")
    return MessageEvent(text="hi", message_type=MessageType.TEXT, source=source, message_id=message_id)


@pytest.mark.asyncio
async def test_abandoned_turn_retires_its_card_on_owner_loop(tmp_path):
    adapter = _adapter(tmp_path)
    owner = asyncio.get_running_loop()
    patched = asyncio.Event()
    labels = []

    async def patch(name, body):
        assert asyncio.get_running_loop() is owner
        labels.append((name, body["text"]))
        patched.set()

    adapter._patch_message = AsyncMock(side_effect=patch)
    gate = asyncio.Event()

    async def suspend(event):
        adapter._typing_messages[CHAT] = "spaces/S/messages/THINK"
        await gate.wait()

    adapter._message_handler = suspend
    event = _event("spaces/S/messages/IN1")
    turn = adapter._process_message_in_task(event, build_session_key(event.source))
    turn.send(None)
    await asyncio.to_thread(turn.close)
    # Untracked at once: a reply sent before the owner loop runs creates its own message.
    assert CHAT not in adapter._typing_messages
    await asyncio.wait_for(patched.wait(), timeout=5)
    assert labels == [("spaces/S/messages/THINK", t("platform.google_chat.typing.no_reply"))]


@pytest.mark.asyncio
async def test_abandoning_an_older_turn_leaves_the_newer_turns_card(tmp_path):
    adapter = _adapter(tmp_path)
    adapter._patch_message = AsyncMock()
    older, newer = _event("spaces/S/messages/IN1"), _event("spaces/S/messages/IN2")
    from gateway.run_turn_followup_ack import _followup_processing_hooks_apply
    assert not _followup_processing_hooks_apply(adapter, newer)  # only finish after the outer send
    adapter._start_typing_refresh(older, asyncio.Event(), None)
    adapter._start_typing_refresh(newer, asyncio.Event(), None)
    adapter._typing_messages[CHAT] = "spaces/S/messages/NEWER_THINK"
    await asyncio.to_thread(adapter.on_processing_abandoned, older)
    for _ in range(3):  # let any scheduled callback and its task run
        await asyncio.sleep(0)
    assert adapter._typing_messages[CHAT] == "spaces/S/messages/NEWER_THINK"
    adapter._patch_message.assert_not_awaited()


T1, T2 = "spaces/S/threads/T1", "spaces/S/threads/T2"


def _thread_event(thread, message_id):
    source = SessionSource(platform=Platform("google_chat"), chat_id=CHAT, chat_type="group", thread_id=thread)
    return MessageEvent(text="hi", message_type=MessageType.TEXT, source=source, message_id=message_id)


async def _two_thread_turns(adapter):
    """T1 then T2 start in one space; each posts its own thinking card in its own thread."""
    created = iter(("spaces/S/messages/CARD_T1", "spaces/S/messages/CARD_T2", "spaces/S/messages/EXTRA"))
    adapter._create_message = AsyncMock(side_effect=lambda chat, body: MagicMock(success=True, message_id=next(created)))
    patched = []

    async def patch(name, body):
        patched.append((name, body["text"]))
        return MagicMock(success=True, message_id=name)

    adapter._patch_message = AsyncMock(side_effect=patch)
    turns = (_thread_event(T1, "spaces/S/messages/IN1"), _thread_event(T2, "spaces/S/messages/IN2"))
    for event in turns:
        adapter._start_typing_refresh(event, asyncio.Event(), {"thread_id": event.source.thread_id})
        await adapter.send_typing(CHAT, metadata={"thread_id": event.source.thread_id})
    return turns, patched


async def _settle():
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("abandon", [0, 1], ids=["older_thread", "newer_thread"])
async def test_abandoning_one_threads_turn_leaves_the_other_threads_card(tmp_path, abandon):
    adapter = _adapter(tmp_path)
    turns, patched = await _two_thread_turns(adapter)
    assert adapter._create_message.await_count == 2  # one card per thread, neither blocks the other
    gone, live = turns[abandon], turns[1 - abandon]
    adapter.on_processing_abandoned(gone)
    await _settle()
    no_reply = t("platform.google_chat.typing.no_reply")
    assert patched == [(f"spaces/S/messages/CARD_{'T1' if gone is turns[0] else 'T2'}", no_reply)]
    # The live thread's answer lands in its own card, not the abandoned thread's.
    result = await adapter.send(CHAT, "answer", metadata={"thread_id": live.source.thread_id})
    own = f"spaces/S/messages/CARD_{'T1' if live is turns[0] else 'T2'}"
    assert result.message_id == own and patched[-1] == (own, "answer")
    assert adapter._create_message.await_count == 2


@pytest.mark.asyncio
async def test_late_card_of_an_abandoned_thread_is_retired_without_touching_the_sibling(tmp_path):
    adapter = _adapter(tmp_path)
    (t1, _), patched = await _two_thread_turns(adapter)
    release = asyncio.Event()

    async def slow_create(chat, body):
        await release.wait()
        return MagicMock(success=True, message_id="spaces/S/messages/T3_LATE")

    adapter._create_message = AsyncMock(side_effect=slow_create)
    t3 = _thread_event("spaces/S/threads/T3", "spaces/S/messages/IN3")
    adapter._start_typing_refresh(t3, asyncio.Event(), {"thread_id": t3.source.thread_id})
    pending = asyncio.ensure_future(adapter.send_typing(CHAT, metadata={"thread_id": t3.source.thread_id}))
    await _settle()
    adapter.on_processing_abandoned(t3)
    release.set()
    await pending
    await _settle()
    assert patched == [("spaces/S/messages/T3_LATE", t("platform.google_chat.typing.no_reply"))]
    # Completing T1 reaps only T1's card; T2's stays for T2's reply.
    from gateway.platforms.base import ProcessingOutcome
    await adapter.on_processing_complete(t1, ProcessingOutcome.CANCELLED)
    assert patched[-1] == ("spaces/S/messages/CARD_T1", t("platform.google_chat.typing.interrupted"))
    assert list(adapter._typing_messages.values()) == ["spaces/S/messages/CARD_T2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("during_reservation", [False, True])
async def test_abandoned_turns_typing_tick_creates_no_further_card(tmp_path, during_reservation):
    """The refresh task outlives abandonment while finish() awaits marker cleanup: its ticks bail."""
    adapter = _adapter(tmp_path)
    adapter.config.typing_indicator = True
    adapter._create_message = AsyncMock(return_value=MagicMock(success=True, message_id="spaces/S/messages/LATE"))
    adapter._patch_message = AsyncMock()
    tick = asyncio.Event()

    async def keep_typing(chat_id, metadata=None, **_):
        await tick.wait()  # a tick that lands after on_processing_abandoned
        await adapter.send_typing(chat_id, metadata=metadata)

    adapter._keep_typing = keep_typing
    t1 = _thread_event(T1, "spaces/S/messages/IN1")
    meta = {"thread_id": T1}
    task = adapter._start_typing_refresh(t1, asyncio.Event(), meta)
    assert task is not None
    resolve = adapter._resolve_thread_id
    if during_reservation:
        def close_during_resolution(**kwargs):
            adapter.on_processing_abandoned(t1)
            return resolve(**kwargs)
        adapter._resolve_thread_id = close_during_resolution
    else:
        adapter.on_processing_abandoned(t1)
    tick.set()
    await task
    await _settle()
    adapter._resolve_thread_id = resolve
    adapter._create_message.assert_not_awaited()
    assert not adapter._typing_card_inflight
    assert adapter._typing_messages == {}
    # Outside the abandoned turn's refresh task send_typing still creates the card.
    await adapter.send_typing(CHAT, metadata=meta)
    adapter._create_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_threaded_context_refusal_replaces_the_threads_card(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path)
    (t1, _), patched = await _two_thread_turns(adapter)

    async def refuse(runner, source, session_key, text):
        return None, "refused"

    monkeypatch.setattr(refs, "inbound_references", refuse)
    runner = object.__new__(GatewayRunner)
    runner._delivery_adapter_for = lambda source: adapter
    assert await runner._expand_inbound_context_references(t1.source, "key", "look @file:x") is None
    assert patched == [("spaces/S/messages/CARD_T1", "refused")]
    assert adapter._create_message.await_count == 2  # the two thinking cards only: no new message
