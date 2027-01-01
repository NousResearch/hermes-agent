"""Literal Telegram JSON preserves escapes, routing, flood guards and earlier IDs."""
import html
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from tests.gateway.test_telegram_split_send_flood import _adapter, _FloodError

META = {"_literal_text": True, "_interim_send": True, "thread_id": "42"}
TEXT = '{"text": "![x](https://example.test/) ``` & < > \\n 🌲"}'


def decode(payload):
    assert payload["parse_mode"] == "HTML"
    assert payload["text"].startswith("<pre>") and payload["text"].endswith("</pre>")
    return html.unescape(payload["text"][5:-6])


@pytest.mark.asyncio
async def test_literal_send_edit_and_splitting(monkeypatch):
    send = AsyncMock(return_value=SimpleNamespace(message_id=7))
    a = _adapter(send)
    a.MAX_MESSAGE_LENGTH = 180
    a._bot.edit_message_text = AsyncMock()
    a._rich_send_disabled = False
    monkeypatch.setattr(a, "_chat_outbound_slot_remaining", lambda chat: 0)
    result = await a.send("-100123", TEXT * 12, reply_to="20", metadata=META)
    assert result.success
    assert ''.join(decode(c.kwargs) for c in send.await_args_list) == TEXT * 12
    assert all(len(c.kwargs["text"].encode("utf-16-le")) // 2 <= 180 for c in send.await_args_list)
    assert all(c.kwargs["message_thread_id"] == 42 for c in send.await_args_list)
    result = await a.edit_message("-100123", "7", TEXT, metadata=META)
    assert result.success
    assert decode(a._bot.edit_message_text.await_args.kwargs) == TEXT


@pytest.mark.asyncio
async def test_literal_edit_reports_chat_migration(monkeypatch):
    class ChatMigrated(RuntimeError):
        new_chat_id = -100456

    adapter = _adapter(AsyncMock())
    assert adapter._bot is not None
    monkeypatch.setattr(adapter._bot, "edit_message_text", AsyncMock(side_effect=ChatMigrated("group migrated")))
    monkeypatch.setattr(adapter, "_chat_outbound_slot_remaining", lambda chat: 0)
    result = await adapter.edit_message("-100123", "7", TEXT, metadata=META)
    assert not result.success and not result.retryable
    assert result.raw_response["chat_moved"] is True


@pytest.mark.asyncio
async def test_partial_ids_and_flood_cooldown(monkeypatch):
    send = AsyncMock(side_effect=[SimpleNamespace(message_id=7), _FloodError(120)])
    a = _adapter(send)
    a.MAX_MESSAGE_LENGTH = 180
    result = await a.send("-100123", TEXT * 12, metadata=META)
    assert not result.success and result.raw_response["message_ids"] == ["7"]
    assert result.raw_response["partial_overflow"]
    second = await a.send("-100123", TEXT, metadata=META)
    assert not second.success and send.await_count == 2


@pytest.mark.asyncio
async def test_uncertain_literal_send_never_plain_fallback():
    send = AsyncMock(side_effect=RuntimeError("server disconnected"))
    a = _adapter(send)
    result = await a.send("-100123", TEXT, metadata=META)
    assert not result.success
    assert send.await_count == 1
    assert send.await_args.kwargs["parse_mode"] == "HTML"


@pytest.mark.asyncio
@pytest.mark.parametrize("committed_before_timeout", [False, True])
async def test_uncertain_edit_retries_same_message_through_controller(monkeypatch, committed_before_timeout):
    from telegram.error import BadRequest, TimedOut
    from tests.gateway.test_full_progress_topics import make_turn, enqueue, drain

    posts = {}

    async def send_message(**payload):
        posts["7"] = decode(payload)
        return SimpleNamespace(message_id=7)

    send = AsyncMock(side_effect=send_message)
    adapter = _adapter(send)
    monkeypatch.setattr(adapter, "_chat_outbound_slot_remaining", lambda chat: 0)
    turn, _ = make_turn(adapter)
    turn._ctx.source.chat_id = "-100123"
    turn._ctx._progress_reply_to = "20"
    turn._ctx._progress_metadata = {"thread_id": "42"}
    _, first = enqueue(turn, {"first": 1})
    state = await drain(turn, adapter)
    failing = True

    async def edit_message_text(**payload):
        assert payload["message_id"] == 7
        content = decode(payload)
        if failing:
            if committed_before_timeout:
                posts["7"] = content
            raise TimedOut()
        if posts["7"] == content:
            raise BadRequest("Message is not modified")
        posts["7"] = content

    adapter._bot.edit_message_text = AsyncMock(side_effect=edit_message_text)
    _, second = enqueue(turn, {"second": 2})
    await drain(turn, adapter, state)
    assert state.pending_full_edit
    assert state.progress_msg_id == "7"
    assert state.progress_lines == [first, second]
    failing = False
    await drain(turn, adapter, state)

    assert posts == {"7": first + "\n" + second}
    payloads = [call.kwargs for call in adapter._bot.edit_message_text.await_args_list]
    assert len(payloads) >= 2 and all(payload == payloads[0] for payload in payloads)
    assert send.await_count == 1
    assert not state.pending_full_edit
    assert turn._ctx._cleanup_msg_ids == ["7"]


@pytest.mark.asyncio
async def test_literal_flood_retries_only_the_original_edit_on_idle(monkeypatch):
    from gateway import run_turn_progress as progress
    from tests.gateway.test_full_progress_topics import make_turn, enqueue, drain

    now = 100.0
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: now))
    send = AsyncMock(return_value=SimpleNamespace(message_id=7))
    adapter = _adapter(send)
    monkeypatch.setattr(adapter, "_chat_outbound_slot_remaining", lambda chat: 0)
    turn, _ = make_turn(adapter)
    turn._ctx.source.chat_id = "-100123"
    turn._ctx._progress_reply_to = "20"
    turn._ctx._progress_metadata = {"thread_id": "42"}
    _, first = enqueue(turn, {"first": 1})
    state = await drain(turn, adapter)
    adapter._bot.edit_message_text = AsyncMock(side_effect=[_FloodError(5), None])
    adapter.send = AsyncMock(wraps=adapter.send)
    adapter.edit_message = AsyncMock(wraps=adapter.edit_message)
    _, second = enqueue(turn, {"second": 2})
    await drain(turn, adapter, state)
    assert state.pending_full_edit and state.progress_msg_id == "7"
    now += 4
    assert not await turn._deliver_flood_pending_progress(state)
    assert adapter.edit_message.await_count == 1
    now += 1
    monkeypatch.setattr(adapter, "_send_flood_cooldown_remaining", lambda chat: None)
    assert await turn._deliver_flood_pending_progress(state)
    payload = adapter._bot.edit_message_text.await_args.kwargs
    assert payload["message_id"] == 7 and decode(payload) == first + "\n" + second
    assert not state.pending_full_edit
    assert not await turn._deliver_flood_pending_progress(state)
    assert adapter.edit_message.await_count == 2
    adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_literal_edit_local_cooldown_does_not_rearm(monkeypatch):
    from unittest.mock import Mock

    adapter = _adapter(AsyncMock())
    monkeypatch.setattr(adapter, "_send_flood_cooldown_remaining", lambda chat: 2.5)
    record = Mock(wraps=adapter._record_send_flood_cooldown)
    monkeypatch.setattr(adapter, "_record_send_flood_cooldown", record)
    result = await adapter.edit_message("-100123", "7", TEXT, metadata=META)
    record.assert_not_called()
    assert not result.success and result.retry_after == 2.5
