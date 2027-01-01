"""Relay progress respects per-chat budgets and passes literal/interim intent."""
from unittest.mock import AsyncMock
import pytest
from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult
from gateway.relay.adapter import RelayAdapter
from tests.gateway.relay.test_relay_adapter import _CaptureTransport, make_desc
from tests.gateway.test_full_progress_topics import make_turn, enqueue, drain


@pytest.mark.asyncio
async def test_relay_per_chat_utf16_cap_and_metadata(monkeypatch):
    transport = _CaptureTransport()
    transport.actions = []
    original = transport.send_outbound
    async def capture(action, **kwargs):
        transport.actions.append(action)
        return await original(action, **kwargs)
    transport.send_outbound = capture
    adapter = RelayAdapter(PlatformConfig(), make_desc(max_message_length=5000), transport=transport)
    monkeypatch.setattr(adapter, "max_message_length_for_chat", lambda chat: 180)
    adapter._absorb_into_open_draft = AsyncMock(return_value=None)
    turn, _ = make_turn(adapter)
    _, text = enqueue(turn, {"label": "🌲" * 200})
    await drain(turn, adapter)
    assert ''.join(a["content"] for a in transport.actions) == text
    assert all(len(a["content"].encode("utf-16-le")) // 2 <= 180 for a in transport.actions)
    assert all(a["metadata"]["_literal_text"] for a in transport.actions)
    assert all(a["metadata"]["_suppress_mentions"] for a in transport.actions)
    assert all(a["metadata"]["thread_id"] == "topic" for a in transport.actions)
    assert all(call.args[3] is True for call in adapter._absorb_into_open_draft.await_args_list)


@pytest.mark.asyncio
async def test_declined_edit_is_terminal_not_a_fresh_send():
    turn, adapter = make_turn()
    enqueue(turn, {"first": 1})
    state = await drain(turn, adapter)
    adapter.failure = SendResult(success=False, error="egress declined", raw_response={"success": False, "code": "egress_declined"})
    enqueue(turn, {"second": 2})
    await drain(turn, adapter, state)
    enqueue(turn, {"third": 3})
    await drain(turn, adapter, state)
    assert len(adapter.sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [75, 250], ids=["rollover", "multipart"])
async def test_declined_pending_edit_stops_rollover_and_later_entries(size):
    turn, adapter = make_turn()
    enqueue(turn, {"first": 1})
    state = await drain(turn, adapter)
    adapter.failure = SendResult(success=False, retryable=True, error="temporary")
    enqueue(turn, {"second": 2})
    await drain(turn, adapter, state)
    assert state.pending_full_edit
    attempts = len(adapter.edits)
    adapter.failure = SendResult(success=False, raw_response={"success": False, "code": "egress_declined"})
    enqueue(turn, {"large": "x" * size})
    await drain(turn, adapter, state)
    adapter.failure = None
    enqueue(turn, {"later": 3})
    await drain(turn, adapter, state)
    assert len(adapter.edits) == attempts + 1
    assert len(adapter.sent) == 1
