"""Regression tests for #173195: delivery-tail timeout guard in BasePlatformAdapter.

When a post-agent delivery step (auto-TTS synthesis/playback, final send, or
attachments) stalls indefinitely, the turn task must time out and reach its
``finally`` block so the session guard and durable active-turn marker are
released instead of wedging the session until a gateway restart.
"""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import gateway.platforms.base as base_platform
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource


class _StubAdapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="test"), Platform.TELEGRAM)
        self.sent_messages: list[tuple[str, str]] = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        self._mark_disconnected()

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent_messages.append((chat_id, content))
        return SendResult(success=True, message_id="m1")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "dm"}


def _make_event(chat_id: str = "77", message_type: MessageType = MessageType.TEXT) -> MessageEvent:
    event = MessageEvent(
        text="hello",
        message_id="msg-1",
        message_type=message_type,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, user_id="u-1"),
    )
    event._gateway_active_turn_token = "turn-tok-1"
    event._gateway_marker_released = asyncio.Event()
    return event


def _attach_runner(adapter: _StubAdapter) -> list[str]:
    cleared_tokens: list[str] = []

    async def _clear_durable_active_turn(event: MessageEvent) -> None:
        tok = getattr(event, "_gateway_active_turn_token", None)
        if tok:
            cleared_tokens.append(tok)
            event._gateway_active_turn_token = None

    adapter.gateway_runner = SimpleNamespace(
        _clear_durable_active_turn=_clear_durable_active_turn,
    )
    return cleared_tokens


@pytest.mark.asyncio
async def test_stalled_final_send_times_out_and_releases_guard_and_marker(monkeypatch, caplog):
    """A stalled platform ``send()`` must time out (both on the final send and
    on the error notification) and release the session guard and active-turn marker."""
    monkeypatch.setattr(base_platform, "_DELIVERY_TAIL_TIMEOUT_SECONDS", 0.05)

    adapter = _StubAdapter()
    cleared_tokens = _attach_runner(adapter)
    never = asyncio.Event()

    async def _stalled_send(chat_id, content, reply_to=None, metadata=None):
        await never.wait()
        return SendResult(success=True, message_id="m1")

    async def _handler(_evt):
        return "final answer whose HTTP ack never arrives"

    adapter.send = _stalled_send
    adapter.set_message_handler(_handler)
    adapter._start_typing_refresh = MagicMock(return_value=None)

    session_key = "agent:main:telegram:private:77"
    event = _make_event(chat_id="77")
    adapter._active_sessions[session_key] = asyncio.Event()

    with caplog.at_level(logging.ERROR, logger="gateway.platforms.base"):
        turn = asyncio.create_task(adapter._process_message_background(event, session_key))
        adapter._track_session_task(session_key, turn)
        try:
            await asyncio.wait_for(turn, timeout=2.0)
        finally:
            if not turn.done():
                turn.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await turn

    assert session_key not in adapter._active_sessions
    assert session_key not in adapter._session_tasks
    assert cleared_tokens == ["turn-tok-1"]
    assert event._gateway_marker_released.is_set()
    assert any("delivery_tail_timeout" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_stalled_auto_tts_times_out_notifies_user_and_releases_guard(monkeypatch, caplog):
    """A stalled auto-TTS synthesis must time out, notify the user when ``send()``
    is healthy, and release the session guard and active-turn marker."""
    monkeypatch.setattr(base_platform, "_DELIVERY_TAIL_TIMEOUT_SECONDS", 0.05)

    adapter = _StubAdapter()
    cleared_tokens = _attach_runner(adapter)
    never = asyncio.Event()

    async def _stalled_tts(_text, _source=None):
        await never.wait()
        return [], None

    async def _handler(_evt):
        return "voice reply whose TTS call hangs"

    adapter._wants_auto_tts = MagicMock(return_value=True)
    adapter._synthesize_auto_tts = _stalled_tts
    adapter.set_message_handler(_handler)
    adapter._start_typing_refresh = MagicMock(return_value=None)

    session_key = "agent:main:telegram:private:88"
    event = _make_event(chat_id="88", message_type=MessageType.VOICE)
    adapter._active_sessions[session_key] = asyncio.Event()

    with caplog.at_level(logging.ERROR, logger="gateway.platforms.base"):
        turn = asyncio.create_task(adapter._process_message_background(event, session_key))
        adapter._track_session_task(session_key, turn)
        try:
            await asyncio.wait_for(turn, timeout=2.0)
        finally:
            if not turn.done():
                turn.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await turn

    assert session_key not in adapter._active_sessions
    assert session_key not in adapter._session_tasks
    assert cleared_tokens == ["turn-tok-1"]
    assert event._gateway_marker_released.is_set()
    assert len(adapter.sent_messages) == 1
    assert adapter.sent_messages[0][0] == "88"
    assert any("delivery_tail_timeout" in rec.message for rec in caplog.records)
