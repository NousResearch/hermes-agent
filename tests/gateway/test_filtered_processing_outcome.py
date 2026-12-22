"""Filtered ingress is explicit and never earns a successful completion acknowledgement."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import FILTERED, MessageEvent, ProcessingOutcome
from gateway.session import SessionSource, build_session_key


class _OutcomeAdapter(BasePlatformAdapter):
    def __init__(self, *, send_success: bool = True):
        super().__init__(PlatformConfig(enabled=True, token="<token>"), Platform.SLACK)
        self.outcomes = []
        self.starts = []
        self.sent = []
        self.send_success = send_success

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append(content)
        return SendResult(
            success=self.send_success,
            message_id="reply-1" if self.send_success else None,
            error=None if self.send_success else "delivery failed",
        )

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        return None

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}

    async def on_processing_start(self, event):
        self.starts.append(event.message_id)

    async def on_processing_complete(self, event, outcome):
        self.outcomes.append(outcome)


async def _hold_typing(_chat_id, interval=2.0, metadata=None, stop_event=None):
    if stop_event is not None:
        await stop_event.wait()


def _event():
    return MessageEvent(
        text="hello", message_id="m1",
        source=SessionSource(platform=Platform.SLACK, chat_id="<channel>", chat_type="group", user_id="<user>"),
    )


@pytest.mark.asyncio
async def test_runner_returns_explicit_filtered_result_when_ingress_drops(monkeypatch, tmp_path):
    from gateway.run_inbound import GatewayInboundMixin

    runner = object.__new__(GatewayInboundMixin)

    async def _drop(_event):
        return None

    runner._hm_admit_event = _drop
    assert await runner._handle_message(_event()) is FILTERED


@pytest.mark.asyncio
async def test_filtered_result_gets_filtered_outcome_and_no_send():
    adapter = _OutcomeAdapter()
    adapter._keep_typing = _hold_typing

    async def handler(_event):
        return FILTERED

    adapter.set_message_handler(handler)
    event = _event()
    await adapter._process_message_background(event, build_session_key(event.source))

    assert adapter.sent == []
    assert adapter.outcomes == [ProcessingOutcome.FILTERED]


@pytest.mark.asyncio
async def test_empty_untransmitted_result_is_not_success():
    adapter = _OutcomeAdapter()
    adapter._keep_typing = _hold_typing

    async def handler(_event):
        return None

    adapter.set_message_handler(handler)
    event = _event()
    await adapter._process_message_background(event, build_session_key(event.source))

    assert adapter.sent == []
    assert adapter.outcomes == [ProcessingOutcome.FILTERED]


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed, expected", [
    (True, ProcessingOutcome.SUCCESS),
    (False, ProcessingOutcome.FILTERED),
])
async def test_streamed_success_requires_confirmed_delivery(confirmed, expected):
    adapter = _OutcomeAdapter()
    adapter._keep_typing = _hold_typing
    note_reply = MagicMock()
    adapter.gateway_runner = SimpleNamespace(_note_bot_reply=note_reply)

    async def handler(event):
        event._streamed_final_response = "streamed reply"
        event._streamed_final_delivery_confirmed = confirmed

    adapter.set_message_handler(handler)
    event = _event()
    await adapter._process_message_background(event, build_session_key(event.source))

    assert adapter.sent == []
    assert adapter.outcomes == [expected]
    assert note_reply.call_count == (1 if confirmed else 0)


@pytest.mark.asyncio
async def test_success_outcome_requires_successful_transmission():
    adapter = _OutcomeAdapter()
    adapter._keep_typing = _hold_typing
    note_reply = MagicMock()
    adapter.gateway_runner = SimpleNamespace(_note_bot_reply=note_reply)

    async def handler(_event):
        return "reply"

    adapter.set_message_handler(handler)
    event = _event()
    await adapter._process_message_background(event, build_session_key(event.source))

    assert adapter.sent == ["reply"]
    assert adapter.outcomes == [ProcessingOutcome.SUCCESS]
    note_reply.assert_called_once_with(event.source)


@pytest.mark.asyncio
async def test_queued_followup_completion_waits_for_failed_final_delivery():
    opener_adapter = _OutcomeAdapter(send_success=False)
    terminal_adapter = _OutcomeAdapter()
    opener_adapter._keep_typing = _hold_typing
    terminal_event = MessageEvent(
        text="follow-up", message_id="m2",
        source=SessionSource(
            platform=Platform.SLACK, chat_id="<channel>", chat_type="group", user_id="<bot>", is_bot=True),
    )
    note_reply = MagicMock()
    opener_adapter.gateway_runner = SimpleNamespace(
        _note_bot_reply=note_reply,
        _intake_adapter_for=lambda source: terminal_adapter,
    )

    async def handler(opening_event):
        opening_event._queued_terminal_source = terminal_event.source
        opening_event._queued_terminal_event = terminal_event
        return "reply"

    opener_adapter.set_message_handler(handler)
    event = _event()
    await opener_adapter._process_message_background(event, build_session_key(event.source))

    assert terminal_adapter.outcomes == [ProcessingOutcome.FAILURE]
    note_reply.assert_not_called()


@pytest.mark.asyncio
async def test_queued_followup_success_marks_terminal_bot_source():
    opener_adapter = _OutcomeAdapter()
    terminal_adapter = _OutcomeAdapter()
    opener_adapter._keep_typing = _hold_typing
    terminal_event = MessageEvent(
        text="follow-up", message_id="m2",
        source=SessionSource(
            platform=Platform.SLACK, chat_id="<channel>", chat_type="group", user_id="<bot>", is_bot=True),
    )
    note_reply = MagicMock()
    opener_adapter.gateway_runner = SimpleNamespace(
        _note_bot_reply=note_reply,
        _intake_adapter_for=lambda source: terminal_adapter,
    )

    async def handler(opening_event):
        opening_event._queued_terminal_source = terminal_event.source
        opening_event._queued_terminal_event = terminal_event
        return "reply"

    opener_adapter.set_message_handler(handler)
    event = _event()
    await opener_adapter._process_message_background(event, build_session_key(event.source))

    assert terminal_adapter.outcomes == [ProcessingOutcome.SUCCESS]
    note_reply.assert_called_once_with(terminal_event.source)


@pytest.mark.asyncio
async def test_voice_only_consumed_reply_is_still_success():
    adapter = _OutcomeAdapter()
    adapter._keep_typing = _hold_typing
    note_reply = MagicMock()
    adapter.gateway_runner = SimpleNamespace(_note_bot_reply=note_reply)

    async def handler(event):
        event.voice_reply_consumed = True
        event.voice_text_mirror = False
        return "spoken by realtime voice"

    adapter.set_message_handler(handler)
    event = _event()
    await adapter._process_message_background(event, build_session_key(event.source))

    assert adapter.sent == []
    assert adapter.outcomes == [ProcessingOutcome.SUCCESS]
    note_reply.assert_called_once_with(event.source)


@pytest.mark.asyncio
async def test_matrix_on_processing_complete_filtered_only_clears_eyes():
    from gateway.platforms.event import MessageType
    from plugins.platforms.matrix.adapter import MatrixAdapter

    adapter = MatrixAdapter(PlatformConfig(enabled=True, extra={"homeserver": "https://ex", "user_id": "@bot:ex"}))
    adapter._reactions_enabled = True
    adapter._reaction_redaction_delay_seconds = 0.0
    adapter._pending_reactions = {("!room:ex", "$msg1"): "$eyes_reaction_123"}
    adapter._redact_reaction = AsyncMock(return_value=True)
    adapter._send_reaction = AsyncMock()

    source = MagicMock()
    source.chat_id = "!room:ex"
    event = MessageEvent(
        text="hello", message_type=MessageType.TEXT, source=source,
        raw_message={}, message_id="$msg1",
    )
    await adapter.on_processing_complete(event, ProcessingOutcome.FILTERED)

    adapter._send_reaction.assert_not_awaited()
    assert ("!room:ex", "$msg1") not in adapter._pending_reactions
    await asyncio.wait_for(asyncio.gather(*adapter._reaction_redaction_tasks), 5)
    adapter._redact_reaction.assert_awaited_once_with(
        "!room:ex", "$eyes_reaction_123", "processing complete",
    )


@pytest.mark.asyncio
async def test_a2a_on_processing_complete_resolves_filtered_as_cancelled():
    from plugins.platforms.a2a import protocol
    from plugins.platforms.a2a.adapter import A2AAdapter

    adapter = A2AAdapter(PlatformConfig(enabled=True))
    fut = adapter._add_pending("task-filtered", "ctx-filtered")
    event = SimpleNamespace(message_id="task-filtered")
    try:
        await adapter.on_processing_complete(event, ProcessingOutcome.FILTERED)
        assert fut.result(timeout=0) == (protocol.STATE_CANCELED, "")
    finally:
        adapter._pop_pending("task-filtered")
