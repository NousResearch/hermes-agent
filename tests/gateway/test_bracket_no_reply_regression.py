"""A reply made only of silence markers stays silent, in one piece or streamed: the bracketed
``[NO_REPLY]`` spelling (#157236) and a marker the model repeats."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.response_filters import (
    SilenceMarkerStreamHold,
    is_autonomous_silence_response,
    is_intentional_silence_response,
    strip_trailing_silence_marker,
)
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig


@pytest.mark.asyncio
@pytest.mark.parametrize("parts", [
    ("[NO", "_RE", "PLY]"),
    ("NO_REPLY", "\n\nNO", "_REPLY"),
])
async def test_stream_consumer_never_sends_markers(parts):
    adapter = MagicMock()
    adapter.REQUIRES_EDIT_FINALIZE = False
    adapter.MAX_MESSAGE_LENGTH = 4096
    adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="1"))
    adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True, message_id="1"))
    consumer = GatewayStreamConsumer(adapter, "isolated", StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1))
    for part in parts:
        consumer.on_delta(part)
    consumer.finish()
    await consumer.run()
    adapter.send.assert_not_awaited()
    adapter.edit_message.assert_not_awaited()
    assert not consumer.final_content_delivered


def test_only_whole_marker_lines_are_silence():
    def live(text):
        hold = SilenceMarkerStreamHold()
        return "".join(map(hold.feed, text)) + hold.finish()

    for silent in ("[NO_REPLY]", "NO_REPLY\nNO_REPLY", "[SILENT]\n\n[SILENT]\n"):
        assert is_intentional_silence_response(silent), silent
        assert live(silent) == "", silent
    for said, shown in {
        "What does [NO_REPLY] mean?": None,
        "NO_REPLY\nNO problem, done.": None,
        "Done.\n\nNO_REPLY\nNO_REPLY": "Done.",
        "沉默\n静默": "沉默",  # two different words are an answer; a closing marker is dropped as before
    }.items():
        assert not is_intentional_silence_response(said), said
        assert strip_trailing_silence_marker(said) == live(said).rstrip() == (shown or said)
    # Scheduled jobs and webhooks: silent as the whole reply, never a reason to drop a report.
    assert is_autonomous_silence_response("[NO_REPLY]") and is_autonomous_silence_response("`[NO_REPLY]`")
    for report in ("[NO_REPLY] is the token being discussed", "Backup failed.\n[NO_REPLY]", "[NO_REPLY]\nBackup failed."):
        assert not is_autonomous_silence_response(report), report
