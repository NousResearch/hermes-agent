"""``NATIVE_STREAM_PREFIX_STABLE``: a native bubble that can only grow (QQ C2C) gets frames that only grow."""
import asyncio

import pytest

from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from tests.waiting import async_wait_until


class _GrowOnly(BasePlatformAdapter):
    SUPPORTS_NATIVE_STREAMING = NATIVE_STREAM_PREFIX_STABLE = True
    SUPPORTS_MESSAGE_EDITING = False

    def __init__(self):
        self.frames, self.sends = [], []

    connect = disconnect = get_chat_info = None

    def supports_native_streaming(self, chat_type=None, metadata=None):
        return True

    async def send_stream_frame(self, text, *, finalize=False, **_):
        if text:
            self.frames.append(text)
        return bool(text) or not finalize

    async def send(self, chat_id, content, **_):
        self.sends.append(content)
        return SendResult(success=True, message_id="1")


async def _turn(*segments, final):
    adapter = _GrowOnly()
    consumer = GatewayStreamConsumer(
        adapter, "u1", StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1, cursor=" ▉", chat_type="dm"))
    task = asyncio.create_task(consumer.run())
    for index, text in enumerate(segments):
        if index:  # a tool ran in between
            consumer.on_segment_break()
        for start in range(0, len(text), 7):
            consumer.on_delta(text[start:start + 7])
            await async_wait_until(consumer._queue.empty, timeout=10)
            assert not consumer.accepts_tool_progress
    consumer.finish(final or None)
    await asyncio.wait_for(task, 10)
    return adapter, consumer


CODE = "Run `pip install foo`, then:\n\n```python\nprint('one')\nprint('two')\n```\n\nThat is all."


@pytest.mark.asyncio
@pytest.mark.parametrize("segments, final, shown", [
    ((CODE + "\n",), CODE, CODE),
    # The gateway's final is only the text after the last tool; the bubble also holds what came before it.
    (("I will check.", "\n\nIt is 42."), "It is 42.\n\n(checked)", "I will check.\n\nIt is 42.\n\n(checked)"),
    # Cutting the MEDIA line out also collapses the blank lines already shown above it.
    (("Creating it.", "\n\n\nHere it is.\n\nMEDIA:/tmp/a.pdf"), "Here it is.", "Creating it.\n\n\nHere it is."),
    (("Here it is.\n\n\nSee it.\n\nMEDIA:/tmp/a.pdf",), "Here it is.\n\nSee it.", "Here it is.\n\n\nSee it."),
    # A correction restarted the answer inside the same segment.
    (("Please wait for\n\nThis is new.",), "This is new.", "Please wait for\n\nThis is new."),
])
async def test_every_frame_extends_the_previous_one_and_the_reply_is_shown_once(segments, final, shown):
    adapter, consumer = await _turn(*segments, final=final)
    assert len(adapter.frames) > 2 and adapter.frames[-1] == shown
    assert all(new.startswith(old) for old, new in zip(adapter.frames, adapter.frames[1:])), adapter.frames
    assert adapter.sends == [] and consumer.grow_only_final_shown(final)


@pytest.mark.asyncio
async def test_a_turn_without_text_shows_no_placeholder_and_leaves_the_answer_to_the_gateway():
    adapter, consumer = await _turn(final="")
    assert adapter.frames == [] and adapter.sends == [] and not consumer.final_content_delivered
