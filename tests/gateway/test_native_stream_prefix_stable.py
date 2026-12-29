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
        self.frames, self.bubbles, self.sends = [], [], []

    connect = disconnect = get_chat_info = None

    def supports_native_streaming(self, chat_type=None, metadata=None):
        return True

    async def send_stream_frame(self, text, *, finalize=False, **_):
        if text:
            assert not self.frames or text.startswith(self.frames[-1]), (self.frames[-1], text)
            self.frames.append(text)
            self.bubbles += [text] * finalize
        if finalize:
            self.frames = []
            if self.hang:
                await asyncio.Event().wait()
        return bool(text) or not finalize

    async def send(self, chat_id, content, **_):
        self.sends.append(content)
        return SendResult(success=True, message_id="1")


async def _turn(*segments, final, then=lambda consumer: None, hang=False):
    adapter = _GrowOnly()
    adapter.hang = hang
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
    await async_wait_until(lambda: bool(adapter.frames) or not any(segments), timeout=10)
    then(consumer)
    consumer.finish(final or None)
    if hang:
        await async_wait_until(lambda: bool(adapter.bubbles), timeout=10)
        task.cancel()
    await asyncio.wait_for(task, 10)
    return adapter, consumer


CODE = "Run `pip install foo`, then:\n\n```python\nif one:\n    print('two')\n    done()\n\n\nprint('three')\n```\n\nThat is all."
FIXED = CODE.replace("    done()", "done()")
KEY = "sk-" + "Ab9" * 12


@pytest.mark.asyncio
@pytest.mark.parametrize("segments, final, shown, in_bubble", [
    ((CODE + "\n",), CODE, CODE, True),
    # Cutting the MEDIA line out must not touch the blank lines of the code above it.
    ((CODE + "\n\nMEDIA:/tmp/a.pdf",), CODE + "\n\nMEDIA:/tmp/a.pdf", CODE, True),
    # The gateway's final is only the text after the last tool; the bubble also holds what came before it.
    (("I will check.", "\n\nIt is 42."), "It is 42.\n\n(checked)", "I will check.\n\nIt is 42.\n\n(checked)", True),
    # Both sides are compared as displayed.
    (("On it.", "\n\nHere:\n\nMEDIA:/tmp/a.pdf\n\nSee it."), "Here:\n\nMEDIA:/tmp/a.pdf\n\nSee it.", "On it.\n\nHere:\n\nSee it.", True),
    (("On it.", "\n\n[[audio_as_voice]]\nIt is ready."), "[[audio_as_voice]]\nIt is ready.", "On it.\n\nIt is ready.", True),
    (("On it.", f"\n\nIt is {KEY} here."), f"It is {KEY} here.", "On it.\n\nIt is sk-Ab9...9Ab9 here.", True),
    # A correction restarted the answer inside the same segment.
    (("Please wait for\n\nThis is new.",), "This is new.", "Please wait for\n\nThis is new.", True),
    # Nothing after the last tool: an earlier answer is reused, or the final was never streamed.
    (("On it.", "\n\nIt is 42.", ""), "It is 42.", "On it.\n\nIt is 42.", True),
    (("It is 42.\n", ""), "It is 42.", "It is 42.", True),
    (("On it.", ""), "It is 42.", "On it.\n\nIt is 42.", True),
    # Another text, even one that begins like the shown last paragraph or differs only in a space.
    (("It is cancelled.\n\nOK",), "OK, it is on.", "It is cancelled.\n\nOK", False),
    ((CODE,), FIXED, CODE, False),
])
async def test_every_frame_extends_the_previous_one_and_the_reply_is_shown_once(segments, final, shown, in_bubble):
    """``in_bubble`` False: the gateway sends the final, so the consumer neither sends it nor calls it delivered,
    also when closing the bubble outlasts the gateway's wait and is cancelled."""
    for hang in (False,) if in_bubble else (False, True):
        adapter, consumer = await _turn(*segments, final=final, hang=hang)
        assert (adapter.bubbles, adapter.sends) == ([shown], [])
        assert consumer.grow_only_final_shown(final) is consumer.final_response_sent is in_bubble


@pytest.mark.asyncio
async def test_a_turn_without_text_shows_no_placeholder_and_leaves_the_answer_to_the_gateway():
    adapter, consumer = await _turn(final="")
    assert adapter.bubbles == [] and adapter.sends == [] and not consumer.final_content_delivered


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["approval", "clarify", "silence"])
async def test_a_prompt_or_silence_marker_closes_the_bubble_as_shown(prompt):
    """The model's leading blank lines are in no frame, so not in the close either."""
    def ask(consumer):
        if prompt == "silence":
            consumer.on_segment_break()
            consumer.on_delta("NO_REPLY")
        else:
            consumer.close_for_approval_prompt(reopen=prompt == "clarify")
            consumer.on_delta("\n\nAll done.")

    adapter, _ = await _turn("\n\nI will check.", final="NO_REPLY" if prompt == "silence" else "All done.", then=ask)
    assert adapter.bubbles == ["I will check."] + ["All done."] * (prompt == "clarify")
    assert [text.strip() for text in adapter.sends] == ["All done."] * (prompt == "approval")
