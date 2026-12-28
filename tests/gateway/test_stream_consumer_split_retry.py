"""A refused part of a long streamed reply is sent again on its own: text already in the chat is never repeated,
and nothing is lost (#177668)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from tests.waiting import async_wait_until

WORDS = [f"w{i:03d}" for i in range(340)]
TEXT = " ".join(WORDS)
RATE_LIMITED = dict(success=False, error="Too many requests", retry_after=0.001)
REFUSED = dict(success=False, error="Forbidden", raw_response={"permanent": True})


class _Chat:
    """Keeps what each message shows; ``answer(call number, text)`` may refuse a send or drop its id."""

    def __init__(self, answer=lambda n, text: None):
        self.shown, self.sends, self.answer = {}, [], answer
        self.adapter = SimpleNamespace(MAX_MESSAGE_LENGTH=800, send=self.send, edit_message=self.edit,
                                       truncate_message=BasePlatformAdapter.truncate_message)

    def words(self):
        return [w for text in self.shown.values() for w in text.split() if w.startswith("w")]

    async def send(self, chat_id, content, **kwargs):
        self.sends.append(content)
        result = SendResult(**({"success": True, "message_id": str(len(self.sends))}
                               | (self.answer(len(self.sends), content) or {})))
        if result.success:
            self.shown[str(len(self.sends))] = content
        return result

    async def edit(self, chat_id, message_id, content, **kwargs):
        self.shown[message_id] = content
        return SendResult(success=True, message_id=message_id)

    def consumer(self):
        return GatewayStreamConsumer(self.adapter, "chat", StreamConsumerConfig(edit_interval=0.01, cursor=""))


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RATE_LIMITED, REFUSED], ids=["rate-limited", "refused"])
@pytest.mark.parametrize("refused_call", [1, 2, 3])
async def test_a_part_refused_once_is_sent_again_alone(refused_call, failure):
    chat = _Chat(lambda n, text: failure if n == refused_call else None)
    consumer = chat.consumer()
    consumer.on_delta(TEXT)
    consumer.finish(TEXT)
    await consumer.run()
    assert chat.words() == WORDS
    assert consumer.final_response_sent and consumer.delivered_final_matches(TEXT)


@pytest.mark.asyncio
async def test_a_refused_tail_after_an_edited_preview_is_sent_again_alone():
    """The first message is already on screen and grows past the limit; the message after it is refused."""
    lines = "\n".join(" ".join(WORDS[i:i + 10]) for i in range(0, 200, 10))
    chat = _Chat(lambda n, text: RATE_LIMITED if n == 2 else None)
    consumer = chat.consumer()
    task = asyncio.create_task(consumer.run())
    consumer.on_delta(lines[:100])
    await async_wait_until(lambda: chat.shown)
    consumer.on_delta(lines[100:])
    consumer.finish(lines)
    await asyncio.wait_for(task, 5)
    assert chat.words() == WORDS[:200]
    assert consumer.final_response_sent and consumer.delivered_final_matches(lines)


@pytest.mark.asyncio
@pytest.mark.parametrize("call", [1, 2])
async def test_a_part_accepted_without_an_id_counts_as_shown(call):
    chat = _Chat(lambda n, text: {"message_id": None} if n == call else None)
    consumer = chat.consumer()
    consumer.on_delta(TEXT)
    consumer.finish(TEXT)
    await consumer.run()
    assert chat.words() == WORDS and consumer.final_response_sent


@pytest.mark.asyncio
async def test_a_reply_whose_rest_never_lands_is_not_reported_delivered():
    chat = _Chat(lambda n, text: REFUSED if n > 1 else None)
    consumer = chat.consumer()
    consumer.on_delta(TEXT)
    consumer.finish(TEXT)
    await consumer.run()
    assert sum("w000" in text for text in chat.sends) == 1
    assert not consumer.final_response_sent and not consumer.final_content_delivered
