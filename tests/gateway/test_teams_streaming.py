"""Teams reply streaming: the real adapter and stream consumer on a stand-in for the SDK's message stream that
applies Teams' rules (an update contains the text already streamed; refusals surface when the stream closes)."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.run import GatewayRunner
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from tests.gateway._plugin_adapter_loader import load_plugin_adapter
from tests.waiting import async_wait_until

teams = load_plugin_adapter("teams")
streaming = sys.modules[teams.TeamsStreamingMixin.__module__]
CHAT, INBOUND = "19:group@thread.v2", "1700000000001"


class _Teams:
    """What the chat shows (``messages``), and the SDK surface the adapter calls. ``elsewhere`` holds the texts
    not sent through the message's own context, which is what places them next to the stream."""

    id = "bot"

    def __init__(self, refuse_close=None, refuse_update=False, refuse_send=0, slow_close=False):
        self.messages, self.open, self.emitted, self.elsewhere, self._handlers = {}, set(), "", [], []
        self.refuse_close, self.refuse_update, self.refuse_send = refuse_close, refuse_update, refuse_send
        self.closing, self.may_close = asyncio.Event(), asyncio.Event()
        if not slow_close:
            self.may_close.set()

    def create(self, *, placement):
        assert placement == "match_level"
        self._id = None
        return self

    def on_chunk(self, handler):
        self._handlers.append(handler)

    def emit(self, text):
        self.emitted += text
        if self.refuse_close == "start":
            return
        if self._id is None:
            self._id = f"stream-{len(self.messages)}"
            self.messages[self._id] = ""
            self.open.add(self._id)
        self.messages[self._id] += text
        for handler in self._handlers:
            asyncio.ensure_future(handler(SimpleNamespace(id=self._id)))

    async def close(self):
        self.closing.set()
        await self.may_close.wait()
        if self.refuse_close:
            raise RuntimeError("Content stream is not allowed")
        self.open.discard(self._id)
        return SimpleNamespace(id=self._id)

    async def send(self, chat_id, activity, *, service_url=None):
        if self.refuse_send:
            self.refuse_send -= 1
            raise RuntimeError("503 Service Unavailable")
        text, message_id = (activity, None) if isinstance(activity, str) else (activity.text, activity.id)
        if message_id and self.refuse_update:
            raise RuntimeError("403 Forbidden")
        if not message_id:
            self.elsewhere.append(text)
        message_id = message_id or f"sent-{len(self.messages)}"
        self.messages[message_id] = text
        self.open.discard(message_id)
        return SimpleNamespace(id=message_id)

    async def reply(self, chat_id, message_id, text):
        return await self.send(chat_id, text)

    async def send_in_place(self, text):
        sent = await self.send(CHAT, text)
        self.elsewhere.pop()
        return sent

    def inbound(self, message_id, *, mentions=(), reply_to=None):
        """The SDK context of a group message."""
        return SimpleNamespace(stream=self, send=self.send_in_place, conversation_ref=SimpleNamespace(service_url="u"),
                               activity=SimpleNamespace(
            id=message_id, text="hi", reply_to_id=reply_to, attachments=[],
            from_=SimpleNamespace(id="29:user", aad_object_id="user", name="User"), recipient=SimpleNamespace(id="28:bot"),
            conversation=SimpleNamespace(id=CHAT, conversation_type="groupChat", name="Group", tenant_id="t"),
            entities=[SimpleNamespace(type="mention", mentioned=SimpleNamespace(id=m)) for m in mentions]))


class _Activity(SimpleNamespace):
    def __init__(self, text):
        super().__init__(text=text, id=None)

    def with_id(self, message_id):
        self.id = message_id
        return self


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(streaming, "_UPDATE_INTERVAL", 0.01)
    monkeypatch.setitem(sys.modules, "microsoft_teams.api", SimpleNamespace(MessageActivityInput=_Activity))
    monkeypatch.setattr(teams.TeamsAdapter, "_send_with_retry", lambda self, chat_id, content, **kwargs:
                        self.send(chat_id, content, **kwargs))


async def _turn(chat, *segments, final, during=None, stop=False):
    adapter = teams.TeamsAdapter(PlatformConfig(enabled=True, extra={"require_mention": True}))
    adapter._app, adapter.handle_message = chat, AsyncMock()
    await adapter._on_message(chat.inbound(INBOUND, mentions=["bot"]))
    current = [True]
    consumer = GatewayStreamConsumer(adapter, CHAT, StreamConsumerConfig(cursor="", chat_type="group", transport="auto"),
                                     initial_reply_to_id=INBOUND, run_still_current=lambda: current[0])
    task = asyncio.create_task(consumer.run())
    for index, text in enumerate(segments):
        if index:
            consumer.on_segment_break()
        for start in range(0, len(text), max(40, len(text) // 20)):
            consumer.on_delta(text[start:start + max(40, len(text) // 20)])
            await async_wait_until(consumer._queue.empty, timeout=10)
        await async_wait_until(lambda: bool(chat.emitted), timeout=10)
    if during:
        await async_wait_until(lambda: consumer._native_stream_opened, timeout=10)
        await during(consumer)
    if stop:
        current[0] = False
    else:
        consumer.finish(final)
    if not chat.may_close.is_set():  # the gateway's flush window runs out while Teams is still closing
        await asyncio.wait_for(chat.closing.wait(), 10)
        task.cancel()
        asyncio.get_running_loop().call_later(0.05, chat.may_close.set)
    await asyncio.wait_for(task, 10)
    if not stop and not GatewayRunner._run_agent_stream_confirmed_final_delivery(consumer, final):
        await adapter.send(CHAT, final)  # the gateway's own final send
    return list(chat.messages.values())


ANSWER = "It is 42, and here is a longer explanation of why that is so."


@pytest.mark.asyncio
@pytest.mark.parametrize("segments", [(ANSWER,), ("I will check.", f"\n\n{ANSWER}")])
@pytest.mark.parametrize("teams_does", [
    {},
    {"slow_close": True},  # outlasts the gateway's flush window
    {"refuse_close": "expired"},  # completed in place
    {"refuse_close": "start"},  # never started: one plain message
    {"refuse_close": "start", "refuse_send": 1},  # nothing landed: the gateway owes the final, alone
])
async def test_the_reply_is_shown_once_and_whole_whatever_teams_does_to_the_stream(teams_does, segments):
    chat = _Teams(**teams_does)
    messages = await _turn(chat, *segments, final=ANSWER)
    assert (messages, chat.open) == ([ANSWER if "refuse_send" in teams_does else "".join(segments)], set())


@pytest.mark.asyncio
async def test_a_reply_past_the_message_limit_continues_in_ordinary_messages():
    lines = [f"value_{i:05d} = {i}" for i in range(2000)]
    text = "```python\n" + "\n\n\n".join(lines) + "\n```"  # the cut lands on blank lines inside the block
    messages = await _turn(_Teams(), text, final=text)
    assert len(messages) > 1 and all(len(m) <= 28000 and m.count("\n```") + m.startswith("```") == 2 for m in messages)
    assert [line for m in messages for line in m.split("\n") if line.startswith("value_")] == lines


@pytest.mark.asyncio
@pytest.mark.parametrize("teams_does, answer", [
    ({}, "A long line of the report.\n" * 1100),  # past the limit: the rest follows
    ({"refuse_close": "expired", "refuse_update": True}, ANSWER),
    ({"refuse_close": "start"}, ANSWER),
])
async def test_whatever_is_sent_after_a_stream_lands_where_the_stream_is(teams_does, answer):
    chat = _Teams(**teams_does)
    messages = await _turn(chat, answer, final=answer)
    assert (chat.elsewhere, answer.strip().endswith(messages[-1].strip())) == ([], True)


@pytest.mark.asyncio
async def test_a_direct_reply_to_the_open_bubble_passes_the_mention_gate():
    async def answer_it(consumer):
        bubble, = consumer.adapter._app.open
        await consumer.adapter._on_message(consumer.adapter._app.inbound("1700000000002", reply_to=bubble))
        assert consumer.adapter.handle_message.await_count == 2
        sent_ids.append((bubble, consumer.adapter._sent_ids))

    sent_ids = []
    await _turn(_Teams(refuse_close="expired"), ANSWER, final=ANSWER, during=answer_it)
    (bubble, remembered), = sent_ids
    assert remembered.count(bubble) == 1


@pytest.mark.asyncio
async def test_a_stopped_turn_closes_its_bubble():
    chat = _Teams()
    assert await _turn(chat, ANSWER, final=None, stop=True) == [ANSWER]
    assert chat.open == set()


@pytest.mark.asyncio
async def test_an_approval_prompt_before_any_text_adds_no_placeholder_message():
    async def ask(consumer):
        await consumer.close_for_approval_prompt()[0]
        consumer.on_delta(ANSWER)

    assert await _turn(_Teams(), final=ANSWER, during=ask) == [ANSWER]
