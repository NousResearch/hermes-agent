"""Drive the real stream consumer and Slack adapter against Slack's distinct wire limits."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.run_turn import GatewayTurnMixin
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from plugins.platforms.slack.adapter import SlackAdapter
from tests.waiting import async_wait_until


class SlackError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = {"ok": False, "error": code}


class Slack:
    def __init__(self):
        self.messages = {}
        self.events = []
        self.reject_blocks = False
        self.fail_post = None
        self.delete_error = None
        self.posts = 0

    async def chat_postMessage(self, **kw):
        self.posts += 1
        self.events.append(("post", kw))
        if self.fail_post == self.posts:
            raise SlackError("channel_not_found")
        ts = str(self.posts)
        self.messages[ts] = kw["text"]
        return {"ok": True, "ts": ts}

    async def chat_update(self, **kw):
        self.events.append(("edit", kw))
        if len(kw.get("text", "")) > 4000:
            raise SlackError("msg_too_long")
        if kw.get("blocks") and self.reject_blocks:
            raise SlackError("invalid_blocks")
        self.messages[kw["ts"]] = (
            "".join(block["text"]["text"] for block in kw["blocks"]) if kw.get("blocks")
            else kw["text"])
        return {"ok": True, "ts": kw["ts"]}

    async def chat_delete(self, **kw):
        self.events.append(("delete", kw))
        if self.delete_error:
            raise SlackError(self.delete_error)
        del self.messages[kw["ts"]]
        return {"ok": True}

    async def chat_startStream(self, **kw):
        self.events.append(("start", kw))
        self.messages["native"] = kw["markdown_text"]
        return {"ok": True, "ts": "native"}

    async def chat_appendStream(self, **kw):
        self.events.append(("append", kw))
        self._extend(kw)

    async def chat_stopStream(self, **kw):
        self.events.append(("stop", kw))
        self._extend(kw)

    def _extend(self, kw):
        new = self.messages["native"] + kw.get("markdown_text", "")
        if len(new) > 12000:
            raise SlackError("msg_too_long")
        self.messages["native"] = new


def make_stream(slack, transport="edit", **extra):
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-test", extra=extra))
    adapter._app = MagicMock()
    adapter._get_client = MagicMock(return_value=slack)
    adapter.stop_typing = AsyncMock()
    return GatewayStreamConsumer(
        adapter, "C1", StreamConsumerConfig(transport=transport, edit_interval=0.01, cursor="▉"),
        metadata={"thread_id": "10.20", "team_id": "T1", "user_id": "U1"})


def prose(length):
    return ("Text with spaces. " * (length // 18 + 1))[:length - 1] + "."


async def stream(slack, answer, *, transport="edit", intermediate=None):
    consumer = make_stream(slack, transport)
    consumer.on_delta(answer[:500])
    task = asyncio.create_task(consumer.run())
    try:
        await async_wait_until(lambda: slack.messages, timeout=5)
        if intermediate:
            consumer.on_delta(answer[500:intermediate])
            await async_wait_until(lambda: len(slack.events) >= 2, timeout=5)
        consumer.on_delta(answer[intermediate or 500:])
        consumer.finish(answer)
        await asyncio.wait_for(task, 10)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    # Exercise the gateway's second delivery decision as well as the consumer.
    if consumer.final_response_sent:
        response = {"final_response": answer}
        ctx = SimpleNamespace(stream_consumer_holder=[consumer], source=SimpleNamespace(chat_id="C1"),
                              session_key="slack:test")
        await GatewayTurnMixin()._run_agent_mark_streamed_delivery(response, ctx)
        assert response.get("already_sent") is True
    return consumer


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [2000, 4000, 4001, 6000, 15000])
async def test_stream_updates_original_message(length):
    slack = Slack()
    answer = prose(length)
    consumer = await stream(slack, answer, intermediate=length - 100)
    assert slack.messages == {"1": answer}
    assert consumer.message_id == "1"
    assert consumer.final_response_sent and consumer.delivered_final_matches(answer)
    assert [name for name, _ in slack.events] == ["post", "edit", "edit"]
    for _, payload in slack.events[1:]:
        assert len(payload.get("text", "")) <= 4000
        assert all(len(block["text"]["text"]) <= 3000 for block in payload.get("blocks", []))
    assert ("blocks" in slack.events[-1][1]) == (length > 4000)


@pytest.mark.asyncio
async def test_choose_layout_after_escaping_and_keep_link():
    slack = Slack()
    consumer = make_stream(slack)
    text = "A" * 2980 + " [reference](https://example.org/page) " + "&" * 300
    formatted = consumer.adapter.format_message(text)
    assert len(text) < 4000 < len(formatted)
    result = await consumer.adapter.edit_message("C1", "1", text, finalize=True)
    assert result.success and slack.messages == {"1": formatted}
    sections = slack.events[-1][1]["blocks"]
    assert any("<https://example.org/page|reference>" in b["text"]["text"] for b in sections)


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_error", [None, "cant_delete_message"])
async def test_rejected_layout_replaces_once_after_delivery(delete_error):
    slack = Slack()
    slack.reject_blocks = True
    slack.delete_error = delete_error
    answer = prose(6000)
    consumer = await stream(slack, answer, intermediate=5000)
    assert [name for name, _ in slack.events if name != "edit"] == ["post", "post", "delete"]
    assert all(len(kw.get("text", "")) <= 4000 for name, kw in slack.events if name == "edit")
    assert slack.events[-2][1]["thread_ts"] == "10.20"
    assert slack.messages["2"] == answer
    assert ("1" in slack.messages) == bool(delete_error)
    assert consumer.final_response_sent and consumer.delivered_final_matches(answer)
    assert consumer.message_id == "2"


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_post", [None, 2, 3])
async def test_all_chunks_must_land_before_preview_cleanup(fail_post):
    slack = Slack()
    slack.fail_post = fail_post
    answer = prose(45000)
    consumer = await stream(slack, answer)
    chunks = consumer.adapter.truncate_message(answer, consumer.adapter.MAX_MESSAGE_LENGTH)
    posts = [kw for name, kw in slack.events if name == "post"][1:]
    assert [kw["text"] for kw in posts] == chunks[:1 if fail_post == 2 else 2]
    assert all(kw["thread_ts"] == "10.20" for kw in posts)
    if fail_post:
        assert "1" in slack.messages and not consumer.final_content_delivered
        assert not any(name == "delete" for name, _ in slack.events)
    else:
        assert list(slack.messages.values()) == chunks
        assert [name for name, _ in slack.events][-3:] == ["post", "post", "delete"]
        assert consumer.final_response_sent and consumer.delivered_final_matches(answer)


@pytest.mark.asyncio
@pytest.mark.parametrize("length,mid", [(6000, 3000), (12000, None), (12001, None), (15000, 13000)])
async def test_native_stream_can_finish_on_the_same_timestamp(length, mid):
    slack = Slack()
    answer = prose(length)
    consumer = await stream(slack, answer, transport="auto", intermediate=mid)
    assert slack.messages == {"native": answer}
    assert consumer.message_id == "native"
    assert consumer.final_response_sent and consumer.delivered_final_matches(answer)
    assert sum(len(kw.get("markdown_text", "")) for _, kw in slack.events) <= 12000
    assert [name for name, _ in slack.events].count("stop") == 1
    assert not any(name in ("post", "delete") for name, _ in slack.events)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["edit", "auto"])
@pytest.mark.parametrize("failure", ["timeout", "missing_ts", "rejected", "truncated"])
async def test_unconfirmed_replacement_keeps_preview_and_never_posts_twice(transport, failure):
    slack = Slack()
    slack.reject_blocks = True
    original = slack.chat_postMessage

    async def post(**kw):
        if len(kw["text"]) < 4000:
            return await original(**kw)
        slack.events.append(("post", kw))
        if failure == "timeout":
            raise TimeoutError("timed out")
        if failure == "rejected":
            return {"ok": False, "error": "channel_not_found"}
        if failure == "truncated":
            return {"ok": True, "ts": "2", "response_metadata": {"warnings": ["message_truncated"]}}
        return {"ok": True}

    slack.chat_postMessage = post
    answer = prose(15000)
    consumer = await stream(slack, answer, transport=transport)
    assert len([1 for name, kw in slack.events if name == "post" and kw["text"] == answer]) == 1
    assert not any(name == "delete" for name, _ in slack.events)
    assert list(slack.messages) == ["native" if transport == "auto" else "1"]
    if failure == "rejected":
        assert not consumer.final_content_delivered
    else:
        assert consumer.delivery_uncertain


@pytest.mark.asyncio
async def test_burst_over_post_limit_opens_only_one_preview_and_waits_for_final():
    slack = Slack()
    consumer = make_stream(slack)
    answer = prose(45000)
    consumer.on_delta(answer)
    task = asyncio.create_task(consumer.run())
    try:
        await async_wait_until(lambda: slack.messages, timeout=5)
        assert list(slack.messages) == ["1"]
        assert len(slack.messages["1"]) <= 4000
    finally:
        consumer.finish(answer)
        await asyncio.wait_for(task, 10)
    assert list(slack.messages.values()) == consumer.adapter.truncate_message(answer, 39000)
    assert consumer.delivered_final_matches(answer)


@pytest.mark.asyncio
async def test_rejected_append_switches_to_edits_without_replaying_prefix():
    slack = Slack()
    slack.chat_appendStream = AsyncMock(side_effect=SlackError("msg_too_long"))
    answer = prose(6000)
    consumer = await stream(slack, answer, transport="auto", intermediate=4500)
    assert [op for op, _ in slack.events] == ["start", "stop", "edit", "edit"]
    assert slack.messages == {"native": answer}
    assert consumer.delivered_final_matches(answer)


@pytest.mark.asyncio
async def test_native_replacement_preserves_context_on_delete_failure():
    slack = Slack()
    slack.reject_blocks = True
    slack.delete_error = "cant_delete_message"
    answer = prose(15000)
    consumer = await stream(slack, answer, transport="auto")
    assert [op for op, _ in slack.events] == ["start", "stop", "edit", "post", "delete"]
    assert slack.events[-2][1]["thread_ts"] == "10.20"
    assert slack.events[-1][1]["ts"] == "native"
    assert slack.messages["1"] == answer
    assert consumer.message_id == "1" and consumer.delivered_final_matches(answer)


@pytest.mark.asyncio
async def test_long_code_sections_are_balanced_and_complete():
    slack = Slack()
    consumer = make_stream(slack)
    answer = "```python\n" + ("print('ok')\n" * 700) + "```"
    result = await consumer.adapter.edit_message("C1", "1", answer, finalize=True)
    assert result.success
    blocks = slack.events[-1][1]["blocks"]
    for block in blocks:
        text = block["text"]["text"]
        assert len(text) <= 3000 and text.count("```") % 2 == 0
    assert slack.messages["1"].count("print('ok')") == 700


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [669, 15000])
async def test_expired_native_stream_finishes_in_place_even_mid_word(length):
    slack = Slack()
    slack.chat_appendStream = AsyncMock(side_effect=SlackError("message_not_in_streaming_state"))
    # The first 500 characters end in the middle of q106. A new message would split it.
    answer = "a" * 498 + " q106 " + prose(length - 504)
    consumer = await stream(slack, answer, transport="auto", intermediate=600)
    assert [op for op, _ in slack.events] == ["start", "edit", "edit"]
    assert slack.messages == {"native": answer}
    assert consumer.message_id == "native" and consumer.delivered_final_matches(answer)


@pytest.mark.asyncio
async def test_workspace_and_flat_reply_routing_survive_replacement():
    slack = Slack()
    slack.reject_blocks = True
    consumer = make_stream(slack, reply_in_thread=False)
    adapter = consumer.adapter
    del adapter._get_client  # exercise workspace selection on the real adapter
    adapter._team_clients["T1"] = slack
    consumer = GatewayStreamConsumer(adapter, "C1", StreamConsumerConfig(cursor=""),
                                     metadata=consumer.metadata, initial_reply_to_id="10.20")
    answer = prose(6000)
    await consumer._send_or_edit(answer[:500])
    assert await consumer._send_or_edit(answer, finalize=True)
    assert slack.messages == {"2": answer}
    assert all("thread_ts" not in kw for name, kw in slack.events if name == "post")
    assert [name for name, _ in slack.events] == ["post", "edit", "post", "delete"]
