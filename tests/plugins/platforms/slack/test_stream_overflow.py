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


def posted_body(kw):
    if "text" in kw:
        return kw["text"]
    return "".join(block["text"]["text"] for block in kw["blocks"])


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
        # Count visible messages separately from API calls. Slack can split long
        # top-level text even when the request is well under its truncation cap.
        body = posted_body(kw)
        parts = [body[i:i + 4000] for i in range(0, len(body), 4000)] if "text" in kw else [body]
        ids = []
        for i, part in enumerate(parts):
            ts = f"{self.posts}.{i}" if i else str(self.posts)
            self.messages[ts] = part
            ids.append(ts)
        result = {"ok": True, "ts": ids[-1]}
        if len(ids) > 1:
            result["split_message_timestamps"] = ids
        return result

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
    assert [posted_body(kw) for kw in posts] == chunks[:1 if fail_post == 2 else 2]
    assert all(kw["thread_ts"] == "10.20" for kw in posts)
    if fail_post:
        assert "1" in slack.messages and not consumer.final_content_delivered
        assert not any(name == "delete" for name, _ in slack.events)
    else:
        assert list(slack.messages.values()) == chunks
        assert [name for name, _ in slack.events][-3:] == ["post", "post", "delete"]
        assert consumer.final_response_sent and consumer.delivered_final_matches(answer)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport,mid", [("edit", None), ("auto", None), ("auto", 13000)])
async def test_45k_has_two_visible_parts_even_when_slack_splits_long_text(transport, mid):
    slack = Slack()
    answer = prose(45000)
    consumer = await stream(slack, answer, transport=transport, intermediate=mid)
    parts = consumer.adapter.truncate_message(answer, 39000)
    assert len(parts) == 2
    assert len(slack.messages) == 2
    assert list(slack.messages.values()) == parts
    assert [op for op, _ in slack.events[-3:]] == ["post", "post", "delete"]
    for _, payload in slack.events[-3:-1]:
        assert "text" not in payload and payload["thread_ts"] == "10.20"
        assert 1 <= len(payload["blocks"]) <= 50
        for block in payload["blocks"]:
            assert block["type"] == "section" and block["text"]["type"] == "mrkdwn"
            assert 0 < len(block["text"]["text"]) <= 3000
    assert consumer.final_response_sent and consumer.delivered_final_matches(answer)


@pytest.mark.asyncio
async def test_chunk_layout_is_chosen_per_formatted_part_without_reformatting():
    slack = Slack()
    consumer = make_stream(slack, rich_blocks=True, reply_broadcast=True, unfurl_links=False)
    adapter = consumer.adapter
    answer = "[docs](https://example.com) & " + prose(40000)
    result = await adapter.send("C1", answer, metadata=consumer.metadata)
    assert result.success
    first, second = [kw for _, kw in slack.events]
    assert "text" not in first and first["reply_broadcast"]
    assert "blocks" not in second and "reply_broadcast" not in second
    assert first["unfurl_links"] is second["unfurl_links"] is False
    assert posted_body(first).startswith("<https://example.com|docs> &amp; ")
    assert list(slack.messages.values()) == adapter.truncate_message(adapter.format_message(answer), 39000)
    assert result.message_id == "2" and result.continuation_message_ids == ("1",)


@pytest.mark.asyncio
@pytest.mark.parametrize("code,as_exception", [
    ("invalid_blocks", True), ("msg_blocks_too_long", False), ("invalid_blocks_format", False), ("no_text", True)])
async def test_only_rejected_block_part_retries_as_text_and_records_slack_split(code, as_exception):
    slack = Slack()
    consumer = make_stream(slack)
    original = slack.chat_postMessage

    async def reject_second(**kw):
        if kw.get("blocks") and posted_body(kw).endswith("(2/2)"):
            slack.events.append(("reject", kw))
            error = SlackError(code)
            if as_exception:
                raise error
            return error.response
        return await original(**kw)

    slack.chat_postMessage = reject_second
    result = await consumer.adapter.send("C1", prose(45000), metadata=consumer.metadata)
    assert result.success and result.message_id == "2.1"
    assert result.raw_response["message_ids"] == ["1", "2", "2.1"]
    assert result.continuation_message_ids == ("1", "2")
    assert [op for op, _ in slack.events] == ["post", "reject", "post"]
    _, rejected, retry = [kw for _, kw in slack.events]
    assert "blocks" not in retry and retry["text"] == posted_body(rejected)
    assert retry["thread_ts"] == rejected["thread_ts"] == "10.20"


@pytest.mark.asyncio
async def test_oversized_link_declines_sections_without_clipping_or_reposting():
    slack = Slack()
    consumer = make_stream(slack)
    answer = "[docs](https://example.com/" + "x" * 4200 + ")"
    result = await consumer.adapter.send("C1", answer, metadata=consumer.metadata)
    assert result.success and result.raw_response["message_ids"] == ["1", "1.1"]
    assert len(slack.events) == 1 and "blocks" not in slack.events[0][1]
    assert "".join(slack.messages.values()) == consumer.adapter.format_message(answer)


@pytest.mark.asyncio
async def test_long_rich_post_preserves_heading_that_exceeds_header_limit():
    slack = Slack()
    consumer = make_stream(slack, rich_blocks=True)
    answer = "# " + "x" * 250 + "\n\n" + prose(4000)
    result = await consumer.adapter.send("C1", answer, metadata=consumer.metadata)
    assert result.success and len(slack.messages) == 1
    assert "text" not in slack.events[0][1]
    assert "x" * 250 in slack.messages["1"] and prose(4000) in slack.messages["1"]


@pytest.mark.asyncio
async def test_multipart_code_remains_balanced_and_complete():
    slack = Slack()
    answer = "```python\n" + "print('ok')\n" * 3800 + "```"
    consumer = await stream(slack, answer)
    assert consumer.delivered_final_matches(answer) and len(slack.messages) == 2
    assert sum(body.count("print('ok')") for body in slack.messages.values()) == 3800
    for _, payload in slack.events[-3:-1]:
        for block in payload["blocks"]:
            text = block["text"]["text"]
            assert len(text) <= 3000 and text.count("```") % 2 == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "truncated", "missing_ts"])
async def test_uncertain_second_block_post_never_recovers_by_posting_text(failure):
    slack = Slack()
    original = slack.chat_postMessage

    async def fail_second(**kw):
        if not posted_body(kw).endswith("(2/2)"):
            return await original(**kw)
        slack.events.append(("post", kw))
        if failure == "timeout":
            raise TimeoutError("timeout waiting for invalid_blocks check")
        if failure == "truncated":
            return {"ok": True, "ts": "3", "warning": "message_truncated"}
        return {"ok": True}

    slack.chat_postMessage = fail_second
    consumer = await stream(slack, prose(45000))
    assert [op for op, _ in slack.events] == ["post", "post", "post"]
    assert all("text" not in kw for _, kw in slack.events[1:])
    assert list(slack.messages) == ["1", "2"]
    assert consumer.delivery_uncertain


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
        if len(posted_body(kw)) < 4000:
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
    assert len([1 for name, kw in slack.events if name == "post" and posted_body(kw) == answer]) == 1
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


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["edit", "auto"])
@pytest.mark.parametrize("cleanup", ["status", "delete"])
async def test_cancel_after_both_receipts_never_replays_confirmed_parts(transport, cleanup):
    slack = Slack()
    consumer = make_stream(slack, transport)
    answer = prose(45000)
    parts = consumer.adapter.truncate_message(answer, 39000)
    entered = asyncio.Event()

    async def stalled_cleanup(*args, **kwargs):
        if not entered.is_set() and all(p in slack.messages.values() for p in parts):
            entered.set()
            await asyncio.Event().wait()

    if cleanup == "delete":
        slack.chat_delete = stalled_cleanup
    else:
        consumer.adapter.stop_typing = stalled_cleanup
    consumer.on_delta(answer[:500])
    task = asyncio.create_task(consumer.run())
    try:
        await async_wait_until(lambda: slack.messages, timeout=5)
        consumer.on_delta(answer[500:])
        consumer.finish(answer)
        await asyncio.wait_for(entered.wait(), 5)
    finally:
        task.cancel()  # gateway flush deadline during post-confirmation cleanup
        await asyncio.gather(task, return_exceptions=True)
    assert [posted_body(kw) for op, kw in slack.events if op == "post" and kw.get("blocks")] == parts
    assert consumer.final_response_sent and consumer.delivered_final_matches(answer)


@pytest.mark.asyncio
async def test_cancel_during_second_post_does_not_report_success_or_delete_preview():
    slack = Slack()
    consumer = make_stream(slack, "auto")
    adapter = consumer.adapter
    answer = prose(45000)
    await adapter.send_draft("C1", 1, answer[:500], metadata=consumer.metadata)
    original = slack.chat_postMessage

    async def cancel_second(**kw):
        if slack.posts:
            raise asyncio.CancelledError
        return await original(**kw)

    slack.chat_postMessage = cancel_second
    with pytest.raises(asyncio.CancelledError):
        await adapter.send("C1", answer, metadata={**consumer.metadata, "notify": True})
    assert list(slack.messages) == ["native", "1"]
    assert not any(op == "delete" for op, _ in slack.events)


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["word " * 1200, "a & b " * 1000], ids=["plain", "escaped"])
async def test_lost_bounded_preview_receipt_does_not_skip_the_unsent_middle(prefix):
    slack = Slack()
    original = slack.chat_postMessage

    async def lose_receipt(**kw):
        result = await original(**kw)
        if slack.posts == 1:
            raise TimeoutError("timed out after delivery")
        return result

    slack.chat_postMessage = lose_receipt
    consumer = make_stream(slack)
    answer = prefix + "end."
    consumer.on_delta(prefix)
    task = asyncio.create_task(consumer.run())
    try:
        await async_wait_until(lambda: slack.messages, timeout=5)
        consumer.on_delta("end.")
        consumer.finish(answer)
        await asyncio.wait_for(task, 5)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert consumer.delivery_uncertain
    assert " ".join(" ".join(slack.messages.values()).split()) == consumer.adapter.format_message(answer)
    assert not any(op == "delete" for op, _ in slack.events)
