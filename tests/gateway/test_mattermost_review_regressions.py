"""Mattermost delivery regressions: thread anchors, bounded captions, batch receipts, flat fallback."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_notifications import GatewayNotificationsMixin
from gateway.run_turn import GatewayTurnMixin
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from plugins.platforms.mattermost.adapter import MattermostAdapter
from tests.gateway.test_stream_consumer import _assert_gateway_does_not_replay, _mattermost_stream


@pytest.mark.asyncio
async def test_mattermost_interim_lost_head_survives_rejected_tail_at_finish():
    from tests.waiting import async_wait_until

    adapter, consumer, posts, edits = _mattermost_stream({1: TimeoutError(), 2: 400, 3: 400})
    final = " ".join(f"word{i:03d}" for i in range(90))
    consumer.on_delta(final)
    task = asyncio.create_task(consumer.run())
    try:
        await async_wait_until(lambda: len(posts) >= 2, timeout=5, what="the rejected tail")
    finally:
        consumer.finish(final)
        await asyncio.wait_for(task, 5)
    assert consumer.owns_uncertain_final and consumer.delivery_uncertain
    assert len(posts) == 3 and posts[1]["message"] == posts[2]["message"]
    assert "word000" not in posts[2]["message"] and not edits
    handoff = consumer.take_delivery_fallback(final)
    assert handoff
    correction = handoff["delivery_fallback_text"]
    assert "word000" not in correction and correction.endswith("word089")
    assert (await adapter.send("channel", correction, metadata={"thread_id": "root"})).success
    await _assert_gateway_does_not_replay(adapter, consumer, posts, edits, final)


def _adapter(**extra):
    return MattermostAdapter(PlatformConfig(extra={"max_post_length": 500, **extra}))


@pytest.mark.asyncio
async def test_thread_root_lookup_timeout_keeps_the_original_reply_anchor():
    adapter = _adapter(reply_mode="thread")
    adapter._api_get = AsyncMock(side_effect=TimeoutError())
    adapter._api_post = AsyncMock(return_value={"id": "posted"})

    result = await adapter.send("channel", "reply content", reply_to="original-post")

    assert result.success
    assert [c.args[1]["root_id"] for c in adapter._api_post.await_args_list] == ["original-post"]


@pytest.mark.asyncio
async def test_long_caption_is_bounded_and_files_ride_on_the_last_post(tmp_path):
    adapter = _adapter(reply_mode="thread")
    adapter._api_get = AsyncMock(return_value={"root_id": "root"})
    adapter._upload_file = AsyncMock(return_value="file-a")
    adapter._api_post = AsyncMock(side_effect=[{"id": "post-1"}, {"id": "post-2"}])
    path = tmp_path / "image.png"
    path.write_bytes(b"image")
    caption = "  @here\n![keep](https://example.com/image)\t" + "x" * 700 + "  "

    result = await adapter.send_image_file("channel", str(path), caption=caption, reply_to="root")

    payloads = [c.args[1] for c in adapter._api_post.await_args_list]
    assert "".join(p["message"] for p in payloads) == caption  # never reformatted or trimmed
    assert all(len(p["message"]) <= 500 and p["root_id"] == "root" and p["props"]["disable_mentions"]
               for p in payloads)
    assert [p.get("file_ids") for p in payloads] == [None, ["file-a"]]
    assert result.success and (*result.continuation_message_ids, result.message_id) == ("post-1", "post-2")


@pytest.mark.asyncio
async def test_later_image_batch_lost_ack_keeps_receipt_without_per_image_replay():
    adapter = _adapter(reply_mode="off")
    adapter._load_batch_image = AsyncMock(return_value=(b"image", "image.png", "image/png"))
    adapter._upload_file = AsyncMock(side_effect=[f"file-{i}" for i in range(6)])
    adapter._api_post = AsyncMock(side_effect=[{"id": "first"}, {"_delivery_uncertain": True}])
    adapter.send_image_file = AsyncMock(side_effect=AssertionError("per-image fallback replayed a batch"))

    result = await adapter.send_multiple_images("channel", [("file:///unused", "caption")] * 6)

    assert [c.args[1]["file_ids"] for c in adapter._api_post.await_args_list] == [
        [f"file-{i}" for i in range(5)], ["file-5"]]
    assert not result.success and result.message_id == "first"
    assert result.raw_response["delivery_uncertain"]


@pytest.mark.asyncio
async def test_suppressed_warning_does_not_block_flat_recovery_of_a_full_post():
    adapter = _adapter(reply_mode="thread")
    adapter.warning_text = MagicMock(return_value=" ")
    adapter._api_post = AsyncMock(side_effect=[{"_post_broken_thread_root": True}, {"id": "flat"}])
    body = "f" * 500

    data = await adapter._post_preserving_thread(
        "channel", {"channel_id": "channel", "root_id": "bad", "message": body}, {"notify": True})

    payloads = [c.args[1] for c in adapter._api_post.await_args_list]
    assert data["id"] == "flat" and payloads[1] == {"channel_id": "channel", "message": body}


@pytest.mark.asyncio
async def test_flat_warning_receipt_survives_rejected_content_through_native_retry():
    """Broken thread root: the separate flat warning lands, then the content post is rejected before
    any slice completes. The warning id is a partial receipt, so the native retry neither resends nor
    falls back to plain text (both repeat delivery), and no content is claimed as delivered."""
    adapter = _adapter(reply_mode="thread")
    adapter._api_get = AsyncMock(return_value={})
    adapter.warning_notifications_enabled = MagicMock(return_value=True)
    replies = [(400, "Invalid RootId parameter"), (201, {"id": "warning"}), (400, "invalid message")]
    posts = []

    def post(url, **kwargs):
        posts.append(kwargs["json"])
        status, body = replies[len(posts) - 1] if len(posts) <= len(replies) else (201, {"id": f"post-{len(posts)}"})
        response = AsyncMock()
        response.__aenter__.return_value, response.__aexit__.return_value = response, False
        response.status, response.json.return_value = status, body if isinstance(body, dict) else {}
        response.text.return_value = body if isinstance(body, str) else ""
        return response

    adapter._session = MagicMock()
    adapter._session.post.side_effect = post
    content = "c" * 500  # fills one post: the warning goes first, on its own

    result = await adapter._send_with_retry("channel", content, reply_to="root", metadata={"notify": True})

    assert [p.get("root_id") for p in posts] == ["root", None, None], "the warning or the content was sent again"
    assert posts[1]["message"].startswith("⚠️") and posts[2]["message"] == content
    assert not result.success and result.message_id == "warning"
    assert result.raw_response["partial_overflow"] and result.raw_response["delivered_chunks"] == 0
    assert result.raw_response["delivered_prefix"] == "", "unattempted content claimed as delivered"


@pytest.mark.asyncio
async def test_lost_flat_warning_does_not_hold_back_rejected_thread_content():
    """Broken thread root: the threaded content is rejected, then the separate flat warning's
    acknowledgement is lost (5xx). The never-posted content still goes out flat, once."""
    adapter = _adapter(reply_mode="thread")
    adapter._api_get = AsyncMock(return_value={})
    adapter.warning_notifications_enabled = MagicMock(return_value=True)
    replies = [(400, "Invalid RootId parameter"), (503, ""), (201, {"id": "flat-content"})]
    posts = []

    def post(url, **kwargs):
        posts.append(kwargs["json"])
        status, body = replies[len(posts) - 1] if len(posts) <= len(replies) else (201, {"id": f"post-{len(posts)}"})
        response = AsyncMock()
        response.__aenter__.return_value, response.__aexit__.return_value = response, False
        response.status, response.json.return_value = status, body if isinstance(body, dict) else {}
        response.text.return_value = body if isinstance(body, str) else ""
        return response

    adapter._session = MagicMock()
    adapter._session.post.side_effect = post
    content = "c" * 500  # fills one post: the warning goes first, on its own

    result = await adapter._send_with_retry("channel", content, reply_to="root", metadata={"notify": True})

    assert [p.get("root_id") for p in posts] == ["root", None, None], "content held back or sent again"
    assert posts[1]["message"].startswith("⚠️") and posts[2]["message"] == content
    assert result.success and result.message_id == "flat-content"
    assert not (result.raw_response or {}).get("delivery_uncertain")


@pytest.mark.parametrize("fence", ["```", "``````"])
@pytest.mark.asyncio
async def test_mattermost_posts_keep_indentation_and_clean_fences(fence):
    adapter = _adapter()
    adapter._api_post = AsyncMock(return_value={"id": "ok"})
    lines = ["if ready:", *(f"    report({n:03d})" for n in range(90))]
    source = f"{fence}python\n" + "\n".join(lines) + f"\n{fence}"
    result = await adapter.send("channel", source)
    posts = [call.args[1]["message"] for call in adapter._api_post.await_args_list]
    assert result.success and len(posts) > 1
    assert [line for p in posts for line in p.splitlines()[1:-1]] == lines
    assert all(len(p) <= 500 and p.startswith(fence + "python\n") and p.endswith("\n" + fence) for p in posts)


@pytest.mark.asyncio
async def test_mattermost_overflow_of_existing_preview_reopens_source_fence():
    _, consumer, posts, edits = _mattermost_stream({})
    lines = [f"    report({n:03d})" for n in range(45)]
    source = "````python\n" + "\n".join(lines) + "\n````"
    consumer._len_fn, consumer._safe_limit = consumer._resolve_length_budget()
    assert await consumer._first_send("````python\n    report(000)\n````", finalize=False)
    consumer._accumulated = consumer._stream_ledger = source
    assert await consumer._seal_overflow_heads(final=True)
    assert await consumer._send_or_edit(consumer._accumulated, finalize=True)
    messages = [edits[-1]["message"], posts[-1]["message"]]
    assert all(m.startswith("````python\n") and m.endswith("\n````") for m in messages)
    assert [line for m in messages for line in m.splitlines()[1:-1]] == lines


class _Runner(GatewayTurnMixin, GatewayNotificationsMixin):
    adapter: object

    def _thread_metadata_for_source(self, source, reply_to_message_id=None, *, include_parent_fallback=True):
        return {"thread_id": source.thread_id}

    def _reply_anchor_for_event(self, event):
        return event.message_id

    def _delivery_adapter_for(self, source):
        return self.adapter

    def _voice_realtime_controller_for_event(self, event):
        return None  # Mattermost turns are not Discord voice consults.

    def _should_send_voice_reply(self, event, response, agent_messages, *, already_sent=False):
        return False


@pytest.mark.parametrize("rewrite", [True, False], ids=["rewrite", "continued-fence"])
@pytest.mark.asyncio
async def test_mattermost_retry_after_lost_preview_and_final(rewrite):
    from tests.waiting import async_wait_until

    _, consumer, posts, _ = _mattermost_stream({1: TimeoutError(), 2: TimeoutError()}, cursor=" ▉")
    preview = "Draft: four checks failed." if rewrite else "```py\nprint('one')"
    final = "All checks passed." if rewrite else preview + "\nprint('two')\n```"
    consumer.on_delta(preview)
    task = asyncio.create_task(consumer.run())
    try:
        await async_wait_until(lambda: consumer._preview_uncertain, timeout=5, what="lost preview ack")
    finally:
        consumer.finish(final)
        await asyncio.wait_for(task, 5)
    assert consumer.delivery_uncertain and len(posts) == 2
    if rewrite:
        assert posts[1]["message"].startswith("Correction:") and posts[1]["message"].endswith(final)
        assert consumer.uncertain_delivery_text == posts[1]["message"]
    else:
        assert posts[1]["message"] == "```py\nprint('two')\n```"
        assert consumer.uncertain_delivery_text == preview + "\n```\n" + posts[1]["message"]


@pytest.mark.parametrize("rejected", [True, False], ids=["rejected-rewrite", "link-after-code"])
@pytest.mark.asyncio
async def test_lost_preview_respects_the_final_post_boundary(rejected):
    from tests.waiting import async_wait_until

    _, consumer, posts, _ = _mattermost_stream({1: TimeoutError(), 2: 400 if rejected else TimeoutError()})
    preview = "Draft" if rejected else "```py\nx = 1\n```\nhttps://example.org/part"
    final = "Verified report" if rejected else preview + "two"
    consumer.on_delta(preview)
    task = asyncio.create_task(consumer.run())
    try:
        await async_wait_until(lambda: consumer._preview_uncertain, timeout=5, what="lost preview ack")
    finally:
        consumer.finish(final)
        await asyncio.wait_for(task, 5)
    assert len(posts) == 2
    if rejected:
        handoff = consumer.take_delivery_fallback(final)
        assert handoff and handoff["delivery_fallback_text"].endswith(final)
        assert not consumer.delivery_uncertain  # no second copy for the delivery ledger
    else:
        assert posts[1]["message"] == "two"
        assert consumer.uncertain_delivery_text == final


@pytest.mark.asyncio
async def test_uncertain_preview_before_tool_does_not_label_a_fresh_answer_as_a_duplicate():
    from tests.waiting import async_wait_until

    _, consumer, posts, _ = _mattermost_stream({1: TimeoutError()})
    consumer.on_delta("I will check the report.\n")
    task = asyncio.create_task(consumer.run())
    final = "The report passed."
    try:
        await async_wait_until(lambda: consumer._preview_uncertain, timeout=5, what="lost preview ack")
        consumer.on_segment_break()
        consumer.on_delta(final)
    finally:
        consumer.finish(final)
        await asyncio.wait_for(task, 5)
    assert [post["message"] for post in posts][1:] == [final]
    assert not consumer.delivery_uncertain


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("lost, reject_tail", [(1, True), (2, True), (1, False), (3, False), (1, "connect")])
@pytest.mark.asyncio
async def test_ledger_owns_only_the_unconfirmed_stream_slice(queued, native, lost, reject_tail):
    from tests.gateway.test_stale_finalize_suppression import _make_runner

    outcomes = {3: 400} if reject_tail is True else {}
    adapter, consumer, posts, _ = _mattermost_stream({**outcomes, lost: TimeoutError()})
    if reject_tail == "connect":
        import aiohttp

        post = adapter._session.post.side_effect

        def fail_before_sending_tail(url, **kwargs):
            if len(posts) == 2:
                posts.append(kwargs["json"])
                raise aiohttp.ClientConnectorError(MagicMock(), OSError("offline"))
            return post(url, **kwargs)

        adapter._session.post.side_effect = fail_before_sending_tail
    if native:
        adapter.streaming_overflow_limit = lambda: 2000
    adapter.ledger_attempted_final = AsyncMock(return_value=True)
    # The source contains the consumed newline, never a stream position counter.
    parts = ["🦉" * 400 + "\n", "b" * 400 + "\n", "last " * 40 + "done"]
    final = "".join(parts)
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    assert len(posts) == 3 and posts[2]["message"] == parts[2]
    runner = _make_runner(adapter)
    source = SessionSource(platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root")
    if queued:
        assert await runner._deliver_queued_first_response(
            final, source=source, adapter=adapter, metadata={"thread_id": "root"}, event_message_id=None,
            text_already_delivered=consumer.final_response_sent, stream_consumer=consumer,
            session_key="s", inbound_message_id="first")
    else:
        event = MessageEvent(text="report", source=source, message_id="first")
        result = {"final_response": final}
        turn = TurnContext(stream_consumer_holder=[consumer], source=source, session_key="s")
        await runner._run_agent_mark_streamed_delivery(result, turn)
        reply = await runner._hmwa_deliver_turn_response(event, source, None, "s", 1, result, [], final, None, False)
        if reply:
            assert (await adapter.send("channel", reply, metadata={"thread_id": "root"})).success
    if reject_tail:
        assert len(posts) == 4 and posts[-1]["message"].split("\n\n", 1) == [
            "Correction: The remaining reply was not delivered earlier.", parts[2]]
    else:
        assert len(posts) == 3
    [attempt] = adapter.ledger_attempted_final.await_args_list
    recorded_event, key, text = attempt.args
    assert key == "s" and (recorded_event.ledger_message_id or recorded_event.message_id) == "first"
    assert text == parts[lost - 1]


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("fence", [False, True])
@pytest.mark.asyncio
async def test_mattermost_retry_separates_plain_posts_across_a_confirmed_gap(fence, native):
    adapter, consumer, posts, _ = _mattermost_stream({i: TimeoutError() for i in (1, 3, 4)})
    if native:
        adapter.streaming_overflow_limit = lambda: 2000
    link = "https://example.org/" + "x" * 1180
    code = "```text\n" + "a" * 340 + "\n```"
    final = link + ("\n" + code if fence else "")
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    assert len(posts) == (4 if fence else 3)
    head, middle, tail = (p["message"].split(" ", 1)[0] for p in posts[:3])
    assert head + middle + tail == link
    assert consumer.uncertain_delivery_text == head + "\n" + tail + ("\n" + code if fence else "")


@pytest.mark.asyncio
async def test_mattermost_retry_separates_posts_across_a_sealed_preview():
    from tests.waiting import async_wait_until

    _, consumer, posts, edits = _mattermost_stream({1: TimeoutError(), 3: TimeoutError()})
    start = " ".join(f"word{i:03d}" for i in range(90))
    rest = " " + " ".join(f"word{i:03d}" for i in range(90, 150))
    consumer.on_delta(start)
    task = asyncio.create_task(consumer.run())
    try:
        await async_wait_until(lambda: consumer.message_id == "post-2", timeout=5, what="the confirmed preview")
        consumer.on_delta(rest)
    finally:
        consumer.finish(start + rest)
        await asyncio.wait_for(task, 5)
    assert len(posts) == 3 and edits and "word089" in edits[-1]["message"]
    retry = consumer.uncertain_delivery_text
    assert retry.startswith("word000") and retry.endswith("word149") and "word089" not in retry
    assert "\n" in retry


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("separator", [" ", "\n", "\n\n  "])
@pytest.mark.asyncio
async def test_mattermost_retry_keeps_prose_separator_after_code(native, separator):
    adapter, consumer, posts, _ = _mattermost_stream({1: TimeoutError(), 2: TimeoutError()})
    if native:
        adapter.streaming_overflow_limit = lambda: 2000
    final = "```text\nexample\n```\n" + "a" * 340 + separator + "b" * 260
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    assert len(posts) == 2 and posts[1]["message"].startswith("b")
    assert consumer.uncertain_delivery_text == final


@pytest.mark.parametrize(("attachment", "visible"), [
    ("MEDIA:/nonexistent/fixture.pdf\n```text\nexample\n```", "\n```text\nexample\n```"),
    ("[Guide](MEDIA:/nonexistent/fixture.pdf)", "Guide"),
    ("![photo](MEDIA:/nonexistent/fixture.pdf)", ""),
])
@pytest.mark.asyncio
async def test_mattermost_retry_hides_attachment_without_joining_words(attachment, visible):
    _, consumer, posts, _ = _mattermost_stream({1: TimeoutError(), 2: TimeoutError()})
    final = attachment + "\n" + "a" * 310 + "end  \nstart" + "b" * 260
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    assert len(posts) == 2 and posts[1]["message"].startswith("start")
    assert all("fixture.pdf" not in p["message"] for p in posts)
    assert posts[0]["message"].startswith(visible + "\naaa")
    assert consumer.uncertain_delivery_text.startswith(visible + "\naaa")
    assert "fixture.pdf" not in consumer.uncertain_delivery_text
    assert "end  \nstart" in consumer.uncertain_delivery_text


@pytest.mark.asyncio
async def test_mattermost_lost_fence_does_not_break_a_link_across_plain_posts():
    _, consumer, posts, _ = _mattermost_stream({i: TimeoutError() for i in (1, 2, 3)})
    link = "https://example.org/" + "x" * 720
    final = link + "\n```text\n" + "a" * 330 + "\n```"
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    assert len(posts) == 3 and posts[2]["message"].startswith("```text")
    assert consumer.uncertain_delivery_text == final


@pytest.mark.parametrize("native", [False, True], ids=["sealed", "native"])
@pytest.mark.parametrize("lost", [(1,), (2,), (1, 2), (3,)], ids=["marker", "path", "both", "tail"])
@pytest.mark.asyncio
async def test_mattermost_ledger_preserves_fenced_posts(tmp_path, monkeypatch, native, lost):
    from tests.gateway.test_stale_finalize_suppression import _make_runner

    adapter, consumer, posts, _ = _mattermost_stream({i: TimeoutError() for i in lost})
    if native:
        adapter.streaming_overflow_limit = lambda: 2000
    path = tmp_path / "report.txt"
    path.touch()
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (tmp_path,))
    ledger = AsyncMock(return_value=True)
    monkeypatch.setattr("gateway.platforms.base.ledger_attempted", ledger)
    adapter.extract_local_files = MagicMock(wraps=adapter.extract_local_files)
    secret = "sk-proj-" + "Q" * 40
    final = (f"```sh\n# {secret}\n" + "a" * 390 + "\nNO_REPLY\n"
             + f"cat {path}  # ".ljust(380, "b") + "\n" + "c" * 350 + "\n```")
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    assert len(posts) == 3 and posts[0]["message"].endswith("\nNO_REPLY\n```")
    assert posts[1]["message"].startswith(f"```sh\ncat {path}")

    runner = _make_runner(adapter)
    source = SessionSource(platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root")
    event = MessageEvent(text="example", source=source, message_id="first")
    turn = TurnContext(stream_consumer_holder=[consumer], source=source, session_key="s")
    result = {"final_response": final}
    await runner._run_agent_mark_streamed_delivery(result, turn)
    assert result["delivery_uncertain"] and result["already_sent"]
    await runner._ledger_uncertain_streamed_final(event, "s", result["delivery_uncertain_text"], adapter)
    [attempt] = ledger.await_args_list
    retry = attempt.args[3]
    assert secret not in retry
    assert retry == "\n".join(posts[i - 1]["message"] for i in lost)
    adapter.extract_local_files.assert_not_called()


@pytest.mark.parametrize("voice", [True, False], ids=["typed-auto-voice", "automation-evidence"])
@pytest.mark.asyncio
async def test_correction_is_only_the_outbound_text(voice):
    from tests.gateway.test_stale_finalize_suppression import _make_runner

    adapter = _adapter()
    runner = _make_runner(adapter)
    source = SessionSource(platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root")
    event = MessageEvent(text="report", message_type=MessageType.TEXT, source=source, message_id="first")
    runner._voice_mode[runner._voice_key_for_source(source)] = "all" if voice else "off"
    runner._send_voice_reply = AsyncMock()
    final = "Verified the report.\nAll checks passed."
    correction = "Correction: The remaining reply was not delivered earlier.\n\nAll checks passed."
    result = {"final_response": final, "delivery_fallback_text": correction}
    runner._hmwa_runtime_footer_line = MagicMock(return_value="runtime")
    footer, response = await runner._hmwa_footered_reply(result, source, "s", final, 1, False)
    reply = await runner._hmwa_deliver_turn_response(event, source, None, "s", 1, result, [], response, footer, False)
    assert reply == correction + "\n\nruntime"
    if voice:
        runner._send_voice_reply.assert_awaited_once_with(event, final)
    else:
        runner._send_voice_reply.assert_not_awaited()
        assert runner._final_text_for_post_turn_hooks(reply, event) == final


@pytest.mark.parametrize("lost_head", [False, True])
@pytest.mark.parametrize("words", [90, 200])
@pytest.mark.asyncio
async def test_rejected_tail_handoff_keeps_prefix_and_requested_files(tmp_path, monkeypatch, lost_head, words):
    outcomes: dict[int, int | TimeoutError] = {i: 400 for i in range(2, 20)}
    if lost_head:
        outcomes[1] = TimeoutError()
    adapter, consumer, posts, _edits = _mattermost_stream(outcomes)
    path = tmp_path / "report.pdf"
    path.write_bytes(b"report")
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (tmp_path,))
    adapter._upload_file = AsyncMock(return_value="report-file")
    source = SessionSource(platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root")
    event = MessageEvent(text="send the report", message_type=MessageType.TEXT, source=source, message_id="inbound")
    final = " ".join(f"word{i:03d}" for i in range(words)) + f"\nMEDIA:{path}"
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    runner = _Runner()
    runner.adapter = adapter
    turn = TurnContext(stream_consumer_holder=[consumer], source=source, session_key="s")
    result = {"final_response": final}
    await runner._run_agent_mark_streamed_delivery(result, turn)

    assert result.get("already_sent") is not True
    correction = result["delivery_fallback_text"]
    assert correction.startswith("Correction:")
    assert "word000" not in correction and "MEDIA:" not in correction
    assert correction.endswith(f"word{words - 1:03d}")
    assert result["delivery_error"]
    assert result["final_response"] == final
    # The ordinary lane owns only the tail, but still uploads the original response's attachments.
    outcomes.clear()
    text = await runner._hmwa_deliver_turn_response(
        event, source, SimpleNamespace(session_id="s"), "s", 1, result, [], final, None, False)
    assert text == correction
    assert sum(bool(post.get("file_ids")) for post in posts) == 1
    assert posts[-1]["file_ids"] == ["report-file"]
    sent = await adapter.send(source.chat_id, text, metadata=runner._event_thread_metadata(event, source))
    assert sent.success
    assert sum("word000" in post["message"] for post in posts) == 1
    assert all(post["root_id"] == "root" for post in posts)
    repeated = {"final_response": final}
    await runner._run_agent_mark_streamed_delivery(repeated, turn)
    assert repeated.get("already_sent") is True
    assert "delivery_fallback_text" not in repeated


@pytest.mark.parametrize("lost_ack", [None, 1, 2, 3], ids=["confirmed", "head", "tail", "correction"])
@pytest.mark.asyncio
async def test_queued_followup_only_posts_rejected_tail(tmp_path, monkeypatch, lost_ack):
    from tests.gateway.test_stale_finalize_suppression import _make_runner

    outcomes: dict[int, int | TimeoutError] = {2: 400}
    if lost_ack:
        outcomes[lost_ack] = TimeoutError()
    adapter, consumer, posts, edits = _mattermost_stream(outcomes)
    adapter.send_typing = AsyncMock()
    adapter._upload_file = AsyncMock(return_value="report-file")
    path = tmp_path / "report.pdf"
    path.write_bytes(b"report")
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (tmp_path,))
    final = " ".join(f"word{i:03d}" for i in range(90)) + f"\nMEDIA:{path}"
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    assert len(posts) == 2 and posts[1]["message"].endswith("word089")

    runner = _make_runner(adapter)
    source = SessionSource(platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root")
    turn = TurnContext(stream_consumer_holder=[consumer], source=source, session_key="s", inbound_message_id="first",
                       _status_thread_metadata={"thread_id": "root"})
    pending = MessageEvent(text="next", source=source, message_id="second")
    # Refusing the next input hands the first result back to normal completion, even after a lost ack.
    runner._prepare_profile_scoped_inbound_message_text = AsyncMock(return_value=None if lost_ack == 3 else pending.text)
    runner._run_agent = AsyncMock(return_value={"final_response": "next answer", "messages": []})
    result = {"final_response": final, "messages": []}
    returned = await runner._run_agent_queued_followup(turn, adapter, pending.text, pending, dict(result), result, None)
    if lost_ack == 3:
        first = MessageEvent(text="report", source=source, message_id="first")
        assert await runner._hmwa_deliver_turn_response(
            first, source, None, "s", None, returned, [], final, None, False) is None
    else:
        assert returned["final_response"] == "next answer"
    assert result["final_response"] == final and not edits
    texts = [p["message"] for p in posts if not p.get("file_ids")]
    if lost_ack == 2:  # no proof that the original tail was rejected
        assert len(texts) == 2
    else:
        assert len(texts) == 3 and texts[2].startswith("Correction:")
        assert texts[2].split("\n\n", 1)[1] == texts[1]
    assert [p["file_ids"] for p in posts if p.get("file_ids")] == [["report-file"]]
    assert all(p["root_id"] == "root" for p in posts)


@pytest.mark.asyncio
async def test_uncertain_native_split_keeps_indented_code():
    adapter, consumer, posts, _ = _mattermost_stream({1: TimeoutError()})
    adapter.streaming_overflow_limit = lambda: 2000
    prefix, tail = "a" * 499 + "\n", "    # literal"
    consumer.on_delta(prefix + tail)
    consumer.finish(prefix + tail)
    await asyncio.wait_for(consumer.run(), 5)
    assert [post["message"] for post in posts] == [prefix, tail]


@pytest.mark.parametrize("uncertain_post", [1, 2])
@pytest.mark.parametrize("reject_tail", [False, True])
@pytest.mark.asyncio
async def test_first_final_native_split_resumes_only_unattempted_text(uncertain_post, reject_tail):
    outcomes: dict[int, int | TimeoutError] = {uncertain_post: TimeoutError()}
    if reject_tail:
        outcomes[3] = 400
    adapter, consumer, posts, _ = _mattermost_stream(outcomes)
    # The stream frame fits its budget but the adapter splits it into 500-character posts.
    adapter.streaming_overflow_limit = lambda: 2000
    final = "a" * 500 + "b" * 500 + "c" * 200
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)

    assert [post["message"] for post in posts] == [final[:500], final[500:1000], final[1000:]]
    assert all(post["root_id"] == "root" for post in posts)
    runner = _Runner()
    runner.adapter = adapter
    source = SessionSource(platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root")
    turn = TurnContext(stream_consumer_holder=[consumer], source=source, session_key="s")
    result = {"final_response": final}
    await runner._run_agent_mark_streamed_delivery(result, turn)
    assert result.get("delivery_uncertain") is True
    if reject_tail:
        assert result.get("already_sent") is not True
        assert result["delivery_fallback_text"].split("\n\n", 1)[1] == final[1000:]
    else:
        assert result.get("already_sent") is True and "delivery_fallback_text" not in result


@pytest.mark.parametrize("outcome", [400, TimeoutError()])
@pytest.mark.asyncio
async def test_native_fallback_only_sends_missing_fenced_lines(outcome):
    adapter, consumer, posts, _ = _mattermost_stream({3: outcome})
    prefix = "The acknowledged preview.\n"
    lines = [f"    report({n:03d})" for n in range(90)]
    final = prefix + "````py\n" + "\n".join(lines) + "\n````"
    assert await consumer._first_send(prefix, finalize=False)
    consumer._enter_fallback_mode(prefix)
    await consumer._send_fallback_final(final)
    runner = _Runner()
    runner.adapter = adapter
    source = SessionSource(platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root")
    turn = TurnContext(stream_consumer_holder=[consumer], source=source, session_key="s")
    result = {"final_response": final}
    await runner._run_agent_mark_streamed_delivery(result, turn)
    bodies = [p["message"] for p in posts[1:]]
    if outcome == 400:
        bodies.pop(1)  # refused post
        correction = result["delivery_fallback_text"].split("\n\n", 1)[1]
        assert (await adapter.send("channel", correction, metadata={"thread_id": "root"})).success
        assert len(bodies) == 1
        bodies.extend(p["message"] for p in posts[3:])
    else:
        assert result["delivery_uncertain"] and "delivery_fallback_text" not in result
    assert all(m.startswith("````py\n") and m.endswith("\n````") for m in bodies)
    assert [line for m in bodies for line in m.splitlines()[1:-1]] == lines
