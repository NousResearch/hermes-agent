"""Stream corrections retain footers, unattempted slices, and uncertain delivery obligations."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway import delivery_ledger as dl
from gateway.platforms.event import MessageEvent, MessageType
from gateway.runtime_footer import FooteredReply
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from persistence_assembly import profile_scope
from tests.gateway.test_mattermost_stream_recovery import Runner
from tests.gateway.test_stream_consumer import _mattermost_stream


def _turn(adapter, consumer):
    runner = Runner()
    runner.adapter = adapter
    source = SessionSource(platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root")
    event = MessageEvent(text="send the report", message_type=MessageType.TEXT, source=source, message_id="inbound")
    turn = TurnContext(stream_consumer_holder=[consumer], source=source, session_key="s")
    return runner, source, event, turn


@pytest.mark.parametrize("attachment", ["none", "document", "image"])
@pytest.mark.asyncio
async def test_rejected_tail_correction_preserves_footer_once(tmp_path, monkeypatch, attachment):
    outcomes = {2: 400}
    adapter, consumer, posts, _edits = _mattermost_stream(outcomes)
    runner, source, event, turn = _turn(adapter, consumer)
    final = " ".join(f"word{i:03d}" for i in range(90))
    if attachment != "none":
        path = tmp_path / ("report.pdf" if attachment == "document" else "image.png")
        path.write_bytes(b"attachment")
        monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (tmp_path,))
        adapter._upload_file = AsyncMock(return_value="report-file")
        # Exercise the shared caption contract with a media-capable adapter.
        adapter.media_caption_limit = 500
        final += f"\nMEDIA:{path}"
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    result = {"final_response": final}
    await runner._run_agent_mark_streamed_delivery(result, turn)
    correction = result["delivery_fallback_text"]
    outcomes.clear()

    footer = "model-name · 25%"
    response = FooteredReply(final, footer)  # the normal turn owner already built this footer
    text = await runner._hmwa_deliver_turn_response(
        event, source, SimpleNamespace(session_id="s"), "s", 1, result, [], response, footer, False)
    delivered, _ = await adapter.send_final_ledgered(
        event, "s", text, runner._event_thread_metadata(event, source), reply_to=event.message_id)

    assert delivered.success
    successful = [post for index, post in enumerate(posts, 1) if index != 2]
    assert sum(post["message"].count(footer) for post in successful) == 1
    assert str(text) == (correction if attachment == "image" else str(FooteredReply(correction, footer)))
    assert sum("word000" in post["message"] for post in posts) == 1
    assert all(post["root_id"] == "root" for post in posts)
    if attachment != "none":
        adapter._upload_file.assert_awaited_once()
        assert sum(bool(post.get("file_ids")) for post in posts) == 1


@pytest.mark.parametrize("rejected", [2, 3])
@pytest.mark.asyncio
async def test_rejected_native_continuation_after_preview_preserves_every_ack(rejected):
    adapter, consumer, posts, _ = _mattermost_stream({rejected: 400})
    prefix = "The acknowledged preview.\n"
    tail = "a" * 500 + "b" * 500 + "c" * 200
    assert await consumer._first_send(prefix, finalize=False)
    consumer._enter_fallback_mode(prefix)
    await consumer._send_fallback_final(prefix + tail)
    runner, _, _, turn = _turn(adapter, consumer)
    result = {"final_response": prefix + tail}
    await runner._run_agent_mark_streamed_delivery(result, turn)
    correction = result["delivery_fallback_text"].split("\n\n", 1)[1]
    assert len(posts) == rejected
    assert "".join(p["message"] for p in posts[:-1]) + correction == prefix + tail
    assert not result.get("already_sent") and not result.get("delivery_uncertain")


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
    runner, _, _, turn = _turn(adapter, consumer)
    result = {"final_response": final}
    await runner._run_agent_mark_streamed_delivery(result, turn)
    assert result.get("delivery_uncertain") is True
    if reject_tail:
        assert result.get("already_sent") is not True
        assert result["delivery_fallback_text"].split("\n\n", 1)[1] == final[1000:]
    else:
        assert result.get("already_sent") is True and "delivery_fallback_text" not in result


@pytest.mark.parametrize("uncertain_post", [2, 3])
@pytest.mark.parametrize("outcome", [TimeoutError(), 503])
@pytest.mark.asyncio
async def test_native_continuation_sends_slices_after_uncertainty(uncertain_post, outcome):
    adapter, consumer, posts, _edits = _mattermost_stream({uncertain_post: outcome})
    prefix = "The acknowledged preview.\n"
    tail = "a" * 500 + "b" * 500 + "c" * 200
    assert await consumer._first_send(prefix, finalize=False)
    consumer._enter_fallback_mode(prefix)
    await consumer._send_fallback_final(prefix + tail)

    assert [post["message"] for post in posts] == [prefix, tail[:500], tail[500:1000], tail[1000:]]
    assert all(post["root_id"] == "root" for post in posts)
    assert consumer.delivery_uncertain
    runner, _source, _event, turn = _turn(adapter, consumer)
    result = {"final_response": prefix + tail}
    await runner._run_agent_mark_streamed_delivery(result, turn)
    assert result.get("already_sent") is True
    assert result.get("delivery_uncertain") is True
    assert "delivery_fallback_text" not in result


@pytest.mark.asyncio
async def test_rejected_unattempted_suffix_hands_off_without_replaying_uncertain_slice():
    adapter, consumer, posts, _edits = _mattermost_stream({3: TimeoutError(), 4: 400})
    prefix = "The acknowledged preview.\n"
    tail = "a" * 500 + "b" * 500 + "c" * 200
    assert await consumer._first_send(prefix, finalize=False)
    consumer._enter_fallback_mode(prefix)
    await consumer._send_fallback_final(prefix + tail)
    runner, source, event, turn = _turn(adapter, consumer)
    result = {"final_response": prefix + tail}
    await runner._run_agent_mark_streamed_delivery(result, turn)

    correction = result["delivery_fallback_text"]
    assert correction.split("\n\n", 1)[1] == "c" * 200
    assert result.get("already_sent") is not True and result.get("delivery_uncertain") is True
    sent = await adapter.send(source.chat_id, correction, metadata=runner._event_thread_metadata(event, source))
    assert sent.success
    assert [post["message"] for post in posts] == [prefix, tail[:500], tail[500:1000], tail[1000:], correction]


@pytest.mark.asyncio
async def test_uncertain_head_remains_recoverable_after_successful_tail_correction(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=tmp_path))
    monkeypatch.setattr(dl, "_owner_stamp", lambda: (os.getpid(), 202))
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: True)
    adapter, consumer, posts, _edits = _mattermost_stream({1: TimeoutError(), 2: 400})
    runner, source, event, turn = _turn(adapter, consumer)
    final = " ".join(f"word{i:03d}" for i in range(90))
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    result = {"final_response": final}
    await runner._run_agent_mark_streamed_delivery(result, turn)
    correction = result["delivery_fallback_text"]
    text = await runner._hmwa_deliver_turn_response(
        event, source, SimpleNamespace(session_id="s"), "s", 1, result, [], final, "", False)
    sent, _ = await adapter.send_final_ledgered(
        event, "s", text, runner._event_thread_metadata(event, source), reply_to=event.message_id)

    assert sent.success and text == correction
    assert sum("word000" in post["message"] for post in posts) == 1
    # A successful correction must not settle the earlier lost-ack obligation.
    pending = dl.pending_retries()
    assert pending, "unconfirmed head lost its recovery obligation after the tail succeeded"
    rows = dl.sweep_failed_for_runtime(adapter.platform.value, now=pending[0]["not_before"] + 1)
    # Recover only the unconfirmed head. The corrected tail has already arrived.
    tail = correction.split("\n\n", 1)[1]
    assert tail and final.endswith(tail)
    assert len(rows) == 1 and rows[0]["content"] == final.removesuffix(tail).rstrip()
    assert "word089" not in rows[0]["content"]
    assert rows[0]["thread_id"] == "root"
    assert result.get("delivery_uncertain") is True
