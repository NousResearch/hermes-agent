"""A rejected stream tail can be retried without replaying acknowledged or uncertain prefixes."""

import asyncio
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_notifications import GatewayNotificationsMixin
from gateway.run_turn import GatewayTurnMixin
from gateway.session import SessionSource
from tests.gateway.test_stream_consumer import _mattermost_stream


class Runner(GatewayTurnMixin, GatewayNotificationsMixin):
    adapter: object

    def _thread_metadata_for_source(self, source, reply_to_message_id=None, *, include_parent_fallback=True):
        return {"thread_id": source.thread_id}

    def _reply_anchor_for_event(self, event):
        return event.message_id

    def _delivery_adapter_for(self, source):
        return self.adapter

    def _voice_realtime_controller_for_event(self, event):
        return None  # Mattermost turns are not Discord voice consults.

    def _should_send_voice_reply(self, event, response, agent_messages, already_sent=False):
        return False


@pytest.mark.parametrize("lost_head", [False, True])
@pytest.mark.parametrize("words", [90, 200])
@pytest.mark.asyncio
async def test_rejected_tail_handoff_keeps_prefix_and_requested_files(tmp_path, monkeypatch, lost_head, words):
    outcomes = {i: 400 for i in range(2, 20)}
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
    runner = Runner()
    runner.adapter = adapter
    turn = SimpleNamespace(stream_consumer_holder=[consumer], source=source, session_key="s")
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


@pytest.mark.parametrize("tail_outcome", [TimeoutError(), 503])
@pytest.mark.asyncio
async def test_unacknowledged_tail_is_never_given_to_ordinary_final_lane(tail_outcome):
    adapter, consumer, posts, _edits = _mattermost_stream({2: tail_outcome})
    final = " ".join(f"word{i:03d}" for i in range(90))
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    runner = Runner()
    runner.adapter = adapter
    result = {"final_response": final}
    await runner._run_agent_mark_streamed_delivery(result, SimpleNamespace(
        stream_consumer_holder=[consumer], source=SimpleNamespace(platform=adapter.platform), session_key="s"))
    assert result.get("already_sent") is True
    assert "delivery_fallback_text" not in result
    assert len(posts) == 2


@pytest.mark.asyncio
async def test_partial_native_continuation_hands_off_only_unacknowledged_tail():
    # The second sealed head is rejected; its fallback accepts a slice then rejects the rest.
    adapter, consumer, posts, _edits = _mattermost_stream({2: 400, 4: 400})
    final = " ".join(f"word{i:03d}" for i in range(200))
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    runner = Runner()
    runner.adapter = adapter
    result = {"final_response": final}
    await runner._run_agent_mark_streamed_delivery(result, SimpleNamespace(
        stream_consumer_holder=[consumer], source=SimpleNamespace(platform=adapter.platform), session_key="s"))
    correction = result["delivery_fallback_text"].split("\n\n", 1)[1]
    assert len(posts) == 4
    delivered = posts[0]["message"] + " " + posts[2]["message"] + " " + correction
    assert re.findall(r"word\d{3}", delivered) == final.split(), "acknowledged slices must not be replayed"
