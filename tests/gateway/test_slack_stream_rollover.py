"""Slack's append-only previews must roll over before the answer is finished."""

import asyncio
from functools import partial

import pytest

from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from plugins.platforms.slack.adapter import SlackAdapter
from tests.gateway.test_slack_native_streaming import META, _make_adapter
from tests.gateway.test_stream_consumer_secret_redaction import _KEY


async def _stream(monkeypatch, frames, *, unavailable=False, refuse_post=False):
    adapter, client = _make_adapter()
    shown, sealed, previews = {}, [], []

    async def record(method, **kw):
        if unavailable and method == "chat_startStream":
            raise ValueError("missing_scope")
        if refuse_post and method == "chat_postMessage" and client.chat_postMessage.await_count == 1:
            raise ValueError("post refused")
        ts = kw.get("ts", f"{len(shown) + 1}.000")
        body = kw.get("text", shown.get(ts, "") + kw.get("markdown_text", ""))
        if method == "chat_stopStream":
            sealed.append(ts)
        shown[ts] = body
        return {"ok": True, "ts": ts}

    for method in ("chat_startStream", "chat_appendStream", "chat_stopStream", "chat_postMessage", "chat_update"):
        getattr(client, method).side_effect = partial(record, method)

    cfg = StreamConsumerConfig(transport="draft", edit_interval=0, buffer_threshold=1)
    consumer = GatewayStreamConsumer(adapter, "D1", cfg, metadata=META)
    final = "".join(frames) + "Done."
    remaining = iter(frames)

    async def next_tick():
        # Feed one delta per drain, after all SDK calls for the previous frame.
        await asyncio.sleep(0)
        previews.append((client.chat_startStream.await_count, list(shown.values()), list(sealed)))
        if (delta := next(remaining, None)) is not None:
            consumer.on_delta(delta)
        else:
            consumer.finish(final)

    monkeypatch.setattr(consumer, "_tick", next_tick)
    consumer.on_delta(next(remaining))
    await asyncio.wait_for(consumer.run(), timeout=5)
    assert consumer.final_response_sent and consumer.delivered_final_matches(final)
    assert not adapter._active_streams
    for method in (client.chat_startStream, client.chat_postMessage):
        for call in method.await_args_list:
            assert call.kwargs["channel"] == "D1" and call.kwargs["thread_ts"] == META["thread_id"]
    if unavailable:
        client.chat_startStream.assert_awaited_once()
        client.chat_postMessage.assert_awaited_once()
        client.chat_update.assert_awaited()
    else:
        assert len(sealed) == len(set(sealed)) == client.chat_startStream.await_count
        assert all(len(shown[ts]) <= 12_000 for ts in sealed)
        client.chat_update.assert_not_awaited()
    return previews, "".join(shown.values())


@pytest.mark.asyncio
async def test_second_stream_grows_before_finish(monkeypatch):
    # The last paragraph break precedes the acknowledged prefix: never rewind to it.
    prefix = "Start. " * 1400 + "\n\n" + "x" * 2000
    frames = [prefix, "y" * 500 + " Second preview.", " Still streaming."]
    previews, body = await _stream(monkeypatch, frames)
    starts, messages, sealed = previews[1]
    assert starts == 2 and sealed == ["1.000"]
    assert messages[0].startswith(prefix) and messages[1].endswith("Second preview.")
    assert previews[2][1][1] == messages[1] + frames[2]
    assert body == "".join(frames) + "Done."


@pytest.mark.asyncio
async def test_refused_later_head_does_not_repeat_sealed_stream(monkeypatch):
    frames = ["Opening.", "A sentence.\n" * 2200 + "Last preview."]
    _, body = await _stream(monkeypatch, frames, refuse_post=True)
    assert body == "".join(frames) + "Done."


@pytest.mark.asyncio
async def test_multiple_live_rollovers(monkeypatch):
    frames = [f"Section {i}. " * 650 + "End." for i in range(5)]
    previews, body = await _stream(monkeypatch, frames)
    assert previews[-1][0] == 3
    assert len(previews[-1][2]) == 2
    assert body == "".join(frames) + "Done."


@pytest.mark.asyncio
async def test_unavailable_stream_does_not_limit_edits(monkeypatch):
    # Exercise fallback without assuming any particular chat.update limit.
    monkeypatch.setattr(SlackAdapter, "DRAFT_STREAM_LIMIT", 1000, raising=False)
    frames = ["Opening.", " Normal update." * 90]
    _, body = await _stream(monkeypatch, frames, unavailable=True)
    assert body == "".join(frames) + "Done."


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [0, 300, 11_800])
async def test_burst_across_multiple_limits(monkeypatch, first):
    text = "A sentence.\n" * 3300 + "Last preview."
    frames = [text[:first], text[first:]] if first else [text]
    previews, body = await _stream(monkeypatch, frames)
    assert len(previews[-1][1]) == 4
    assert body == text + "Done."


@pytest.mark.asyncio
@pytest.mark.parametrize("hidden", ["MEDIA:/tmp/attachment.xlsx", _KEY], ids=["attachment", "secret"])
async def test_hidden_text_across_cut(monkeypatch, hidden):
    frames = ["abc " * 2997 + "\n", hidden[:4], hidden[4:16], hidden[16:] + "\n" + "More. " * 100 + "End."]
    previews, body = await _stream(monkeypatch, frames)
    assert len(previews[-1][1]) == 2
    for _, messages, _ in previews:
        assert all("MEDIA:" not in msg and "attachment" not in msg and _KEY[6:16] not in msg for msg in messages)
    assert body == GatewayStreamConsumer._clean_for_display("".join(frames) + "Done.")


@pytest.mark.asyncio
async def test_open_fence_stays_append_only_until_rollover(monkeypatch):
    frames = ["Diagram:\n```text\n" + "left -> right\n" * 800, "next row\n" * 150, "```\nAfter."]
    previews, body = await _stream(monkeypatch, frames)
    assert previews[0][1] == [frames[0]]
    assert previews[1][0] == 2
    assert body.replace("\n``````text\n", "") == "".join(frames) + "Done."
