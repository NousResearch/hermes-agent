"""Slack literal JSON is never reparsed as mrkdwn or used to seal the answer."""
from unittest.mock import AsyncMock
import pytest
from tests.gateway.test_slack_native_streaming import _make_adapter, META, _open_streams


@pytest.mark.asyncio
async def test_literal_send_edit_and_active_draft_are_independent():
    adapter, client = _make_adapter()
    await adapter.send_draft("D1", 7, "answer prefix", metadata=META)
    text = '{"text": "``` <@U123> <!channel> ![x](https://example.test/) & \"quoted\""}'
    metadata = {**META, "_literal_text": True, "_interim_send": True, "_suppress_mentions": True}
    sent = await adapter.send("D1", text, metadata=metadata)
    assert sent.success
    payload = client.chat_postMessage.await_args.kwargs
    assert payload["mrkdwn"] is False
    assert payload["parse"] == "none" and payload["link_names"] is False
    assert payload["unfurl_links"] is False and payload["unfurl_media"] is False
    assert ''.join(b["text"]["text"] for b in payload["blocks"]) == text
    assert all(b["text"]["type"] == "plain_text" for b in payload["blocks"])
    assert payload["thread_ts"] == META["thread_id"]
    await adapter.edit_message("D1", sent.message_id, text + "more", metadata=metadata)
    update = client.chat_update.await_args.kwargs
    assert ''.join(b["text"]["text"] for b in update["blocks"]) == text + "more"
    client.chat_stopStream.assert_not_awaited()
    assert _open_streams(adapter)


@pytest.mark.asyncio
async def test_literal_failure_has_no_markdown_fallback():
    adapter, client = _make_adapter()
    client.chat_postMessage = AsyncMock(side_effect=RuntimeError("invalid_blocks"))
    result = await adapter.send("D1", "literal", metadata={"_literal_text": True})
    assert not result.success
    assert client.chat_postMessage.await_count == 1
    assert result.raw_response["delivery_unknown"]


@pytest.mark.asyncio
async def test_literal_chunks_keep_all_receipts_and_block_limits():
    adapter, client = _make_adapter()
    client.chat_postMessage.side_effect = [{"ts": "1"}, RuntimeError("network disconnected")]
    result = await adapter.send("D1", "&" * 50000, metadata={"_literal_text": True})
    assert not result.success
    assert result.raw_response["message_ids"] == ["1"]
    for call in client.chat_postMessage.await_args_list:
        assert len(call.kwargs["text"]) <= adapter.MAX_MESSAGE_LENGTH
        assert all(len(b["text"]["text"]) <= 3000 for b in call.kwargs["blocks"])


@pytest.mark.asyncio
async def test_literal_api_rejection_retires_only_the_deleted_post():
    from types import SimpleNamespace
    from tests.gateway.test_full_progress_topics import make_turn, enqueue, drain

    adapter, client = _make_adapter()
    turn, _ = make_turn(adapter)
    turn._ctx.source.chat_id = "D1"
    turn._ctx._progress_metadata = META
    client.chat_postMessage.side_effect = [{"ts": "1"}, {"ts": "2"}]
    _, first = enqueue(turn, {"first": 1})
    state = await drain(turn, adapter)

    class SlackRejection(Exception):
        response = SimpleNamespace(status_code=200, data={"ok": False, "error": "message_not_found"})

    client.chat_update.side_effect = SlackRejection("Slack API returned status 200")
    _, second = enqueue(turn, {"second": 2})
    await drain(turn, adapter, state)
    assert [call.kwargs["text"] for call in client.chat_postMessage.await_args_list] == [first, second]
    assert client.chat_update.await_count == 1
    assert not state.pending_full_edit


@pytest.mark.asyncio
async def test_literal_transport_timeout_keeps_edit_retryable():
    adapter, client = _make_adapter()
    client.chat_update.side_effect = TimeoutError()
    result = await adapter.edit_message("D1", "1", "update", metadata={**META, "_literal_text": True})
    assert not result.success and result.retryable
