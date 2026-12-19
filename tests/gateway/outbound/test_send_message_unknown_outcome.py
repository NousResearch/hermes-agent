"""send_message to Slack through the live adapter: a lost acknowledgment is an UNKNOWN outcome,
not a failure, and is never re-sent automatically. A definite Slack refusal stays a failure."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("slack_sdk")
from slack_sdk.errors import SlackApiError

from gateway.config import Platform, PlatformConfig
from gateway.outbound.send import send_message_tool
from gateway.platforms._shared import PARTIAL, UNCERTAIN, delivery_state
from plugins.platforms.slack.adapter import SlackAdapter


def _run_async_immediately(coro):
    import asyncio
    return asyncio.run(coro)


def _live_slack(post_effect):
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake", extra={}))
    adapter._app = MagicMock()
    client = AsyncMock()
    client.chat_postMessage = AsyncMock(side_effect=post_effect)
    adapter._get_client = MagicMock(return_value=client)
    adapter.stop_typing = AsyncMock()
    adapter._running = True
    return adapter, client


def _send(adapter, message="deploy done"):
    slack_cfg = SimpleNamespace(enabled=True, token="xoxb-fake", extra={})
    config = SimpleNamespace(platforms={Platform.SLACK: slack_cfg}, get_home_channel=lambda _p: None)
    runner = SimpleNamespace(adapters={Platform.SLACK: adapter})
    with patch("gateway.config.load_gateway_config", return_value=config), \
         patch("tools.context.is_interrupted", return_value=False), \
         patch("gateway.run._gateway_runner_ref", return_value=runner), \
         patch("gateway.outbound.send.run_async", side_effect=_run_async_immediately), \
         patch("gateway.mirror.mirror_to_session", return_value=True) as mirror:
        result = json.loads(send_message_tool(
            {"action": "send", "target": "slack:C0123456789", "message": message}))
    return result, mirror


def test_lost_ack_reports_unknown_outcome_and_is_not_resent():
    # aiohttp's total timeout after the request was written: no Slack answer, empty message.
    adapter, client = _live_slack(TimeoutError())
    result, mirror = _send(adapter)

    assert client.chat_postMessage.await_count == 1  # no automatic resend
    assert not result.get("success")
    assert result["delivery"] == UNCERTAIN
    assert delivery_state(result) == UNCERTAIN
    assert "retryable" not in result
    assert "unconfirmed" in result["error"] and "do not resend" in result["error"]
    assert "failed" not in result["error"]
    mirror.assert_not_called()


def test_definite_refusal_stays_a_failure():
    refusal = SlackApiError("channel_not_found", {"ok": False, "error": "channel_not_found"})
    adapter, client = _live_slack(refusal)
    result, _ = _send(adapter)

    assert client.chat_postMessage.await_count == 1
    assert not result.get("success")
    assert result["error"].startswith("Adapter send failed:")
    assert "channel_not_found" in result["error"]
    assert "delivery" not in result


def test_adapter_lost_ack_is_never_retryable():
    import asyncio
    adapter, _ = _live_slack(TimeoutError())
    sent = asyncio.run(adapter.send(chat_id="C0123456789", content="deploy done"))
    assert sent.success is False and sent.retryable is False
    assert sent.raw_response == {"ambiguous": True}


def test_connection_never_opened_is_not_marked_ambiguous():
    import asyncio
    from aiohttp import ClientConnectorError
    from aiohttp.client_reqrep import ConnectionKey
    key = ConnectionKey(host="slack.com", port=443, is_ssl=True, ssl=True, proxy=None,
                        proxy_auth=None, proxy_headers_hash=None)
    adapter, _ = _live_slack(ClientConnectorError(key, OSError(111, "Connection refused")))
    sent = asyncio.run(adapter.send(chat_id="C0123456789", content="deploy done"))
    assert sent.success is False
    assert not (isinstance(sent.raw_response, dict) and sent.raw_response.get("ambiguous"))


# A message longer than Slack's 39,000-char cap is split by send_message into two posts.
_LONG = ("word " * 9000).strip()


def _expected_chunks():
    from gateway.platforms.base import BasePlatformAdapter
    chunks = BasePlatformAdapter.truncate_message(_LONG, SlackAdapter.MAX_MESSAGE_LENGTH)
    assert len(chunks) == 2
    return chunks


def _posted_texts(client):
    return [(c.kwargs["channel"], c.kwargs["text"]) for c in client.chat_postMessage.await_args_list]


def test_chunked_lost_ack_keeps_confirmed_head_and_marks_tail_uncertain():
    chunks = _expected_chunks()
    adapter, client = _live_slack([{"ok": True, "ts": "111.0001"}, TimeoutError()])
    result, mirror = _send(adapter, _LONG)

    # Exactly the two chunks, once each, in order: no automatic resend of either.
    assert _posted_texts(client) == [("C0123456789", chunks[0]), ("C0123456789", chunks[1])]
    # Neither whole-message success nor whole-message failure.
    assert "success" not in result and "partial_success" not in result
    assert "failed" not in result["error"]
    assert "retryable" not in result
    # Confirmed head, by the shared DeliveryOutcome convention.
    assert result["delivery"] == PARTIAL
    assert result["delivered_message_ids"] == ["111.0001"]
    # The unconfirmed tail, named the way send_message already names unconfirmed media.
    assert result["delivery_unconfirmed"].startswith("Delivery of chunk 2 of 2 is unconfirmed.")
    assert "do not resend" in result["delivery_unconfirmed"]
    mirror.assert_not_called()


def test_chunked_definite_refusal_control():
    chunks = _expected_chunks()
    refusal = SlackApiError("msg_too_long", {"ok": False, "error": "msg_too_long"})
    adapter, client = _live_slack([{"ok": True, "ts": "111.0001"}, refusal])
    result, _ = _send(adapter, _LONG)

    assert _posted_texts(client) == [("C0123456789", chunks[0]), ("C0123456789", chunks[1])]
    assert "success" not in result
    assert result["error"].startswith("Adapter send failed:") and "msg_too_long" in result["error"]
    assert result["delivery"] == PARTIAL
    assert result["delivered_message_ids"] == ["111.0001"]
    assert "delivery_unconfirmed" not in result
