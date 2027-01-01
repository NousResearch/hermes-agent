"""Concurrent Mattermost POSTs: each request's acknowledgement and thread-fallback decision is its own.

The adapter used to keep the last POST's status/body on the instance, so a second send finishing
while the first one's response was still being read could decide the first one's fallback."""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.mattermost.adapter import MattermostAdapter

_WARNING = "⚠️ Mattermost thread delivery failed; posting final reply in channel.\n\n"


def _adapter():
    adapter = MattermostAdapter(PlatformConfig(extra={"reply_mode": "thread"}))
    adapter._api_get = AsyncMock(return_value={"id": "bad_root", "root_id": ""})
    adapter._session = MagicMock()
    return adapter


def _response(status, *, body=None, text=""):
    response = AsyncMock()
    response.__aenter__.return_value = response
    response.__aexit__.return_value = False
    response.status, response.json.return_value, response.text.return_value = status, body, text
    return response


@pytest.mark.asyncio
async def test_concurrent_post_cannot_overwrite_broken_thread_decision():
    adapter, payloads = _adapter(), []
    body_started, release_body = asyncio.Event(), asyncio.Event()

    async def rejected_body():
        body_started.set()
        await release_body.wait()
        return "api.context.invalid_param.app_error: invalid root_id"

    def post(url, **kwargs):
        payloads.append(kwargs["json"])
        if kwargs["json"].get("root_id") == "bad_root":
            response = _response(400)
            response.text.side_effect = rejected_body
            return response
        if kwargs["json"]["message"] == "Concurrent message":  # finishes while the rejection's body is read
            return _response(201, body={"id": "concurrent"})
        return _response(201, body={"id": "flat_final"})

    adapter._session.post.side_effect = post
    notify = asyncio.create_task(adapter.send(
        "channel_1", "Final answer", reply_to="bad_root", metadata={"notify": True}))
    try:
        await asyncio.wait_for(body_started.wait(), timeout=5)
        concurrent = await asyncio.wait_for(adapter.send("channel_1", "Concurrent message"), timeout=5)
    finally:
        release_body.set()
    result = await asyncio.wait_for(notify, timeout=5)

    assert concurrent.success and concurrent.message_id == "concurrent"
    assert result.success and result.message_id == "flat_final"
    assert [p.get("root_id") for p in payloads] == ["bad_root", None, None]
    assert payloads[2]["message"] == _WARNING + "Final answer"


@pytest.mark.asyncio
async def test_concurrent_rejection_cannot_turn_a_lost_acknowledgement_into_a_retry():
    """The first post's body read is lost after the server accepted it; meanwhile another send is
    rejected. The first stays uncertain: no retry, no plain-text resend."""
    adapter, payloads = _adapter(), []
    adapter._reply_mode = "off"

    async def lost_ack():
        await adapter.send("other-channel", "unrelated request")
        raise TimeoutError()

    def post(url, **kwargs):
        payloads.append(kwargs["json"])
        if kwargs["json"]["channel_id"] == "other-channel":
            return _response(400, text="invalid message")
        response = _response(201)
        response.json.side_effect = lost_ack
        return response

    adapter._session.post.side_effect = post
    result = await adapter._send_with_retry("channel", "accepted content", base_delay=0)

    assert not result.success and result.raw_response["delivery_uncertain"]
    assert [p["channel_id"] for p in payloads] == ["channel", "other-channel"]


@pytest.mark.asyncio
async def test_rejection_whose_body_read_fails_stays_a_definite_rejection():
    adapter = _adapter()
    adapter._reply_mode = "off"
    response = _response(400)
    response.text.side_effect = TimeoutError()
    adapter._session.post.return_value = response

    result = await adapter.send("channel", "rejected content")

    assert not result.success and not result.message_id
    assert not result.raw_response.get("delivery_uncertain")
    assert adapter._session.post.call_count == 1
