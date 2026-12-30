"""Cancelling /mute must leave only unexecuted commands retryable (#30708)."""

import asyncio
import json
from unittest.mock import Mock

import httpx
import pytest

from gateway import chat_mute
from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from tests.gateway.test_bluebubbles_plugin import _FakeBlueBubblesRequest, _make_adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
@pytest.mark.parametrize("cancel_before, expected_writes, expiry, expected_replies", [
    ("command", 1, 1070, 1),
    ("reply", 1, 1060, 0),
    (None, 2, 1070, 2),  # Two distinct GUIDs may legitimately extend the mute.
])
async def test_mute_redelivery(tmp_path, monkeypatch, busy, cancel_before, expected_writes, expiry, expected_replies):
    monkeypatch.setattr(chat_mute, "get_process_hermes_home", lambda: tmp_path)
    writes = Mock(wraps=chat_mute.atomic_json_write)
    monkeypatch.setattr(chat_mute, "atomic_json_write", writes)
    adapter = _make_adapter(monkeypatch, send_read_receipts=False)
    sender = "sender@example.test"
    monkeypatch.setenv("BLUEBUBBLES_ALLOWED_USERS", sender)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter.gateway_runner = runner
    runner.adapters[Platform.BLUEBUBBLES] = adapter
    runner._wire_adapter_handlers(adapter)
    handler = adapter._message_handler
    chat = f"iMessage;-;{sender}"
    if busy:
        # Upstream uses the full GUID, the adapter under test uses the address.
        for chat_id in (sender, chat):
            source = adapter.build_source(chat_id=chat_id, chat_type="dm", user_id=sender)
            adapter._active_sessions[adapter._source_session_key(source)] = asyncio.Event()

    arrived = 1000
    replies = []

    async def command(event):
        event._received_at = arrived
        return await handler(event)

    def transport(request):
        if request.method == "POST" and request.url.path == "/api/v1/message/text":
            replies.append(json.loads(request.content)["chatGuid"])
        return httpx.Response(200, json={"status": 200, "data": {"guid": "reply"}})

    async def deliver(guid):
        request = _FakeBlueBubblesRequest({"type": "new-message", "data": {
            "guid": guid, "text": "/mute 1m", "handle": {"address": sender},
            "chats": [{"guid": chat, "style": 45}],
        }})
        assert (await adapter._handle_webhook(request)).status == 200
        while adapter._background_tasks:
            await asyncio.gather(*adapter._background_tasks)
            await asyncio.sleep(0)

    async def cancel_delivery(*args, **kwargs):
        asyncio.current_task().cancel()
        await asyncio.sleep(0)  # Deliver cancellation at this exact await.

    adapter.set_message_handler(command)
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        adapter.client = client
        if cancel_before:
            with monkeypatch.context() as patch:
                target = "_message_handler" if cancel_before == "command" else "_api_post"
                patch.setattr(adapter, target, cancel_delivery)
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.create_task(deliver("first"))
            assert writes.call_count == (1 if cancel_before == "reply" else 0)
            assert not replies
        else:
            await deliver("first")
        arrived += 10
        await deliver("first" if cancel_before else "second")

    assert writes.call_count == expected_writes
    store = json.loads((tmp_path / ".chat_mutes.json").read_text())
    assert len(store) == 1
    assert next(iter(store.values()))["intervals"][-1][1] == expiry
    assert replies == [chat] * expected_replies
