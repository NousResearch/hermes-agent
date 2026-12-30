"""Known attachments must recover without requiring another provider webhook (#30989/#127423)."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from tests.gateway.bluebubbles_test_support import Request, adapter, settle


@pytest.mark.asyncio
async def test_caption_and_known_image_recover_without_another_webhook(monkeypatch):
    instance = adapter()
    delivered = []
    attempts = 0
    ready = False

    async def prepare():
        nonlocal ready
        ready = True

    def authorized(*args, **kwargs):
        return ready

    authorized.prepare = prepare
    instance.set_authorization_check(authorized)

    async def download(*_):
        nonlocal attempts
        attempts += 1
        return "/tmp/synthetic-image.jpg" if attempts >= 4 else None

    async def accept(event):
        event._gateway_accepted = True
        delivered.append(event)

    async def wait(_delay):
        nonlocal ready
        ready = False  # A policy refresh between attempts must settle before the retry.

    monkeypatch.setattr(instance, "_download_attachment", download)
    monkeypatch.setattr(instance, "handle_message", accept)
    monkeypatch.setattr(instance, "_wait_for_attachment_retry", wait, raising=False)
    result = await instance._handle_webhook(Request(attachments=[{"guid": "image", "mimeType": "image/jpeg"}]))
    await settle(instance)
    assert [(e.text, e.media_urls) for e in delivered] == [("caption", ["/tmp/synthetic-image.jpg"])]
    assert result.status == 200


@pytest.mark.asyncio
async def test_timeout_delivers_caption_and_notice_once_and_late_webhook_only_media(monkeypatch):
    from types import SimpleNamespace
    from plugins.platforms.bluebubbles import inbound

    instance = adapter()
    delivered = []
    now = [0.0]
    ready = [False]
    monkeypatch.setattr(inbound, "time", SimpleNamespace(monotonic=lambda: now[0]))

    async def wait(delay):
        now[0] += 100.0  # Advance a virtual clock; exercise the five-minute deadline without wall-clock waits.

    async def download(*_):
        return "/tmp/synthetic-image.jpg" if ready[0] else None

    async def accept(event):
        event._gateway_accepted = True
        delivered.append(event)

    monkeypatch.setattr(instance, "_wait_for_attachment_retry", wait)
    monkeypatch.setattr(instance, "_download_attachment", download)
    monkeypatch.setattr(instance, "handle_message", accept)
    request = Request(attachments=[{"guid": "image", "mimeType": "image/jpeg"}])
    assert (await instance._handle_webhook(request)).status == 200
    await settle(instance)
    assert len(delivered) == 1
    assert delivered[0].text.startswith("caption\n\n")
    assert "could not be retrieved" in delivered[0].text
    assert delivered[0].media_urls == []
    ready[0] = True
    assert (await instance._handle_webhook(request)).status == 200
    assert delivered[1].text == "(attachment)"
    assert delivered[1].media_urls == ["/tmp/synthetic-image.jpg"]
    await instance._handle_webhook(request)
    assert len(delivered) == 2


@pytest.mark.asyncio
async def test_pending_image_does_not_block_another_message_and_survives_replacement(monkeypatch):
    import asyncio
    from tests.gateway.bluebubbles_test_support import _FakeBlueBubblesRequest

    old = adapter()
    waiting = asyncio.Event()
    release = asyncio.Event()
    delivered = []

    async def wait(_delay):
        waiting.set()
        await release.wait()

    async def accept(event):
        event._gateway_accepted = True
        delivered.append(event)

    monkeypatch.setattr(old, "_wait_for_attachment_retry", wait)
    monkeypatch.setattr(old, "_download_attachment", AsyncMock(return_value=None))
    monkeypatch.setattr(old, "handle_message", accept)
    await old._handle_webhook(Request(attachments=[{"guid": "image", "mimeType": "image/jpeg"}]))
    await waiting.wait()
    assert old.holds_unadmitted_input()
    await old._handle_webhook(_FakeBlueBubblesRequest({"type": "new-message", "data": {
        "guid": "distinct", "text": "another message", "handle": {"address": "sender@example.test"},
        "chats": [{"guid": "iMessage;-;sender@example.test", "style": 45}],
    }}, password="synthetic-secret"))
    assert [e.text for e in delivered] == ["another message"]
    await old.disconnect()
    replacement = adapter()
    replacement._dedup = old._dedup
    monkeypatch.setattr(replacement, "_download_attachment", AsyncMock(return_value="/tmp/synthetic.jpg"))
    monkeypatch.setattr(replacement, "handle_message", accept)
    monkeypatch.setattr(replacement, "_wait_for_attachment_retry", AsyncMock())
    replacement.adopt_held_inbound(old)
    await settle(replacement)
    assert not replacement.holds_unadmitted_input()
    assert [(e.text, e.media_urls) for e in delivered] == [
        ("another message", []), ("caption", ["/tmp/synthetic.jpg"])]


@pytest.mark.asyncio
async def test_known_image_http_500_for_69_seconds_then_real_cache_write(monkeypatch):
    import base64
    from pathlib import Path
    from types import SimpleNamespace
    import httpx
    from plugins.platforms.bluebubbles import inbound

    instance = adapter()
    now = [0.0]
    delivered = []
    png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jR7kAAAAASUVORK5CYII=")
    monkeypatch.setattr(inbound, "time", SimpleNamespace(monotonic=lambda: now[0]))
    attachment = {"guid": "image", "mimeType": "image/png"}

    async def wait(delay):
        now[0] += delay

    def transport(request):
        if "/attachment/" in request.url.path:
            return httpx.Response(500) if now[0] < 69 else httpx.Response(200, content=png)
        return httpx.Response(200, json={"data": {"attachments": [attachment],
            "chats": [{"guid": "iMessage;-;sender@example.test", "style": 45}]}})

    async def accept(event):
        event._gateway_accepted = True
        delivered.append(event)

    monkeypatch.setattr(instance, "_wait_for_attachment_retry", wait)
    monkeypatch.setattr(instance, "handle_message", accept)
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        instance.client = client
        assert (await instance._handle_webhook(Request(attachments=[attachment]))).status == 200
        assert delivered == []
        await settle(instance)
    assert len(delivered) == 1
    assert delivered[0].text == "caption"
    assert Path(delivered[0].media_urls[0]).read_bytes() == png
    assert now[0] >= 69

@pytest.mark.asyncio
async def test_caption_arriving_during_download_is_delivered_once(monkeypatch):
    instance = adapter()
    entered, release = asyncio.Event(), asyncio.Event()
    delivered = []

    async def download(*args):
        entered.set()
        await release.wait()
        return "/tmp/ready.txt"

    async def accept(event):
        event._gateway_accepted = True
        delivered.append((event.text, event.media_urls))

    monkeypatch.setattr(instance, "_download_attachment", download)
    monkeypatch.setattr(instance, "handle_message", accept)
    files = [{"guid": "ready", "mimeType": "text/plain"}]
    first = asyncio.create_task(instance._handle_webhook(Request(text="", attachments=files)))
    await asyncio.wait_for(entered.wait(), 5)
    update = asyncio.create_task(instance._handle_webhook(Request(event="updated-message", attachments=files)))
    await asyncio.sleep(0)
    release.set()
    assert [res.status for res in await asyncio.gather(first, update)] == [200, 200]
    assert delivered == [("caption", ["/tmp/ready.txt"])]


@pytest.mark.asyncio
async def test_partial_late_batch_delivers_ready_sibling_at_deadline(monkeypatch):
    from types import SimpleNamespace
    from plugins.platforms.bluebubbles import inbound

    instance = adapter()
    now = [0.0]
    delivered = []
    monkeypatch.setattr(inbound, "time", SimpleNamespace(monotonic=lambda: now[0]))

    async def wait(delay):
        now[0] += 100

    async def accept(event):
        event._gateway_accepted = True
        delivered.append((event.text, event.media_urls))

    monkeypatch.setattr(instance, "_wait_for_attachment_retry", wait)
    monkeypatch.setattr(instance, "_download_attachment", AsyncMock(return_value="/tmp/ready.txt"))
    monkeypatch.setattr(instance, "handle_message", accept)
    await instance._handle_webhook(Request())
    files = [{"guid": "ready"}, {"guid": "pending", "transferState": 1}]
    await instance._handle_webhook(Request(event="updated-message", attachments=files))
    await settle(instance)
    assert now[0] == 300 and len(delivered) == 2
    assert delivered[0] == ("caption", [])
    assert "caption" not in delivered[1][0] and "could not be retrieved" in delivered[1][0]
    assert delivered[1][1] == ["/tmp/ready.txt"]
    files[1]["transferState"] = 5
    monkeypatch.setattr(instance, "_download_attachment", AsyncMock(return_value="/tmp/late.txt"))
    await instance._handle_webhook(Request(event="updated-message", attachments=files))
    assert delivered[2:] == [("(attachment)", ["/tmp/late.txt"])]


@pytest.mark.asyncio
async def test_missing_message_id_cannot_start_an_orphan_retry():
    instance = adapter()
    req = Request(attachments=[{"guid": "pending", "transferState": 1}])
    body = json.loads(req.body)
    del body["data"]["guid"]
    req.body = json.dumps(body).encode()
    try:
        assert (await instance._handle_webhook(req)).status == 400
        assert not instance.holds_unadmitted_input()
    finally:
        await instance.disconnect()
