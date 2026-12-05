"""A tapback on a message the agent sent reaches the agent as a reaction event; every other tapback
is acknowledged without a turn."""
from unittest.mock import AsyncMock

import httpx
import pytest

from gateway.config import PlatformConfig


def _make_adapter(monkeypatch, authorized=True):
    monkeypatch.setenv("BLUEBUBBLES_SERVER_URL", "http://localhost:1234")
    monkeypatch.setenv("BLUEBUBBLES_PASSWORD", "secret")
    from plugins.platforms.bluebubbles.adapter import BlueBubblesAdapter

    adapter = BlueBubblesAdapter(PlatformConfig(
        enabled=True, extra={"server_url": "http://localhost:1234", "password": "secret"}))
    adapter.handle_message = AsyncMock()
    adapter.mark_read = AsyncMock(return_value=True)
    adapter.set_authorization_check(lambda *_args, **_kw: authorized)
    return adapter


def _tapback_payload(assoc_type, guid="TAPBACK-1"):
    return {"type": "new-message", "data": {
        "guid": guid, "text": "Liked “hello”", "isFromMe": False,
        "associatedMessageType": assoc_type, "associatedMessageGuid": "p:0/TARGET-GUID",
        "handle": {"address": "+15551230000"}, "chats": [{"guid": "any;-;+15551230000"}]}}


def test_tapback_code_accepts_integers_and_names():
    from plugins.platforms.bluebubbles.adapter import _tapback_code

    assert _tapback_code(2001) == 2001
    assert _tapback_code("like") == 2001
    assert _tapback_code("-love") == 3000
    assert _tapback_code(3005) == 3005
    assert _tapback_code("2006") == 2006
    assert _tapback_code("3001") == 3001
    assert _tapback_code("1000") is None
    assert _tapback_code(None) is None
    assert _tapback_code(0) is None
    assert _tapback_code("sticker") is None
    assert _tapback_code(True) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("assoc_type", [2001, "like"])
async def test_tapback_on_own_message_becomes_reaction_event(monkeypatch, assoc_type):
    adapter = _make_adapter(monkeypatch)
    adapter._api_get = AsyncMock(return_value={"data": {"isFromMe": True, "text": "Ship it?"}})
    payload = _tapback_payload(assoc_type)

    await adapter._dispatch_tapback(payload, payload["data"], 2001)

    adapter._api_get.assert_awaited_once_with("/api/v1/message/TARGET-GUID")
    event = adapter.handle_message.await_args.args[0]
    assert event.text == "reaction:added:\U0001f44d"
    assert event.reply_to_message_id == "TARGET-GUID"
    assert event.reply_to_text == "Ship it?"
    assert event.reply_to_is_own_message is True
    assert event.source.chat_id == "any;-;+15551230000"


@pytest.mark.asyncio
async def test_tapback_on_someone_elses_message_is_ignored(monkeypatch):
    adapter = _make_adapter(monkeypatch)
    adapter._api_get = AsyncMock(return_value={"data": {"isFromMe": False, "text": "hi"}})
    payload = _tapback_payload(2000)

    await adapter._dispatch_tapback(payload, payload["data"], 2000)

    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", [False, None])
async def test_tapback_from_unadmitted_sender_skips_the_lookup(monkeypatch, verdict):
    adapter = _make_adapter(monkeypatch, authorized=verdict)
    adapter._api_get = AsyncMock(return_value={"data": {"isFromMe": True, "text": "Ship it?"}})
    payload = _tapback_payload(2001)

    await adapter._dispatch_tapback(payload, payload["data"], 2001)

    adapter._api_get.assert_not_awaited()
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_duplicate_tapback_record_dispatches_once(monkeypatch):
    adapter = _make_adapter(monkeypatch)
    adapter._api_get = AsyncMock(return_value={"data": {"isFromMe": True, "text": "ok"}})
    payload = _tapback_payload(2003)

    await adapter._dispatch_tapback(payload, payload["data"], 2003)
    await adapter._dispatch_tapback(payload, payload["data"], 2003)

    assert adapter.handle_message.await_count == 1


@pytest.mark.asyncio
async def test_failed_target_lookup_is_ignored(monkeypatch):
    adapter = _make_adapter(monkeypatch)
    adapter._api_get = AsyncMock(side_effect=httpx.ConnectError("down"))
    payload = _tapback_payload(2001)

    await adapter._dispatch_tapback(payload, payload["data"], 2001)

    adapter.handle_message.assert_not_awaited()


class _Request:
    def __init__(self, payload):
        import json
        self.query = {"password": "secret"}
        self.headers = {}
        self._body = json.dumps(payload).encode("utf-8")

    async def read(self):
        return self._body


@pytest.mark.asyncio
@pytest.mark.parametrize("assoc_type", ["-like", 3001, "2006", 2007])
async def test_removed_and_unnamed_tapbacks_start_no_turn(monkeypatch, assoc_type):
    """A removal has nothing to tell the agent, and emoji/sticker tapbacks carry no classic emoji."""
    import asyncio
    adapter = _make_adapter(monkeypatch)
    adapter._api_get = AsyncMock(return_value={"data": {"isFromMe": True, "text": "hello"}})

    response = await adapter._handle_webhook(_Request(_tapback_payload(assoc_type)))
    await asyncio.gather(*adapter._background_tasks)

    assert response.status == 200
    adapter._api_get.assert_not_awaited()
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_webhook_routes_a_named_tapback_on_own_message(monkeypatch):
    import asyncio
    adapter = _make_adapter(monkeypatch)
    adapter._api_get = AsyncMock(return_value={"data": {"isFromMe": True, "text": "hello"}})

    response = await adapter._handle_webhook(_Request(_tapback_payload("emphasize")))
    await asyncio.gather(*adapter._background_tasks)

    assert response.status == 200
    event = adapter.handle_message.await_args.args[0]
    assert event.text == "reaction:added:\u203c\ufe0f"
    assert event.reply_to_message_id == "TARGET-GUID" and event.reply_to_is_own_message
