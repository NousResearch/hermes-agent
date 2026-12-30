"""BlueBubbles group messages keep the sender, policy and reply destination."""
import json

import httpx
import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session_authority import SessionAuthority, initialize_session_authority
from gateway.session_envelope import restore_native
from gateway.session_ingress_context import native_callback
from hermes_constants import get_hermes_home
from tests.gateway.bluebubbles_test_support import _FakeBlueBubblesRequest, _make_adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("per_user", [False, True])
async def test_group_routes_and_reply_targets(tmp_path, monkeypatch, per_user):
    alice, bob = "alice@example.test", "bob@example.test"
    team, other = "any;+;team", "any;+;other"
    monkeypatch.setenv("BLUEBUBBLES_ALLOWED_USERS", f"{alice},{bob}")
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", group_sessions_per_user=True))
    bb = _make_adapter(monkeypatch, require_mention=True, send_read_receipts=False,
                       group_sessions_per_user=per_user)
    bb.gateway_runner = runner
    runner.adapters[Platform.BLUEBUBBLES] = bb
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="groups")
    runner._wire_adapter_handlers(bb)
    replies, keys, sessions = [], [], []

    def transport(request):
        assert request.url.path == "/api/v1/message/text"
        replies.append(json.loads(request.content)["chatGuid"])
        return httpx.Response(200, json={"status": 200, "data": {"guid": "ok"}})

    async def admit(event):
        with native_callback(runner, event, get_hermes_home()):
            receipt = await authority.admit_native(event)
        stored = restore_native(authority.persistence.admissions.get(admission_id=receipt.admission_id).payload)
        sessions.append((receipt.ref.session_id, stored.source.user_id, stored.text))
        keys.append(bb._event_session_key(event))
        assert (await bb.send(stored.source.chat_id, "reply")).success

    async def post(mid, sender, chat, text, kind="new-message"):
        data = {"guid": mid, "handle": {"address": sender}, "text": text,
                "chats": [{"guid": chat, "style": 43 if ";+;" in chat else 45}]}
        response = await bb._handle_webhook(_FakeBlueBubblesRequest({"type": kind, "data": data}))
        assert response.status == 200

    monkeypatch.setattr(bb, "handle_message", admit)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            bb.client = client
            await post("ignore", alice, team, "for the humans")
            await post("one", alice, team, "@Hermes hello", "updated-message")
            await post("one", alice, team, "@Hermes hello")
            await post("two", bob, team, "Hermes follow-up")
            await post("three", alice, other, "Hermes separate")
            await post("four", alice, "iMessage;-;" + alice, "private")
        assert replies == [team, team, other, "iMessage;-;" + alice]
        assert [(sender, text) for _, sender, text in sessions] == [
            (alice, "hello"), (bob, "follow-up"), (alice, "separate"), (alice, "private")]
        ids = [sid for sid, _, _ in sessions]
        assert len(set(ids)) == len(set(keys)) == (4 if per_user else 3)
        assert (ids[0] != ids[1]) == per_user
        assert (keys[0] != keys[1]) == per_user
    finally:
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("sparse", [
    {"chatGuid": "team"},
    {"chats": [{"style": 43, "chatIdentifier": "team"}]},
    {"chats": [{"guid": "team", "[auth-key]": "any;+;team", "style": 43}]},
])
async def test_sparse_group_uses_complete_route_only(monkeypatch, sparse):
    bb = _make_adapter(monkeypatch, require_mention=True, send_read_receipts=False)
    received = []

    async def accept(event):
        event._gateway_accepted = True
        received.append((event.source.chat_id, event.source.user_id, event.text))

    def hydrate(request):
        return httpx.Response(200, json={"data": {"chats": [{"guid": "any;+;team", "style": 43}]}})

    monkeypatch.setattr(bb, "handle_message", accept)
    async with httpx.AsyncClient(transport=httpx.MockTransport(hydrate)) as client:
        bb.client = client
        base = {"text": "Hermes hello", "handle": {"address": "alice@example.test"}}
        for data in (dict(base, guid="one", **sparse),
                     dict(base, guid="mixed", chats=[{"guid": "any;+;team"}, {"guid": "any;-;alice@example.test"}]),
                     dict(base, guid="ambiguous", chats=[{"guid": "any;+;team"}, {"guid": "any;+;other"}]),
                     {"guid": "unsigned", "text": "Hermes hello", "chats": [{"guid": "any;+;team"}]}):
            await bb._handle_webhook(_FakeBlueBubblesRequest({"type": "updated-message", "data": data}))
    assert received == [("any;+;team", "alice@example.test", "hello")]
