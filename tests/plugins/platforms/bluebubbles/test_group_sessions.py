"""BlueBubbles group messages keep the sender, policy and reply destination."""
import asyncio
import json
from unittest.mock import AsyncMock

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


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["sender", "destination", "allowlist", "mention"])
async def test_group_update_during_download_cannot_change_author_or_destination(monkeypatch, change):
    bb = _make_adapter(monkeypatch, require_mention=True, send_read_receipts=False)
    entered, release = asyncio.Event(), asyncio.Event()
    allowed = True
    bb.set_authorization_check(lambda *_: allowed)
    data = {"guid": "one", "handle": {"address": "alice@example.test"}, "text": "Hermes hello",
            "chats": [{"guid": "any;+;team", "style": 43}], "attachments": [{"guid": "photo"}]}

    async def download(*args):
        entered.set()
        await release.wait()
        return "/tmp/synthetic.jpg"

    monkeypatch.setattr(bb, "_download_attachment", download)
    monkeypatch.setattr(bb, "handle_message", AsyncMock())
    original = _FakeBlueBubblesRequest({"type": "new-message", "data": data})
    first = asyncio.create_task(bb._handle_webhook(original))
    await asyncio.wait_for(entered.wait(), 5)
    allowed = change != "allowlist"
    if change == "sender":
        data["handle"] = {"address": "bob@example.test"}
    elif change == "destination":
        data["chats"] = [{"guid": "any;+;other", "style": 43}]
    elif change == "mention":
        data["text"] = "for humans"
    echo = _FakeBlueBubblesRequest({"type": "updated-message", "data": data})
    second = asyncio.create_task(bb._handle_webhook(echo))
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(first, second)
    # A denied sender can still reach the pairing path, without the attachment.
    assert all(not call.args[0].media_urls for call in bb.handle_message.await_args_list)
    assert not bb.holds_unadmitted_input()


@pytest.mark.asyncio
async def test_group_attachment_recovery_is_scoped_to_sender_and_chat(tmp_path, monkeypatch):
    alice, bob = "alice@example.test", "bob@example.test"
    group, other = "any;+;team", "any;+;other"
    monkeypatch.setenv("BLUEBUBBLES_ALLOWED_USERS", f"{alice},{bob}")
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="group-files")
    seen = []

    async def download(guid, metadata):
        path = tmp_path / (guid + ".txt")
        path.write_text(guid)
        return str(path)

    async def admit(event):
        with native_callback(runner, event, get_hermes_home()):
            await authority.admit_native(event)
        seen.append((event.source.user_id, event.source.chat_id, event.text, event._provider_attachment_ids))

    async def cold_delivery(sender, chat, *files):
        bb = _make_adapter(monkeypatch, require_mention=True, send_read_receipts=False,
                           group_sessions_per_user=False)
        bb.gateway_runner = runner
        runner.adapters[Platform.BLUEBUBBLES] = bb
        runner._wire_adapter_handlers(bb)
        monkeypatch.setattr(bb, "_download_attachment", download)
        monkeypatch.setattr(bb, "handle_message", admit)
        data = {"guid": "same-message", "text": "Hermes file", "handle": {"address": sender},
                "chats": [{"guid": chat, "style": 43}],
                "attachments": [{"guid": guid, "mimeType": "text/plain"} for guid in files]}
        request = _FakeBlueBubblesRequest({"type": "updated-message", "data": data})
        assert (await bb._handle_webhook(request)).status == 200

    try:
        await cold_delivery(alice, group, "original")
        await cold_delivery(alice, group, "original", "late")
        await cold_delivery(alice, group, "late", "original")
        await cold_delivery(bob, group, "original")
        await cold_delivery(alice, other, "original")
        assert seen == [
            (alice, group, "file", ("original",)),
            (alice, group, "(attachment)", ("late",)),
            (bob, group, "file", ("original",)),
            (alice, other, "file", ("original",)),
        ]
    finally:
        authority.persistence.close()
