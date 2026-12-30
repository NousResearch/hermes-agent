"""BlueBubbles admission identity across DM aliases, late media, and restarts."""
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session_authority import SessionAuthority, initialize_session_authority
from gateway.session_ingress_context import native_callback
from gateway.session_envelope import restore_native
from hermes_constants import get_hermes_home
from gateway.platforms import helpers
from plugins.platforms.bluebubbles import inbound
from tests.gateway.bluebubbles_test_support import Request, _FakeBlueBubblesRequest, adapter


@pytest.mark.asyncio
async def test_same_message_late_media_has_distinct_durable_admissions(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEBUBBLES_ALLOWED_USERS", "sender@example.test")
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    instance = adapter()
    instance.gateway_runner = runner
    runner.adapters[Platform.BLUEBUBBLES] = instance
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="bluebubbles-media")
    runner._wire_adapter_handlers(instance)
    events, downloads = [], []

    async def admit(event):
        with native_callback(runner, event, get_hermes_home()):
            await authority.admit_native(event)
        events.append(event)

    async def download(guid, metadata):
        downloads.append(guid)
        path = tmp_path / (guid + ".txt")
        path.write_text("synthetic attachment " + guid)
        return str(path)

    monkeypatch.setattr(instance, "handle_message", admit)
    monkeypatch.setattr(instance, "_download_attachment", download)
    try:
        assert (await instance._handle_webhook(Request())).status == 200
        for guid in ("first-file", "second-file"):
            request = Request(event="updated-message", attachments=[{
                "guid": guid, "mimeType": "text/plain"}])
            assert (await instance._handle_webhook(request)).status == 200
            assert (await instance._handle_webhook(request)).status == 200
        rows = [row for sid in authority.sessions for row in authority.persistence.admissions.list(
            session_id=sid, pending_only=False)]
        assert len(rows) == 3
        assert len({row.request_id for row in rows}) == 3
        assert [event.message_id for event in events] == ["same-message"] * 3
        assert [event.text for event in events] == ["caption", "(attachment)", "(attachment)"]
        assert downloads == ["first-file", "second-file"]
        retained = [restore_native(row.payload).media_urls or [] for row in rows]
        assert [len(media) for media in retained] == [0, 1, 1]
        assert [Path(media[0]).read_text() for media in retained[1:]] == [
            "synthetic attachment first-file", "synthetic attachment second-file"]
    finally:
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("replay_first", [False, True])
async def test_read_receipt_and_content_replay_after_gateway_restart(tmp_path, monkeypatch, replay_first):
    monkeypatch.setenv("BLUEBUBBLES_ALLOWED_USERS", "sender@example.test")
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    dispatches = []

    async def start(instance_id, persistence=None):
        instance = adapter()
        instance.gateway_runner = runner
        runner.adapters[Platform.BLUEBUBBLES] = instance
        authority = await initialize_session_authority(
            runner, profile_id="default", instance_id=instance_id, persistence=persistence)
        runner._wire_adapter_handlers(instance)

        async def admit(event):
            dispatches.append(event)
            with native_callback(runner, event, get_hermes_home()):
                await authority.admit_native(event)

        monkeypatch.setattr(instance, "handle_message", admit)
        return instance, authority

    original, authority = await start("original")
    persistence = authority.persistence
    try:
        assert (await original._handle_webhook(Request())).status == 200
        session_id, = authority.sessions
        assert len(dispatches) == 1
        await original.disconnect()

        restarted, replacement = await start("restarted", persistence)
        assert replacement.epoch > authority.epoch
        metadata = {"guid": "same-message", "chatIdentifier": "sender@example.test",
                    "handle": {"address": "sender@example.test"}, "dateRead": 1730000001000}
        lookups = []

        def hydrate(request):
            lookups.append(request.url.path)
            return httpx.Response(200, json={"data": {"chats": [{
                "guid": "any;-;sender@example.test", "style": 45,
            }]}})

        downloads = []

        async def download(guid, metadata):
            downloads.append(guid)
            path = tmp_path / (guid + ".txt")
            path.write_text("fixture")
            return str(path)

        def update(*guids):
            return Request(event="updated-message", attachments=[
                {"guid": guid, "mimeType": "text/plain"} for guid in guids])

        async with httpx.AsyncClient(transport=httpx.MockTransport(hydrate)) as client:
            restarted.client = client
            monkeypatch.setattr(restarted, "_download_attachment", download)
            if replay_first:
                receipt = _FakeBlueBubblesRequest({"type": "updated-message", "data": metadata},
                                                 password="synthetic-secret")
                assert (await restarted._handle_webhook(receipt)).status == 200
                assert len(dispatches) == 1 and lookups == []
                replay = _FakeBlueBubblesRequest({"type": "updated-message",
                                                 "data": {**metadata, "text": "caption"}},
                                                password="synthetic-secret")
                assert (await restarted._handle_webhook(replay)).status == 200
                assert lookups == ["/api/v1/message/same-message"]
            for _ in range(2):
                assert (await restarted._handle_webhook(update("late-one"))).status == 200
            rows = persistence.admissions.list(session_id=session_id, pending_only=False)
            assert [restore_native(row.payload).text for row in rows] == ["caption", "(attachment)"]
            assert [len(restore_native(row.payload).media_urls) for row in rows] == [0, 1]

            # A further restart and a cumulative update must not fetch or admit a file twice.
            await restarted.disconnect()
            again, _ = await start("again", persistence)
            monkeypatch.setattr(again, "_download_attachment", download)
            assert (await again._handle_webhook(update("late-one", "late-two"))).status == 200
            assert downloads == ["late-one", "late-two"]
            rows = persistence.admissions.list(session_id=session_id, pending_only=False)
            assert [len(restore_native(row.payload).media_urls) for row in rows] == [0, 1, 1]
            assert [restore_native(row.payload).text for row in rows] == ["caption", "(attachment)", "(attachment)"]
    finally:
        persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("sparse_first", [False, True])
async def test_dm_aliases_share_a_session_but_distinct_guids_survive(tmp_path, monkeypatch, sparse_first):
    """#30708: a nested GUID and a sender-only echo can arrive in either order."""
    now = 1000.0
    monkeypatch.setattr(inbound, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(helpers, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    sender = "sender@example.test"
    monkeypatch.setenv("BLUEBUBBLES_ALLOWED_USERS", sender)
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    instance = adapter()
    instance.gateway_runner = runner
    runner.adapters[Platform.BLUEBUBBLES] = instance
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="bluebubbles-dm")
    runner._wire_adapter_handlers(instance)
    admitted = []

    async def admit(event):
        with native_callback(runner, event, get_hermes_home()):
            await authority.admit_native(event)
        admitted.append((event.source.chat_id, event.message_id))

    async def deliver(guid, sparse, kind):
        data = {"guid": guid, "text": "same text", "handle": {"address": sender}}
        if not sparse:
            data["chats"] = [{"guid": f"any;-;{sender}", "style": 45}]
        request = _FakeBlueBubblesRequest({"type": kind, "data": data}, password="synthetic-secret")
        assert (await instance._handle_webhook(request)).status == 200

    def hydrate(request):
        return httpx.Response(200, json={"data": {"chats": [{"guid": f"iMessage;-;{sender}", "style": 45}]}})

    monkeypatch.setattr(instance, "handle_message", admit)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(hydrate)) as client:
            instance.client = client
            await deliver("first", sparse_first, "updated-message" if sparse_first else "new-message")
            now += 5 * 3600  # Mac unlock, after the short-lived rich record has expired.
            await deliver("first", not sparse_first, "new-message" if sparse_first else "updated-message")
            await deliver("second", not sparse_first, "new-message")
        assert admitted == [(sender, "first"), (sender, "second")]
        session_id, = authority.sessions
        rows = authority.persistence.admissions.list(session_id=session_id, pending_only=False)
        assert len(rows) == len({row.request_id for row in rows}) == 2
    finally:
        authority.persistence.close()
