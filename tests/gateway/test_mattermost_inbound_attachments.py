"""Inbound Mattermost attachments: fetched only for authorized senders, read under the media cap.

Drives the real adapter against a fake Mattermost REST API on 127.0.0.1 with the real
GatewayRunner authorization callback wired as startup wires it.
"""
import asyncio
import json
import os
from pathlib import Path

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web

from gateway.config import GatewayConfig, Platform, PlatformConfig

OWNER, STRANGER, PEER_BOT = "owner_user", "stranger_user", "peer_bot"


@pytest_asyncio.fixture
async def mattermost(tmp_path, monkeypatch):
    from gateway.pairing import PairingStore
    from gateway.run import GatewayRunner
    from plugins.platforms.mattermost.adapter import MattermostAdapter

    for key in ("GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS", "MATTERMOST_ALLOW_ALL_USERS",
                "MATTERMOST_BOT_USERS", "MATTERMOST_ALLOW_BOTS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MATTERMOST_ALLOWED_USERS", OWNER)
    monkeypatch.setattr("gateway.pairing.PAIRING_DIR", tmp_path / "pairing")

    sizes, hits, user_lookups = {}, [], []
    users = {OWNER: {"id": OWNER}, STRANGER: {"id": STRANGER, "is_bot": False},
             PEER_BOT: {"id": PEER_BOT, "is_bot": True}}

    async def user(request):
        user_id = request.match_info["user_id"]
        user_lookups.append(user_id)
        if user_id not in users:
            raise web.HTTPServiceUnavailable()
        if isinstance(users[user_id], asyncio.Event):
            await users[user_id].wait()
            raise web.HTTPServiceUnavailable()
        if users[user_id] is None:
            return web.Response(text="not JSON", content_type="application/json")
        return web.json_response(users[user_id])

    async def info(request):
        hits.append(request.path)
        return web.json_response({"name": f"{request.match_info['fid']}.pdf", "mime_type": "application/pdf"})

    async def body(request):
        hits.append(request.path)
        resp = web.StreamResponse()  # chunked, so no Content-Length can be rejected up front
        await resp.prepare(request)
        remaining = sizes[request.match_info["fid"]]
        try:
            while remaining > 0:
                await resp.write(b"x" * min(65536, remaining))
                remaining -= 65536
        except (ConnectionResetError, aiohttp.ClientConnectionResetError):
            pass
        return resp

    @web.middleware
    async def record_unrouted(request, handler):
        if request.match_info.http_exception is not None:
            hits.append(request.path)
        return await handler(request)

    app = web.Application(middlewares=[record_unrouted])
    app.router.add_get("/api/v4/users/{user_id}", user)
    app.router.add_get("/api/v4/files/{fid}/info", info)
    app.router.add_get("/api/v4/files/{fid}", body)
    server = web.AppRunner(app)
    await server.setup()
    site = web.TCPSite(server, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="t", extra={"url": f"http://127.0.0.1:{port}"}))
    adapter._bot_user_id = "bot"
    adapter._session = aiohttp.ClientSession()
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.MATTERMOST: adapter.config})
    runner.adapters = {Platform.MATTERMOST: adapter}
    runner.pairing_store = PairingStore()
    adapter.set_authorization_check(runner._make_adapter_auth_check(Platform.MATTERMOST))
    events = []

    async def capture(event):
        events.append(event)
    adapter.handle_message = capture

    async def dm(post_id, user_id, file_sizes, props=None):
        sizes.update(file_sizes)
        post = {"id": post_id, "user_id": user_id, "channel_id": "dm_chan", "message": "see attached",
                "file_ids": list(file_sizes)}
        if props is not None:
            post["props"] = props
        await adapter._handle_ws_event({"event": "posted", "data": {
            "channel_type": "D", "sender_name": "@someone", "post": json.dumps(post)}})
        return events[-1]

    yield dm, hits, user_lookups, users, runner._is_user_authorized, adapter.config
    await adapter._session.close()
    await server.cleanup()


@pytest.mark.asyncio
async def test_attachments_are_fetched_only_for_authorized_senders(mattermost):
    dm, hits, *_ = mattermost

    denied = await dm("p1", STRANGER, {"stranger_doc": 1024})
    assert hits == []
    assert denied.media_urls == []
    assert denied.source.user_id == STRANGER  # still dispatched so the runner can deny/pair

    allowed = await dm("p2", OWNER, {"owner_doc": 1024})
    assert len(allowed.media_urls) == 1
    assert Path(allowed.media_urls[0]).stat().st_size == 1024


@pytest.mark.asyncio
@pytest.mark.parametrize("file_id", ["../users/peer_bot", "%2e%2e/users/peer_bot", "doc?x=1", "doc/..", "..", ""])
async def test_only_a_plain_file_id_reaches_the_server(mattermost, file_id):
    """A file id is one path segment: anything the HTTP client could resolve to another endpoint is
    skipped before a request carries the bot token, and the post's other files still arrive."""
    dm, hits, user_lookups, *_ = mattermost

    event = await dm("p1", OWNER, {file_id: 1024, "owner_doc": 1024})

    assert user_lookups == []
    assert hits == ["/api/v4/files/owner_doc/info", "/api/v4/files/owner_doc"]
    assert len(event.media_urls) == 1


@pytest.mark.asyncio
async def test_bot_admitted_by_allow_bots_keeps_its_attachments(mattermost, monkeypatch):
    monkeypatch.setenv("MATTERMOST_ALLOW_BOTS", "all")
    dm, hits, user_lookups, _, authorized, _ = mattermost
    event = await dm("p4", PEER_BOT, {"bot_doc": 1024})

    assert event.source.is_bot
    assert authorized(event.source)
    assert len(event.media_urls) == 1
    assert hits

    await dm("p5", STRANGER, {})
    cached = await dm("p6", PEER_BOT, {})
    assert cached.source.is_bot
    assert user_lookups == [PEER_BOT, STRANGER]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [None, "all"])
async def test_lookup_is_skipped_when_the_human_verdict_is_enough(mattermost, monkeypatch, mode):
    if mode:
        monkeypatch.setenv("MATTERMOST_ALLOW_BOTS", mode)
    dm, _, user_lookups, _, authorized, _ = mattermost
    owner = await dm("p1", OWNER, {})
    assert authorized(owner.source)
    if mode is None:
        stranger = await dm("p2", STRANGER, {})
        assert not authorized(stranger.source)
    assert user_lookups == []


@pytest.mark.asyncio
async def test_allowlisted_native_bot_keeps_its_identity(mattermost, monkeypatch):
    monkeypatch.setenv("MATTERMOST_ALLOW_BOTS", "all")
    monkeypatch.setenv("MATTERMOST_ALLOWED_USERS", PEER_BOT)
    dm, *_ = mattermost
    event = await dm("p1", PEER_BOT, {}, props={"from_bot": "true"})
    assert event.source.is_bot


@pytest.mark.asyncio
async def test_lookup_times_out_when_the_users_api_does_not_respond(mattermost, monkeypatch):
    monkeypatch.setenv("MATTERMOST_ALLOW_BOTS", "all")
    dm, _, user_lookups, users, authorized, _ = mattermost
    release = users[STRANGER] = asyncio.Event()
    try:
        event = await asyncio.wait_for(dm("p1", STRANGER, {}), timeout=3)
    finally:
        release.set()
    assert not authorized(event.source)
    assert user_lookups == [STRANGER]


@pytest.mark.asyncio
async def test_user_lookup_failure_uses_human_allowlist(mattermost, monkeypatch):
    monkeypatch.setenv("MATTERMOST_ALLOW_BOTS", "all")
    dm, hits, user_lookups, users, authorized, _ = mattermost
    from plugins.platforms.mattermost import adapter

    now = 0.0
    monkeypatch.setattr(adapter, "monotonic", lambda: now)
    del users[PEER_BOT]
    unknown = await dm("p4", PEER_BOT, {"unknown_doc": 1024})
    assert not unknown.source.is_bot
    assert not authorized(unknown.source)
    assert hits == []

    users[PEER_BOT] = {"id": PEER_BOT, "is_bot": True}
    skipped = await dm("p5", PEER_BOT, {})
    assert not skipped.source.is_bot
    assert not authorized(skipped.source)
    assert user_lookups == [PEER_BOT]

    now = 15.0
    recovered = await dm("p6", PEER_BOT, {})
    assert recovered.source.is_bot
    assert user_lookups == [PEER_BOT, PEER_BOT]

    now = 120.0
    del users[PEER_BOT]
    expired = await dm("p7", PEER_BOT, {})
    assert not expired.source.is_bot
    assert not authorized(expired.source)
    assert user_lookups == [PEER_BOT, PEER_BOT, PEER_BOT]

    now = 135.0
    users[PEER_BOT] = None
    invalid = await dm("p8", PEER_BOT, {})
    assert user_lookups == [PEER_BOT] * 4
    assert not invalid.source.is_bot
    assert not authorized(invalid.source)


@pytest.mark.asyncio
@pytest.mark.parametrize("account", [{"id": STRANGER, "is_bot": False},
                                     {"id": STRANGER, "is_bot": "true"},
                                     {"id": PEER_BOT, "is_bot": True}])
async def test_user_lookup_requires_matching_bot_account(mattermost, monkeypatch, account):
    monkeypatch.setenv("MATTERMOST_ALLOW_BOTS", "all")
    dm, hits, _, users, authorized, _ = mattermost
    users[STRANGER] = account
    event = await dm("p4", STRANGER, {"doc": 1024})

    assert not event.source.is_bot
    assert not authorized(event.source)
    assert event.media_urls == []
    assert hits == []


@pytest.mark.asyncio
@pytest.mark.parametrize("from_bot", ["true", True])
async def test_post_props_do_not_make_a_human_account_a_bot(mattermost, monkeypatch, from_bot):
    monkeypatch.setenv("MATTERMOST_ALLOW_BOTS", "all")
    dm, hits, user_lookups, _, authorized, _ = mattermost
    event = await dm("p4", STRANGER, {"doc": 1024}, props={"from_bot": from_bot})

    assert not event.source.is_bot
    assert not authorized(event.source)
    assert event.media_urls == []
    assert hits == []
    assert user_lookups == [STRANGER]


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["env", "yaml"])
async def test_explicit_peer_bot_keeps_its_attachments(mattermost, monkeypatch, setting):
    monkeypatch.setenv("MATTERMOST_ALLOW_BOTS", "all")
    dm, _, user_lookups, users, authorized, config = mattermost
    del users[PEER_BOT]
    if setting == "env":
        monkeypatch.setenv("MATTERMOST_BOT_USERS", PEER_BOT)
    else:
        config.extra["bot_users"] = [PEER_BOT]

    event = await dm("p4", PEER_BOT, {"bot_doc": 1024})
    assert event.source.is_bot
    assert authorized(event.source)
    assert len(event.media_urls) == 1
    assert user_lookups == []


@pytest.mark.asyncio
async def test_attachment_body_is_read_under_inbound_media_cap(mattermost):
    from gateway.platforms.base import get_document_cache_dir, get_inbound_media_max_bytes

    Path(os.environ["HERMES_HOME"], "config.yaml").write_text("gateway:\n  max_inbound_media_bytes: 1048576\n")
    cap = get_inbound_media_max_bytes()
    assert cap == 1048576
    dm, *_ = mattermost

    event = await dm("p3", OWNER, {"huge_doc": 4 * cap})

    assert event.media_urls == []
    assert all(p.stat().st_size <= cap for p in get_document_cache_dir().iterdir())
