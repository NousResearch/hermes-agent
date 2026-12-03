"""Signed webhook and native Discord ingress share an actual durable conversation."""
import asyncio
import base64
import hashlib
import hmac
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread as ServerThread
from types import SimpleNamespace as NS

import aiohttp
import pytest

from tests.gateway.fixtures.shared_authority_peer import ModelPeer
from tests.waiting import async_wait_until

SECRET_SENTINEL = "sk-proj-AbCdEf1234567890GhIjKl"
DIRECTIVE_SENTINEL = "MEDIA:/fixture/never-read.pdf"


@pytest.mark.parametrize(("route", "zone", "seconds", "expected"), [
    ("fixture", "Asia/Kathmandu", 1767225601, "fixture · 01/01 05:45:01 +0545"),
    ("fixture", "Asia/Kathmandu", 1767225602, "fixture · 01/01 05:45:02 +0545"),
    ("fixture", "", 1, "fixture · 01/01 00:00:01 UTC"),
    ("x" * 64, "Invalid/Zone", 1, "x" * 64 + " · 01/01 00:00:01 UTC"),
    ("x" * 65, "", 1, "Webhook run · 01/01 00:00:01 UTC"),
    ("@unsafe", "", 1, "Webhook run · 01/01 00:00:01 UTC"),
    (SECRET_SENTINEL, "", 1, "Webhook run · 01/01 00:00:01 UTC"),
    ("fixture", "", None, "fixture"),
    ("fixture", "", "1", "fixture"),
    ("fixture", "", 10**30, "fixture"),
    ("@unsafe", "", True, "Webhook run"),
])
def test_webhook_handoff_title(route, zone, seconds, expected, monkeypatch):
    from gateway.webhook_handoff import _display_route_name, _thread_title

    monkeypatch.setenv("HERMES_TIMEZONE", zone)
    title = _thread_title(_display_route_name(f"webhook:{route}:delivery"), seconds)
    assert title == expected
    assert len(title) <= 100


class Model(ModelPeer):
    def do_POST(self):
        if self.server.reject:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"fixture failure","type":"invalid_request_error"}}')
            return
        if self.server.egress_fixture or self.server.silence_marker:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append(request)
            reply = f"Fixture answer {SECRET_SENTINEL}\n{DIRECTIVE_SENTINEL} [[as_document]]"
            reply += "\n" + "a" * 2100
            if self.server.silence_marker:
                reply = "[SILENT]"
            base = {"id": "fixture", "model": "local-wire-stub", "created": 1}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if request.get("stream") else "application/json")
            self.end_headers()
            if request.get("stream"):
                for delta, finish in [({"role": "assistant", "content": reply}, None), ({}, "stop")]:
                    chunk = {**base, "object": "chat.completion.chunk", "choices": [
                        {"index": 0, "delta": delta, "finish_reason": finish}]}
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.wfile.write(json.dumps({
                    **base, "object": "chat.completion", "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }).encode())
            return
        super().do_POST()


class DiscordThread:
    id = 789
    type = NS(value=11)

    def __init__(self, parent):
        self.parent = parent
        self.parent_id = parent.id
        self.guild = parent.guild
        self.owner_id = parent.guild.me.id
        self.sent = []
        if parent.mode == "private_thread":
            self.type = NS(value=12)
        if parent.mode == "wrong_thread_parent":
            self.parent_id = 999
        if parent.mode == "wrong_thread_guild":
            self.guild = NS(id=999)

    async def send(self, *, content, **kwargs):
        self.sent.append(content)
        return NS(id=1000 + len(self.sent))

    async def trigger_typing(self):
        pass


class DiscordParent:
    id = 456
    name = "fixture-home"
    type = NS(value=0)

    def __init__(self, guild):
        self.guild = guild
        self.writes = []
        self.thread = None

    def permissions_for(self, member):
        assert member.id in {42, 88}
        return NS(view_channel=self.mode != "invalid_parent",
                  send_messages=self.mode != "no_parent_send",
                  create_public_threads=member.id == 42 and self.mode != "no_public_create",
                  create_private_threads=self.mode == "no_public_create", manage_threads=False,
                  send_messages_in_threads=self.mode != ("no_bot_send" if member.id == 42 else "no_reply"),
                  read_message_history=member.id == 42 or self.mode != "no_history")


@pytest.fixture
def model(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    server.requests, server.metadata_requests = [], []
    server.blocked, server.release = Event(), Event()
    server.reject = server.egress_fixture = server.silence_marker = False
    worker = ServerThread(target=server.serve_forever, daemon=True)
    worker.start()
    from hermes_constants import get_hermes_home
    url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "local-model-fixture")
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "88")
    (get_hermes_home() / "config.yaml").write_text(
        f"model:\n  default: local-wire-stub\n  provider: custom\n  base_url: {url}\n"
        "security:\n  redact_secrets: false\nstreaming:\n  enabled: false\nauxiliary:\n  title_generation:\n    enabled: false\n"
    )
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def discord_transport(module, monkeypatch, *, mode, during_write):
    bot = NS(id=42, bot=True)
    owner = NS(id=88, bot=False)
    cold = mode in {"cold_cache", "no_reply", "no_history", "member_unavailable", "member_revoked"}

    class MemberUnavailable(Exception):
        pass

    class MemberNotFound(MemberUnavailable):
        pass

    fetched = []

    async def fetch_member(user_id):
        fetched.append(user_id)
        if mode == "member_unavailable":
            raise MemberUnavailable("fixture lookup unavailable")
        if mode == "member_revoked" and len(fetched) > 1:
            raise MemberNotFound("fixture member left")
        assert user_id == owner.id
        return owner

    guild = NS(id=123, me=bot, name="fixture-guild", fetch_member=fetch_member,
               get_member=lambda user_id: owner if not cold and user_id == owner.id else None)
    owner.guild = guild
    parent = DiscordParent(guild)
    parent.mode, parent.fetched = mode, fetched
    if mode == "wrong_home_channel":
        parent.id = 999
    if mode == "announcement_home":
        parent.type = NS(value=5)
    denied_parent = DiscordParent(guild)
    denied_parent.mode = "invalid_parent"

    def get_channel(channel_id):
        if channel_id != 456:
            return parent.thread
        return denied_parent if mode == "parent_revoked" and parent.thread else parent

    sdk = NS(TextChannel=DiscordParent, Thread=DiscordThread, DMChannel=type("DMChannel", (), {}),
             ChannelType=NS(text=DiscordParent.type, public_thread=DiscordThread.type, private_thread=NS(value=12)),
             MessageType=NS(default="default", reply="reply"),
             AllowedMentions=NS(none=lambda: None), HTTPException=MemberUnavailable, NotFound=MemberNotFound)
    monkeypatch.setattr(module, "discord", sdk)
    monkeypatch.setattr(module, "DISCORD_AVAILABLE", True)
    client = NS(user=bot, get_guild=lambda guild_id: guild if guild_id == guild.id else None,
                get_channel=get_channel)
    async def post_once(live_client, path, body, *, proxy_options):
        assert live_client is client
        parent.writes.append((path, body))
        if path == "channels/456/messages":
            assert body["allowed_mentions"] == {"parse": []}
            await during_write("starter")
            if mode == "starter_refused":
                raise module.PostRefused("Discord handoff POST returned HTTP 403")
            if mode == "starter_unknown":
                raise TimeoutError("fixture lost starter response")
            return {"id": "789", "channel_id": "456",
                    "author": {"id": "43" if mode == "wrong_starter_author" else "42"}}
        if path == "channels/456/messages/789/threads":
            assert "type" not in body and "invitable" not in body
            if mode == "thread_creation_refused":
                raise module.PostRefused("Discord handoff POST returned HTTP 403")
            parent.thread = DiscordThread(parent)
            parent.thread.name = body["name"]
            if mode == "ambiguous":
                raise TimeoutError("fixture lost creation response")
            await during_write("create")
            return {"id": "790" if mode == "starter_mismatch" else str(parent.thread.id),
                    "parent_id": str(parent.thread.parent_id), "guild_id": str(parent.thread.guild.id),
                    "owner_id": str(parent.thread.owner_id), "type": parent.thread.type.value}
        assert path == "channels/789/messages"
        assert body["allowed_mentions"] == {"parse": []}
        if mode == "publish_refused":
            raise module.PostRefused("Discord handoff POST returned HTTP 403")
        message = await parent.thread.send(content=body["content"])
        await during_write("publish")
        if mode == "publish_unknown":
            raise TimeoutError("fixture lost publication response")
        return {"id": str(message.id), "channel_id": "789", "author": {"id": "42"}}

    monkeypatch.setattr(module, "_post_once", post_once)
    return parent, client


def discord_message(channel, *, sender, message_id):
    return NS(
        id=message_id, channel=channel, guild=channel.guild, type="default",
        author=NS(id=sender, name="fixture", display_name="fixture", bot=False),
        content="WEBHOOK_FOLLOWUP", mentions=[], attachments=[],
        reference=None, created_at=datetime.now(UTC), webhook_id=None,
    )


async def stop_handoff_process(delivery, webhook):
    # Simulate shutdown before the original receipt waiter receives its result.
    tasks = [delivery, *webhook._background_tasks]
    for task in tasks:
        task.cancel()
    for task in tasks:
        with suppress(asyncio.CancelledError):
            await task


def check_handoff_outcome(mode, parent, settled, expected_state, caplog):
    if expected_state:
        assert settled["webhook_thread_attempt"] == "456"
        expected_progress = {"state": expected_state}
        if expected_state not in {"starter_unknown", "starter_refused"}:
            expected_progress["starter_message_id"] = "789"
        if expected_state in {"created", "bound", "published", "publish_unknown", "publish_refused"}:
            expected_progress["thread_id"] = "789"
        assert settled["webhook_handoff"] == expected_progress
    else:
        assert "webhook_thread_attempt" not in settled
    expected_fetches = {"cold_cache": 4, "no_reply": 1, "no_history": 1,
                        "member_unavailable": 1, "member_revoked": 2}
    assert parent.fetched == [88] * expected_fetches.get(mode, 0)
    if mode in {"no_reply", "no_history"}:
        assert "Home owner permission denied" in caplog.text
    if mode == "member_unavailable":
        assert "Home owner lookup unavailable" in caplog.text
    if parent.writes:
        path, notice = parent.writes[0]
        assert path == "channels/456/messages"
        content = notice["content"]
        assert "`fixture`" in content
        assert f"<t:{settled['webhook_settled_at']}:F>" in content
        assert abs(time.time() - settled["webhook_settled_at"]) < 60
        assert all(item not in content for item in (
            "@", SECRET_SENTINEL, "fixture-signature-key", "WEBHOOK_ORIGINAL",
            "LOCAL_ACK_MESSAGING_WARM", "Fixture answer", DIRECTIVE_SENTINEL,
        ))
    if len(parent.writes) >= 2:
        completed = datetime.fromtimestamp(settled["webhook_settled_at"], timezone(timedelta(hours=5, minutes=45)))
        assert parent.writes[1] == (
            "channels/456/messages/789/threads",
            {"name": f"fixture · {completed:%m/%d %H:%M:%S} +0545", "auto_archive_duration": 1440},
        )
    if mode == "egress":
        assert SECRET_SENTINEL in settled["result"]["final_response"]
        assert len(parent.thread.sent) == 1
        sent = parent.thread.sent[0]
        assert sent.startswith("Fixture answer") and sent.endswith("…") and len(sent) <= 2000
        assert all(item not in sent for item in (SECRET_SENTINEL, "/fixture/", "MEDIA:", "[[as_document]]"))


def signing_headers(body, *, family="webhook", delivery_id="fixture-signed", stamp=None):
    stamp = str(int(time.time())) if stamp is None else stamp
    signed = f"{delivery_id}.{stamp}.".encode() + body
    tag = base64.b64encode(hmac.digest(b"fixture-signature-key", signed, "sha256")).decode()
    return {f"{family}-id": delivery_id, f"{family}-timestamp": stamp, f"{family}-signature": f"v1,{tag}"}


def fixture_signature(mode, body):
    secret = b"fixture-signature-key"
    if mode in {"standard", "svix"}:
        return signing_headers(body, family="webhook" if mode == "standard" else "svix")
    if mode == "linear":
        return {"Linear-Signature": hmac.digest(secret, body, "sha256").hex()}
    if mode == "generic_v2":
        stamp = str(int(time.time()))
        tag = hmac.digest(secret, stamp.encode() + b"." + body, "sha256").hex()
        return {"X-Webhook-Timestamp": stamp, "X-Webhook-Signature-V2": tag}
    return {"X-GitHub-Delivery": "fixture-id", "X-Hub-Signature-256": "sha256=" + hmac.digest(secret, body, "sha256").hex()}


async def reject_malformed_metadata(client, url, body):
    stamp = str(int(time.time()))
    valid = signing_headers(body, stamp=stamp)
    for headers in (
        signing_headers(body, delivery_id="fixture.invalid", stamp=stamp),
        signing_headers(body, stamp="+" + stamp),
        signing_headers(body, stamp="0" + stamp),
        [*valid.items(), ("webhook-id", "fixture-signed")],
        {**valid, "svix-id": "fixture-other-family"},
    ):
        async with client.post(url, data=body, headers=headers) as refused:
            assert refused.status == 404


def deny_snapshot_access(monkeypatch, method, subscriptions):
    access = getattr(Path, method)

    def denied(path, *args, **kwargs):
        if path == subscriptions:
            raise PermissionError("fixture snapshot unavailable")
        return access(path, *args, **kwargs)

    monkeypatch.setattr(Path, method, denied)


def capture_handoff_save_race(monkeypatch, store, routing):
    """Capture a full save after the real transaction commits and before cache publication."""
    snapshots = []
    move = type(routing).move_settled_webhook_route

    def race(repo, **claim):
        assert move(repo, **claim)

        def race_reader():
            origin_key, destination_key = claim["origin_key"], claim["destination_key"]
            assert store.lookup_by_session_key(origin_key) is None
            assert store.lookup_by_session_key(destination_key) is None
            with store._lock:
                snapshot = store._snapshot_routing_locked()
            assert origin_key in snapshot[0] and destination_key not in snapshot[0]
            # These writes were prepared by a source reader before the move.
            repo.upsert_routing_entry(origin_key, json.dumps(snapshot[0][origin_key]),
                                      routing_scope=claim["routing_scope"])
            repo.record_session_peer(claim["session_id"], source="webhook", session_key=origin_key)
            return snapshot

        with ThreadPoolExecutor(max_workers=1) as executor:
            snapshots.append(executor.submit(race_reader).result(timeout=10))
        return True

    monkeypatch.setattr(type(routing), "move_settled_webhook_route", race)
    return snapshots


async def settle_fixture(mode, model, runner, webhook, subscriptions, gates, monkeypatch):
    entered, release, tasks = gates
    stale_snapshot = None
    with monkeypatch.context() as fault:
        if mode in {"revoked", "revoked_after_starter", "cancelled_starter", "cancelled_create", "cancelled_publish", "unreadable_before_bind"}:
            await asyncio.wait_for(entered.wait(), 20)
            if mode in {"revoked", "revoked_after_starter"}:
                subscriptions.unlink()
            elif mode == "unreadable_before_bind":
                deny_snapshot_access(fault, "read_text", subscriptions)
            else:
                await stop_handoff_process(tasks[0], webhook)
            release.set()
        if mode in {"success", "invalid_before_create", "stat_error_before_create"}:
            assert await asyncio.to_thread(model.blocked.wait, 10)
            if mode == "success":
                with runner.session_store._lock:
                    stale_snapshot = runner.session_store._snapshot_routing_locked()
            elif mode == "invalid_before_create":
                subscriptions.write_text("{", encoding="utf-8")
            else:
                deny_snapshot_access(fault, "stat", subscriptions)
            model.release.set()
        await async_wait_until(lambda: not webhook._background_tasks, timeout=30,
                               what="webhook settlement and delivery")
    return stale_snapshot


async def check_restart(mode, runner, authority, receipt):
    from gateway.platforms.webhook_ingress import recover_webhook_finalizations
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority

    old_store = runner.session_store
    runner.session_store = SessionStore(sessions_dir=old_store.sessions_dir, config=runner.config)
    authority = await initialize_session_authority(
        runner, profile_id="default", instance_id="handoff-restart", persistence=authority.persistence,
    )
    await recover_webhook_finalizations(authority)
    session = authority.persistence.sessions.get(receipt.target_session_id)
    if mode == "wrong_guild":
        assert session.end_reason == "webhook_handoff_refused"
    elif mode in {"ambiguous", "cancelled_create", "starter_unknown", "cancelled_starter"}:
        assert session.ended_at is None and session.source == "webhook"
    else:
        assert session.ended_at is None and session.source == "discord"
    return authority


async def post_fixture(client, url, mode, body, headers, expected_id, parent, authority):
    async with client.post(url, data=body, headers={"X-Hub-Signature-256": "sha256=bad"}) as refused:
        assert refused.status == 404
    if mode != "default":
        async with client.post(url, data=body, headers={"X-Gitlab-Token": "fixture-signature-key"}) as unsigned:
            assert unsigned.status == 404
    if mode in {"standard", "generic_v2"}:
        alternate_body = b'{"text":"Alternate sender fixture"}'
        alternate = "generic_v2" if mode == "standard" else "standard"
        async with client.post(url, data=alternate_body,
                               headers=fixture_signature(alternate, alternate_body)) as refused:
            assert refused.status == 404
        assert not parent.writes and not authority.sessions
    if mode == "standard":
        await reject_malformed_metadata(client, url, body)
        assert not parent.writes and not authority.sessions
    async with client.post(url, data=body, headers=headers) as accepted:
        assert accepted.status == 202, await accepted.text()
        assert (await accepted.json())["delivery_id"] == expected_id


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [
    "success", "default", "failed", "wrong_guild", "ambiguous", "standard", "egress",
    "cold_cache", "no_reply", "no_history", "member_unavailable", "revoked", "revoked_after_bind",
    "cancelled_create", "publish_unknown", "member_revoked", "parent_revoked", "svix", "linear", "generic_v2",
    "silent_marker", "silent_blank", "invalid_before_create", "stat_error_before_create",
    "unreadable_before_bind", "invalid_before_publish", "repinned_before_publish",
    "wrong_home_channel", "no_public_create", "no_bot_send",
    "private_thread", "wrong_thread_parent", "wrong_thread_guild", "no_parent_send", "announcement_home",
    "starter_unknown", "cancelled_starter", "starter_mismatch", "wrong_starter_author", "revoked_after_starter",
    "cancelled_publish", "starter_refused", "thread_creation_refused", "publish_refused",
])
async def test_webhook_discord_handoff(mode, model, monkeypatch, caplog):
    from gateway.config import HomeChannel, Platform, PlatformConfig
    from gateway.platforms.webhook import WebhookAdapter
    from hermes_constants import get_hermes_home
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from plugins.platforms.discord import adapter as discord_module

    monkeypatch.setenv("HERMES_TIMEZONE", "Asia/Kathmandu")
    model.reject = mode == "failed"
    model.egress_fixture = mode == "egress"
    model.silence_marker = mode == "silent_marker"
    if model.egress_fixture:
        from agent import redact
        monkeypatch.setattr(redact, "_REDACT_ENABLED", False)
    creation_entered, creation_release = asyncio.Event(), asyncio.Event()
    creation_tasks = []
    runner = GatewayRunner()
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="handoff-fixture")
    route = {"prompt": "{text}"}
    if mode != "default":
        route.update(handoff_to="discord", signature={
            "standard": "standard", "svix": "standard", "linear": "linear", "generic_v2": "generic_v2",
        }.get(mode, "github"))
    subscriptions = get_hermes_home() / "webhook_subscriptions.json"
    routes = {"fixture": route}
    dynamic = mode in {
        "revoked", "revoked_after_starter", "invalid_before_create", "stat_error_before_create", "unreadable_before_bind",
        "invalid_before_publish", "repinned_before_publish",
    }
    if dynamic:
        subscriptions.write_text(json.dumps(routes), encoding="utf-8")
        routes = {}
    webhook = WebhookAdapter(PlatformConfig(enabled=True, extra={
        "host": "127.0.0.1", "port": 0, "secret": "fixture-signature-key", "routes": routes,
    }))
    discord = discord_module.DiscordAdapter(PlatformConfig(enabled=True, extra={
        "allowed_channels": "456", "history_backfill": False, "text_batch_delay_seconds": 0,
    }))
    async def during_write(stage):
        gated_stage = {
            "revoked": "create", "unreadable_before_bind": "create", "cancelled_create": "create",
            "revoked_after_starter": "starter", "cancelled_starter": "starter", "cancelled_publish": "publish",
        }.get(mode)
        if stage == gated_stage:
            creation_tasks.append(asyncio.current_task())
            creation_entered.set()
            await creation_release.wait()

    parent, discord._client = discord_transport(discord_module, monkeypatch, mode=mode,
                                                during_write=during_write)
    discord._rederive_live_gates()
    discord._ready_event.set()
    discord._text_batch_delay_seconds = 0
    runner.config.platforms[Platform.DISCORD] = PlatformConfig(
        enabled=True, home_channel=HomeChannel(
            Platform.DISCORD, "456", "fixture-home", user_id="88",
            scope_id="999" if mode == "wrong_guild" else "123",
        ),
    )
    for platform, adapter in ((Platform.WEBHOOK, webhook), (Platform.DISCORD, discord)):
        adapter.gateway_runner = runner
        runner.adapters[platform] = adapter
        runner._wire_adapter_handlers(adapter)

    if mode in {"revoked_after_bind", "invalid_before_publish", "repinned_before_publish"}:
        evict = runner._evict_cached_agent

        def revoke_after_binding(key):
            if mode in {"invalid_before_publish", "repinned_before_publish"}:
                pin = "generic" if mode == "invalid_before_publish" else "standard"
                subscriptions.write_text(json.dumps({"fixture": {**route, "signature": pin}}), encoding="utf-8")
            else:
                webhook._routes.pop("fixture")
            return evict(key)

        monkeypatch.setattr(runner, "_evict_cached_agent", revoke_after_binding)

    if mode == "silent_blank":
        from gateway.session_results import execution_result

        async def blank_turn(**kwargs):
            result = {"final_response": "", "messages": [], "completed": True, "agent_persisted": True}
            execution_result.get()["result"] = result
            return result

        monkeypatch.setattr(runner, "_run_agent", blank_turn)

    from unittest.mock import AsyncMock

    fallback = AsyncMock(wraps=webhook._deliver_to)
    monkeypatch.setattr(webhook, "_deliver_to", fallback)
    assert await webhook.connect()
    port = next(iter(webhook._runner.sites))._server.sockets[0].getsockname()[1]
    url = f"http://127.0.0.1:{port}/webhooks/fixture"
    blocked = mode in {"success", "invalid_before_create", "stat_error_before_create"}
    prompt = "WEBHOOK_ORIGINAL BLOCK_FIFO" if blocked else "WEBHOOK_ORIGINAL"
    body = json.dumps({"text": prompt, "handoff_to": "other", "chat_id": "999"}).encode()
    headers = fixture_signature(mode, body)
    expected_id = {
        "default": "fixture-id", "standard": "standard:fixture-signed", "svix": "standard:fixture-signed",
    }.get(mode, "body:" + hashlib.sha256(body).hexdigest())
    try:
        async with aiohttp.ClientSession() as client:
            await post_fixture(client, url, mode, body, headers, expected_id, parent, authority)
            racing_snapshots = []
            if mode == "success":
                racing_snapshots = capture_handoff_save_race(
                    monkeypatch, runner.session_store, authority.persistence.routing)
            stale_snapshot = await settle_fixture(
                mode, model, runner, webhook, subscriptions,
                (creation_entered, creation_release, creation_tasks), monkeypatch,
            )
            receipt, = [row for sid in authority.sessions for row in
                        authority.persistence.admissions.list(session_id=sid, pending_only=False)]
            assert receipt.status == "terminal"
            assert receipt.outcome == ("failed" if mode == "failed" else "completed")
            assert receipt.request_id == expected_id
            settled = authority.persistence.admissions.settled_result(admission_id=receipt.admission_id).result
            expected_state = {
                "success": "published", "standard": "published", "svix": "published", "egress": "published",
                "cold_cache": "published", "linear": "published", "generic_v2": "published",
                "ambiguous": "thread_creation_unknown", "cancelled_create": "thread_creation_unknown",
                "starter_mismatch": "thread_creation_unknown", "revoked": "created",
                "revoked_after_starter": "starter_sent", "member_revoked": "starter_sent",
                "starter_unknown": "starter_unknown", "cancelled_starter": "starter_unknown",
                "wrong_starter_author": "starter_unknown",
                "starter_refused": "starter_refused", "thread_creation_refused": "thread_creation_refused",
                "publish_refused": "publish_refused", "cancelled_publish": "publish_unknown",
                "revoked_after_bind": "bound", "invalid_before_publish": "bound", "repinned_before_publish": "bound",
                "publish_unknown": "publish_unknown",
                "parent_revoked": "created", "unreadable_before_bind": "created",
                "private_thread": "thread_creation_unknown", "wrong_thread_parent": "thread_creation_unknown",
                "wrong_thread_guild": "thread_creation_unknown",
            }.get(mode)
            check_handoff_outcome(mode, parent, settled, expected_state, caplog)
            if mode not in {"default", "failed"}:
                fallback.assert_not_awaited()
            if mode in {"default", "failed"}:
                assert authority.persistence.sessions.get(receipt.target_session_id).end_reason == "webhook_complete"
            if mode == "success":
                store = runner.session_store
                origin_key = receipt.payload["native_text_v1"]["route"]
                assert origin_key in stale_snapshot[0]
                assert len(racing_snapshots) == 1
                for snapshot in (stale_snapshot, racing_snapshots[0]):
                    store._persist_routing_data(*snapshot)
                    routes = authority.persistence.routing.load_routing_entries(routing_scope=store._routing_scope())
                    assert origin_key not in routes
                    moved = authority.persistence.sessions.get(receipt.target_session_id)
                    assert moved.source == "discord"
                    assert json.loads(routes[moved.session_key])["session_id"] == receipt.target_session_id
                    assert origin_key not in json.loads(
                        (store.sessions_dir / "sessions.json").read_text(encoding="utf-8-sig")
                    )
                store._save_entries()
            if mode in {"success", "ambiguous", "wrong_guild", "cancelled_create", "publish_unknown",
                        "starter_unknown", "cancelled_starter", "cancelled_publish"}:
                authority = await check_restart(mode, runner, authority, receipt)
            if mode in {"silent_marker", "silent_blank"}:
                assert settled["result"]["final_response"] == ("[SILENT]" if mode == "silent_marker" else "")
                assert authority.persistence.sessions.get(receipt.target_session_id).end_reason == "webhook_handoff_silent"
            if mode in {"invalid_before_create", "stat_error_before_create"}:
                assert authority.persistence.sessions.get(receipt.target_session_id).end_reason == "webhook_handoff_refused"
            if dynamic:
                subscriptions.write_text(json.dumps({"fixture": route}), encoding="utf-8")
            if mode == "revoked_after_bind":
                webhook._routes["fixture"] = route
            replay_headers = headers if mode == "default" else {
                **headers, "X-GitHub-Delivery": "fixture-retry", "X-Request-ID": "fixture-retry",
                "X-GitHub-Event": "fixture-retry",
            }
            async with client.post(url, data=body, headers=replay_headers) as replay:
                assert replay.status == 200 and (await replay.json())["status"] == "duplicate"
            expected_paths = ["channels/456/messages", "channels/456/messages/789/threads",
                              "channels/789/messages"]
            expected_attempts = {
                None: 0, "starter_unknown": 1, "starter_refused": 1, "starter_sent": 1,
                "thread_creation_unknown": 2, "thread_creation_refused": 2, "created": 2, "bound": 2,
                "publish_unknown": 3, "publish_refused": 3, "published": 3,
            }[expected_state]
            assert [path for path, _ in parent.writes] == expected_paths[:expected_attempts]
            if mode != "success":
                expected_sends = int(expected_state in {"published", "publish_unknown"})
                assert len(parent.thread.sent if parent.thread else []) == expected_sends
                if expected_state in {"publish_unknown", "publish_refused"}:
                    assert not await discord._dispatch_discord_message(
                        discord_message(parent.thread, sender=88, message_id=2001))
                return

            thread = parent.thread
            assert thread.sent == ["LOCAL_ACK_MESSAGING_WARM"]
            # A fresh adapter must load the participation record from disk.
            restarted = discord_module.DiscordAdapter(discord.config)
            restarted._client = discord._client
            restarted._rederive_live_gates()
            restarted._ready_event.set()
            restarted._text_batch_delay_seconds = 0
            discord = restarted
            discord.gateway_runner = runner
            runner.adapters[Platform.DISCORD] = discord
            runner._wire_adapter_handlers(discord)
            assert not await discord._dispatch_discord_message(discord_message(thread, sender=89, message_id=2000))
            assert not await discord._dispatch_discord_message(discord_message(parent, sender=88, message_id=2002))
            discord.config.extra["thread_require_mention"] = True
            assert not await discord._dispatch_discord_message(discord_message(thread, sender=88, message_id=2003))
            del discord.config.extra["thread_require_mention"]
            assert await discord._dispatch_discord_message(discord_message(thread, sender=88, message_id=2001))
            await async_wait_until(lambda: len(model.requests) == 2 and not discord._active_sessions,
                                   timeout=20, what="authorized Discord follow-up")
            messages = model.requests[-1]["messages"]
            assert any(m["role"] == "user" and "WEBHOOK_ORIGINAL" in m["content"] for m in messages)
            assert any(m["role"] == "assistant" and "LOCAL_ACK_MESSAGING_WARM" in m["content"] for m in messages)
            entries = authority.persistence.admissions.list(session_id=receipt.target_session_id, pending_only=False)
            assert [row.request_id for row in entries] == [expected_id, "2001"]
    finally:
        creation_release.set()
        model.release.set()
        await webhook.disconnect()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [307, 403, 429, 503])
async def test_discord_handoff_post_does_not_repeat_uncertain_write(status, monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from plugins.platforms.discord import standalone_rest

    attempts = []

    async def create(request):
        attempts.append(request.path)
        return web.Response(status=status, headers={"Location": "/redirect"})

    app = web.Application()
    app.router.add_post("/{path:.*}", create)
    async with TestServer(app) as server:
        monkeypatch.setattr(standalone_rest, "api_url", lambda path: str(server.make_url("/" + path)))
        client = NS(http=NS(token="local-fixture", user_agent="local-fixture"))
        error = standalone_rest.PostRefused if status in {403, 429} else RuntimeError
        path = "channels/456/messages/789/threads"
        with pytest.raises(error, match=f"HTTP {status}") as failed:
            await standalone_rest.post_once(client, path, {})
        assert type(failed.value) is error
    assert attempts == [f"/{path}"]


@pytest.mark.asyncio
async def test_move_webhook_route_under_memory_lock_guard_blocks_stale_writers(monkeypatch):
    from gateway.config import Platform
    from gateway.session import SessionSource
    from persistence.core import io_guard
    from persistence.core.io_guard import StorageIOUnderMemoryLock
    from tests.gateway.test_webhook_finalization_recovery import settled_before_finalizer

    monkeypatch.setattr(io_guard, "_mode", "raise")
    monkeypatch.setattr(io_guard, "allowlist", frozenset)

    async with settled_before_finalizer(
        handoff=True, result={"result": {"completed": True, "final_response": "ok"}},
    ) as (
        _client, _body, _headers, runner, authority, row
    ):
        persistence = authority.persistence
        store = runner.session_store
        saved = persistence.admissions.settled_result(admission_id=row["admission_id"])
        assert saved is not None
        record = saved.record
        session_id = record.target_session_id
        origin_key = record.payload["native_text_v1"]["route"]

        # Confirm the MemoryLock guard is armed for real SQLite I/O under SessionStore._lock.
        with store._lock, pytest.raises(StorageIOUnderMemoryLock):
            persistence.sessions.get(session_id)

        claim = {
            "epoch": authority.epoch,
            "admission_id": record.admission_id,
            "generation": record.generation,
            "session_id": session_id,
            "routing_scope": store._routing_scope(),
            "origin_key": origin_key,
        }
        progress = {"epoch": authority.epoch, "admission_id": record.admission_id}
        assert persistence.routing.reserve_webhook_starter(**claim, home_id="100")
        assert persistence.routing.advance_webhook_handoff(**progress, state="starter_sent", message_id="789")
        assert persistence.routing.advance_webhook_handoff(**progress, state="thread_creation_unknown")
        assert persistence.routing.advance_webhook_handoff(**progress, state="created", message_id="789")

        destination_source = SessionSource(
            platform=Platform.DISCORD,
            chat_id="789",
            thread_id="789",
            chat_type="thread",
            chat_name="fixture-thread",
            parent_chat_id="100",
        )
        destination_key = store._generate_session_key(destination_source)

        with store._lock:
            stale_snapshot = store._snapshot_routing_locked()
            origin_entry_data = store._entries[origin_key].to_dict()
            stale_origin_rev = store._bump_key_revision_locked(origin_key)
        assert origin_key in stale_snapshot[0]

        # Must perform SQLite handoff off SessionStore._lock under the active MemoryLock guard.
        assert store.move_webhook_route(persistence, claim, destination_source, destination_key, None) is True

        # Neither a stale single-entry save for the origin key nor a stale full snapshot may
        # resurrect the origin route or overwrite the moved Discord thread route.
        assert store._save_entry(origin_key, entry_data=origin_entry_data, revision=stale_origin_rev) is False
        assert store._persist_routing_data(*stale_snapshot) is True

        routes = persistence.routing.load_routing_entries(routing_scope=store._routing_scope())
        assert origin_key not in routes
        assert destination_key in routes
        assert json.loads(routes[destination_key])["session_id"] == session_id

        moved_session = persistence.sessions.get(session_id)
        assert moved_session is not None
        assert moved_session.source == "discord"
        assert moved_session.session_key == destination_key

        mirror = json.loads((store.sessions_dir / "sessions.json").read_text(encoding="utf-8-sig"))
        assert origin_key not in mirror
        assert mirror[destination_key]["session_id"] == session_id
