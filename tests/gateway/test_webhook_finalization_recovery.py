"""Settled webhook admissions remain closeable without repeating their turn."""
import asyncio
import hashlib
import hmac
import json
from contextlib import asynccontextmanager, suppress

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.webhook_route_authority import mount_authority


@asynccontextmanager
async def settled_before_finalizer(*, compress=False, outcome="completed", result=None, handoff=False):
    route = {"prompt": "{text}", "deliver": "log"}
    if handoff:
        route.update(handoff_to="discord", signature="github")
    config = PlatformConfig(enabled=True, extra={"secret": "owned-secret", "routes": {"fixture": route}})
    adapter = WebhookAdapter(config)
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        runner = adapter._message_handler.__self__
        if handoff:
            from gateway.config import HomeChannel, Platform
            runner.config.platforms[Platform.DISCORD] = PlatformConfig(
                enabled=True, home_channel=HomeChannel(Platform.DISCORD, "100", "fixture"),
            )
        body = json.dumps({"text": "one turn only"}).encode()
        headers = {
            "X-GitHub-Delivery": "settled-before-finalizer",
            "X-Hub-Signature-256": "sha256=" + hmac.new(
                b"owned-secret", body, hashlib.sha256
            ).hexdigest(),
        }
        response = await client.post("/webhooks/fixture", data=body, headers=headers)
        assert response.status == 202, await response.text()
        authority = runner.session_authority
        row = dict(raw_holder(authority.persistence)._read_one("SELECT * FROM session_admissions"))
        claimed = authority.persistence.admissions.claim(
            epoch=authority.epoch, session_id=row["target_session_id"]
        )
        if compress:
            logical = row["target_session_id"]
            entry = runner.session_store.lookup_by_session_id(logical)
            physical = logical + "-compressed"
            authority.persistence.lineage.publish_compression_child(
                logical,
                CompressionChild(session_id=physical, source="webhook"),
                [NewMessage.from_live({"role": "user", "content": "retained summary"})],
                require_compression_lease=False,
            )
            assert runner.session_store.advance_compression_session(
                entry.session_key, logical, physical
            ) is not None
            # The logical webhook still owns terminal settlement/finalization
            # after its physical transcript rotates.
            raw_holder(authority.persistence)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET ended_at=NULL WHERE id=?", (logical,)
            ))
            row["physical_session_id"] = physical
        authority.persistence.admissions.settle(
            epoch=authority.epoch,
            admission_id=row["admission_id"],
            generation=claimed.generation,
            outcome=outcome,
            result=result,
        )
        # Crash after the durable settlement but before the process-local finalizer.
        for task in list(adapter._background_tasks):
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        assert authority.persistence.sessions.get(row["target_session_id"]).ended_at is None
        yield client, body, headers, runner, authority, row


@pytest.mark.asyncio
async def test_restart_finalizes_settled_webhook_without_provider_retry(monkeypatch):
    async with settled_before_finalizer() as (_client, _body, _headers, runner, authority, row):
        from gateway import run_runtime
        from gateway.session_authority import initialize_session_authority

        async def skip_unrelated_hosted_service(_runner):
            return None

        monkeypatch.setattr(
            "gateway.session_hosted_service.ensure_hosted_service",
            skip_unrelated_hosted_service,
        )
        restarted = await initialize_session_authority(
            runner,
            profile_id=authority.profile_id,
            instance_id="replacement-owner",
            persistence=authority.persistence,
        )
        scheduled = []
        restarted._schedule = scheduled.append

        await run_runtime.recover_gateway_native_sessions(runner)

        saved = session_row(authority.persistence, row["target_session_id"])
        assert saved["end_reason"] == "webhook_complete"
        assert scheduled == []
        assert len(raw_holder(authority.persistence)._read_all("SELECT * FROM session_admissions")) == 1


@pytest.mark.asyncio
async def test_restart_reauthorizes_compressed_route_but_finalizes_logical_webhook():
    async with settled_before_finalizer(compress=True) as (
        _client, _body, _headers, runner, authority, row
    ):
        from gateway.platforms.webhook_ingress import recover_webhook_finalizations
        from gateway.session_authority import initialize_session_authority

        logical = row["target_session_id"]
        physical = row["physical_session_id"]
        entry = runner.session_store.lookup_by_session_id(physical)
        unrelated = physical + "-branch"
        seed_session(
            authority.persistence,
            unrelated,
            "webhook",
            parent_session_id=physical,
            model_config={"_branched_from": physical},
        )
        unrelated_before = session_row(authority.persistence, unrelated)

        restarted = await initialize_session_authority(
            runner,
            profile_id=authority.profile_id,
            instance_id="replacement-owner",
            persistence=authority.persistence,
        )
        scheduled = []
        restarted._schedule = scheduled.append
        sent = []

        async def forbid_send(*args, **kwargs):
            sent.append((args, kwargs))

        adapter = runner._adapter_for_source(entry.origin)
        adapter.send = forbid_send

        results = await recover_webhook_finalizations(restarted)

        assert results == {logical: "finalized"}
        assert authority.persistence.sessions.get(logical).end_reason == "webhook_complete"
        assert authority.persistence.sessions.get(physical).ended_at is None
        assert session_row(authority.persistence, unrelated) == unrelated_before
        assert scheduled == []
        assert sent == []
        admissions = raw_holder(authority.persistence)._read_all("SELECT * FROM session_admissions")
        assert len(admissions) == 1
        assert admissions[0]["target_session_id"] == logical
        assert admissions[0]["status"] == "terminal"


@pytest.mark.asyncio
async def test_duplicate_request_finalizes_settled_webhook_without_reexecution():
    async with settled_before_finalizer() as (client, body, headers, _runner, authority, row):
        scheduled = []
        authority._schedule = scheduled.append
        response = await client.post("/webhooks/fixture", data=body, headers=headers)

        assert response.status == 200, await response.text()
        assert (await response.json())["status"] == "duplicate"
        assert authority.persistence.sessions.get(row["target_session_id"]).end_reason == "webhook_complete"
        assert scheduled == []
        assert len(raw_holder(authority.persistence)._read_all("SELECT * FROM session_admissions")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [
    None, "occupied", "failed", "ambiguous", "profile", "stale_epoch", "no_opt_in", "unreserved",
    "unconfirmed", "wrong_parent", "wrong_thread", "wrong_destination_key", "per_user_key", "wrong_source_profile",
])
async def test_settled_webhook_route_move_preserves_real_history(refusal):
    from dataclasses import replace

    from gateway.config import Platform
    from gateway.session import SessionSource, SessionStore

    async with settled_before_finalizer(
        outcome="failed" if refusal == "failed" else "completed",
        result={"result": {"completed": refusal != "ambiguous", "final_response": "original answer"}},
        handoff=refusal != "no_opt_in",
    ) as (
        client, body, headers, runner, authority, row
    ):
        store = runner.session_store
        runner.config.thread_sessions_per_user = refusal == "per_user_key"
        sid = row["target_session_id"]
        origin = store.lookup_by_session_id(sid)
        store.append_to_transcript(sid, {"role": "user", "content": "one turn only"})
        store.append_to_transcript(sid, {"role": "assistant", "content": "original answer"})
        reply = SessionSource(
            platform=Platform.DISCORD, chat_id="200", chat_type="thread",
            thread_id="200", parent_chat_id="101" if refusal == "wrong_parent" else "100", user_id="300",
        )
        key = store._generate_session_key(reply)
        if refusal == "wrong_destination_key":
            key = store._generate_session_key(replace(reply, chat_id="201", thread_id="201"))
        if refusal == "profile":
            key = key.replace("agent:main:", "agent:other:", 1)
        peer = replace(reply, profile="other") if refusal == "wrong_source_profile" else reply
        destination = replace(origin, session_key=key, origin=peer,
                              platform=Platform.DISCORD, chat_type="thread")
        if refusal == "occupied":
            other = store.get_or_create_session(reply)

        routing = authority.persistence.routing
        scope = store._routing_scope()
        before = routing.load_routing_entries(routing_scope=scope)
        admission = authority.persistence.admissions.get(admission_id=row["admission_id"])
        epoch = authority.epoch - (refusal == "stale_epoch")
        claim = dict(epoch=epoch, admission_id=admission.admission_id,
                     generation=admission.generation, session_id=sid, routing_scope=scope,
                     origin_key=origin.session_key)
        if refusal != "unreserved":
            reserved = refusal not in {"failed", "ambiguous", "stale_epoch", "no_opt_in"}
            assert routing.reserve_webhook_starter(**claim, home_id="100") is reserved
            if reserved and refusal != "unconfirmed":
                progress = dict(epoch=epoch, admission_id=admission.admission_id)
                starter_id = "201" if refusal == "wrong_thread" else "200"
                assert routing.advance_webhook_handoff(**progress, state="starter_sent", message_id=starter_id)
                assert routing.advance_webhook_handoff(**progress, state="thread_creation_unknown")
                assert not routing.advance_webhook_handoff(**progress, state="created", message_id="999")
                assert routing.advance_webhook_handoff(**progress, state="created", message_id=starter_id)
        move = dict(**claim, destination_key=key, destination_json=json.dumps(destination.to_dict()))
        assert routing.move_settled_webhook_route(**move) is (refusal is None)

        restarted = SessionStore(sessions_dir=store.sessions_dir, config=runner.config)
        if refusal:
            assert routing.load_routing_entries(routing_scope=scope) == before
            assert authority.persistence.sessions.get(sid).source == "webhook"
            if refusal == "occupied":
                assert restarted.lookup_by_session_key(key).session_id == other.session_id
            return
        assert not routing.move_settled_webhook_route(**move)
        routing.upsert_routing_entry(origin.session_key, before[origin.session_key], routing_scope=scope)
        response = await client.post("/webhooks/fixture", data=body, headers=headers)
        assert response.status == 200
        assert (await response.json())["status"] == "duplicate"
        assert authority.persistence.sessions.get(sid).ended_at is None
        assert restarted.lookup_by_session_key(origin.session_key) is None
        assert routing.latest_session_for_peer(
            source="webhook", session_key=origin.session_key, chat_id=origin.origin.chat_id,
            user_id=origin.origin.user_id, chat_type=origin.origin.chat_type,
        ) is None
        continued = restarted.get_or_create_session(reply)
        assert continued.session_id == sid
        assert [(m["role"], m["content"]) for m in restarted.load_transcript(sid)] == [
            ("user", "one turn only"), ("assistant", "original answer"),
        ]
        assert restarted.get_or_create_session(replace(reply, user_id="301")).session_id == sid
        unrelated = restarted.get_or_create_session(replace(reply, chat_id="201", thread_id="201"))
        assert unrelated.session_id != sid
        assert restarted.load_transcript(unrelated.session_id) == []
