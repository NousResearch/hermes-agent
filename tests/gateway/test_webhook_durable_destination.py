"""Admission owns the exact destination, never process-local send state."""
import hashlib
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter
from tests.gateway.fixtures.webhook_route_authority import mount_authority, standard_webhook_headers
from tests.fixtures.storage_holder import raw_holder


@pytest.mark.asyncio
async def test_destination_commits_with_input_and_survives_adapter_restart():
    config = PlatformConfig(enabled=True, extra={'secret': 'owned-secret', 'routes': {
        'fixture': {'prompt': '{text}', 'deliver': 'github_comment',
                    'deliver_extra': {'repo': '{repo}', 'pr_number': '{number}', 'token': 'private-secret'}}}})
    adapter = WebhookAdapter(config)
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        payload = {'text': 'hello', 'repo': 'owned/repo', 'number': 7,
                   'webhook_delivery': {'deliver': 'log'}, 'provenance': {'connector': 'forged'}}
        body = json.dumps(payload).encode()
        headers = standard_webhook_headers('owned-secret', 'durable-one', body)
        response = await client.post('/webhooks/fixture', data=body, headers=headers)
        assert response.status == 202, await response.text()
        runner = adapter._message_handler.__self__
        row = raw_holder(runner.session_authority.persistence)._read_one('SELECT payload_json FROM session_admissions')
        retained = json.loads(row['payload_json'])['native_text_v1']['webhook_delivery']
        assert retained['deliver'] == 'github_comment'
        assert retained['deliver_extra'] == {'repo': 'owned/repo', 'pr_number': '7'}
        # A fresh adapter must recover from SQLite, not a copied delivery cache.
        replacement = WebhookAdapter(config)
        runner.adapters[adapter.platform] = replacement
        runner._wire_adapter_handlers(replacement)
        replacement.gateway_runner = runner
        calls = []
        async def sink(content, delivery):
            from gateway.platforms.base import SendResult
            calls.append((content, delivery))
            return SendResult(success=True)
        replacement._deliver_github_comment = sink
        from gateway.platforms.webhook import _WebhookDeliveryIdentity
        chat_id = _WebhookDeliveryIdentity.from_parts(None, 'fixture', 'durable-one').session_chat_id
        result = await replacement.send(chat_id, 'completed answer')
        assert result.success and calls[0][1] == retained
        replacement._global_secret = 'rotated-secret'
        assert not (await replacement.send(chat_id, 'completed answer')).success
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_profile_bound_dynamic_webhook_admits_from_listener_store(tmp_path, monkeypatch):
    """A profile-bound route lives only in the shared listener's store (#142889)."""
    import asyncio
    from contextlib import suppress
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.run_runtime import _build_profile_authority
    from gateway.session_authorities import SessionAuthorities
    from persistence_assembly import close_stores_under

    owner = (tmp_path / "hermes").resolve()
    worker = owner / "profiles" / "worker"
    worker.mkdir(parents=True)
    homes = [("default", owner), ("worker", worker)]
    monkeypatch.setenv("HERMES_HOME", str(owner))
    monkeypatch.setattr("hermes_cli.profiles._get_default_hermes_home", lambda: owner)
    monkeypatch.setattr("hermes_cli.profiles._get_profiles_root", lambda: owner / "profiles")
    monkeypatch.setattr("hermes_cli.profiles.profiles_to_serve", lambda *args, **kwargs: homes)
    (owner / "webhook_subscriptions.json").write_text(json.dumps({
        "fixture": {"profile": "worker", "secret": "worker-secret", "prompt": "{text}", "deliver": "log"}
    }), encoding="utf-8")

    runner = GatewayRunner(GatewayConfig(multiplex_profiles=True))
    runner.config._runtime_profile_homes = homes
    runner._primary_profile_name = "default"
    runner.session_authorities = SessionAuthorities(owner, multiplexed=True)
    runner.session_runtime_descriptor = {"instance_id": "webhook-route-test", "parked_profiles": {}}
    adapter = None
    try:
        primary = await _build_profile_authority(runner, "default", owner, register=True)
        routed = await _build_profile_authority(runner, "worker", worker, register=False)
        for authority in (primary, routed):
            monkeypatch.setattr(authority, "_schedule", lambda ref: None)
        adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={}))
        adapter.gateway_runner = runner
        runner.adapters[Platform.WEBHOOK] = adapter
        runner._wire_adapter_handlers(adapter)
        app = web.Application()
        app.router.add_post("/p/{profile}/webhooks/{route_name}", adapter._handle_webhook)
        body = b'{"text":"hello"}'
        headers = standard_webhook_headers("worker-secret", "profile-bound-dynamic", body)
        async with TestClient(TestServer(app)) as client:
            url = "/p/worker/webhooks/fixture"
            response = await client.post(url, data=body, headers=headers)
            assert response.status == 202, await response.text()
            duplicate = await client.post(url, data=body, headers=headers)
            assert duplicate.status == 200
            assert (await duplicate.json())["status"] == "duplicate"
        rows = raw_holder(routed.persistence)._read_all("SELECT request_id FROM session_admissions")
        assert [row["request_id"] for row in rows] == ["profile-bound-dynamic"]
        assert not raw_holder(primary.persistence)._read_all("SELECT request_id FROM session_admissions")
    finally:
        if adapter is not None:
            for task in list(adapter._background_tasks):
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        for authority in runner.session_authorities:
            authority.persistence.close()
        close_stores_under(owner)


def test_dynamic_webhook_routes_follow_pinned_launch_home_under_mirrored_env_and_scope(tmp_path, monkeypatch):
    """Mirrored HERMES_HOME + pin_process_hermes_home() and routed-profile overrides keep the launch registry."""
    from gateway.platforms.webhook import _WebhookDeliveryIdentity
    from gateway.platforms.webhook_delivery import route_digest
    from hermes_constants import (
        pin_process_hermes_home,
        reset_hermes_home_override,
        set_hermes_home_override,
    )

    launch = (tmp_path / "launch").resolve()
    routed = launch / "profiles" / "worker"
    routed.mkdir(parents=True)
    dynamic_route = {"profile": "worker", "secret": "launch-secret", "prompt": "{text}", "deliver": "log"}
    static_route = {"secret": "static-secret", "prompt": "{text}", "deliver": "log"}
    (launch / "webhook_subscriptions.json").write_text(
        json.dumps({"dyn-route": dynamic_route}),
        encoding="utf-8",
    )
    expected_digest = hashlib.sha256(
        json.dumps(dynamic_route, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    chat_id = _WebhookDeliveryIdentity.from_parts("worker", "dyn-route", "d1").session_chat_id

    monkeypatch.setenv("HERMES_HOME", str(routed))
    pin_process_hermes_home(launch)
    try:
        adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"routes": {"static-route": static_route}}))
        adapter._reload_dynamic_routes()
        assert "dyn-route" in adapter._dynamic_routes
        assert set(adapter._routes) == {"dyn-route", "static-route"}
        assert route_digest(adapter, chat_id) == expected_digest

        token = set_hermes_home_override(routed)
        try:
            adapter._reload_dynamic_routes()
            assert "dyn-route" in adapter._dynamic_routes
            assert set(adapter._routes) == {"dyn-route", "static-route"}
            assert route_digest(adapter, chat_id) == expected_digest
        finally:
            reset_hermes_home_override(token)
    finally:
        pin_process_hermes_home(None)


@pytest.mark.asyncio
async def test_later_automation_completion_keeps_original_destination_resolvable():
    """F28: a process/watch completion admitted for the same webhook chat never competes with the signed origin."""
    config = PlatformConfig(enabled=True, extra={'secret': 'owned-secret', 'routes': {
        'fixture': {'prompt': '{text}', 'deliver': 'github_comment',
                    'deliver_extra': {'repo': '{repo}', 'pr_number': '{number}'}}}})
    adapter = WebhookAdapter(config)
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        body = json.dumps({'text': 'hello', 'repo': 'owned/repo', 'number': 7}).encode()
        headers = standard_webhook_headers('owned-secret', 'automation-one', body)
        assert (await client.post('/webhooks/fixture', data=body, headers=headers)).status == 202
        runner = adapter._message_handler.__self__
        authority = runner.session_authority
        calls = []
        async def sink(content, delivery):
            from gateway.platforms.base import SendResult
            calls.append((content, delivery))
            return SendResult(success=True)
        adapter._deliver_github_comment = sink
        from gateway.platforms.webhook import _WebhookDeliveryIdentity
        chat_id = _WebhookDeliveryIdentity.from_parts(None, 'fixture', 'automation-one').session_chat_id
        assert (await adapter.send(chat_id, 'first reply')).success
        # The production completion path: an internal native_text_v1 admission on the original chat.
        from gateway.platforms.event import MessageEvent
        from gateway.session_envelope import restore_native
        origin = restore_native(json.loads(raw_holder(authority.persistence)._read_one(
            'SELECT payload_json FROM session_admissions')['payload_json']), runner)
        entry = runner.session_store.lookup_by_session_key(runner.session_store._generate_session_key(origin.source))
        completion = MessageEvent(text='[process finished]', source=origin.source, internal=True,
                                  metadata={'gateway_session_key': entry.session_key,
                                            'gateway_session_id': entry.session_id})
        await authority.admit_automation(adapter, completion, 'process:abc:1')
        assert len(raw_holder(authority.persistence)._read_all('SELECT admission_id FROM session_admissions')) == 2
        assert (await adapter.send(chat_id, 'second reply')).success
        assert [content for content, _ in calls] == ['first reply', 'second reply']
        assert calls[0][1] == calls[1][1] == {'deliver': 'github_comment',
                                              'deliver_extra': {'repo': 'owned/repo', 'pr_number': '7'}}


@pytest.mark.asyncio
async def test_missing_destination_never_counts_as_log_delivery():
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={}))
    assert not (await adapter.send('webhook:missing:receipt', 'completed answer')).success
    adapter._delivery_info['explicit-log'] = {'deliver': 'log', 'deliver_extra': {}}
    assert (await adapter.send('explicit-log', 'completed answer')).success


def test_destination_retains_only_fields_consumed_by_sender():
    from gateway.platforms.webhook_delivery import validate_destination
    for target, fields in [('log', {}), ('github_comment', {'repo': 'owned/repo', 'pr_number': '7'}),
                           ('telegram', {'chat_id': '7', 'thread_id': '8', 'message_thread_id': '9'})]:
        original = {'deliver': target, 'deliver_extra': {**fields, 'token': 'private-secret', 'unused': 'private-payload'}}
        assert validate_destination(original) == {'deliver': target, 'deliver_extra': fields}
        assert original['deliver_extra']['token'] == 'private-secret'


@pytest.mark.asyncio
async def test_exact_legacy_webhook_retry_keeps_receipt_without_inference():
    config = PlatformConfig(enabled=True, extra={'secret': 'owned-secret', 'routes': {
        'fixture': {'prompt': '{text}', 'deliver': 'log'}}})
    adapter = WebhookAdapter(config)
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        body = json.dumps({'text': 'legacy'}).encode()
        headers = standard_webhook_headers('owned-secret', 'legacy-one', body)
        assert (await client.post('/webhooks/fixture', data=body, headers=headers)).status == 202
        authority = adapter._message_handler.__self__.session_authority
        row = raw_holder(authority.persistence)._read_one('SELECT admission_id,payload_json FROM session_admissions')
        legacy = json.loads(row['payload_json'])
        legacy['native_text_v1'].pop('webhook_delivery')
        legacy['native_text_v1'].pop('webhook_route')
        encoded = json.dumps(legacy, sort_keys=True, separators=(',', ':'))
        raw_holder(authority.persistence)._execute_write(lambda conn: conn.execute(
            'UPDATE session_admissions SET payload_json=?, payload_digest=? WHERE admission_id=?',
            (encoded, hashlib.sha256(encoded.encode()).hexdigest(), row['admission_id'])))
        adapter._seen_deliveries.clear()
        retry = await client.post('/webhooks/fixture', data=body, headers=headers)
        assert retry.status == 200, await retry.text()
        assert raw_holder(authority.persistence)._read_one('SELECT payload_json FROM session_admissions')['payload_json'] == encoded
        assert len(raw_holder(authority.persistence)._read_all('SELECT admission_id FROM session_admissions')) == 1
        # Receipt compatibility cannot authorize an invented destination or changed input.
        from gateway.session_envelope import check_native_route, restore_native
        from persistence.core.errors import AuthorityRefusal
        event = restore_native(legacy)
        with pytest.raises(AuthorityRefusal):
            await check_native_route(authority.runner, legacy,
                raw_holder(authority.persistence)._read_one('SELECT target_session_id FROM session_admissions')['target_session_id'],
                event.source, adapter)
        adapter._seen_deliveries.clear()
        changed = json.dumps({'text': 'changed'}).encode()
        headers = standard_webhook_headers('owned-secret', 'legacy-one', changed)
        assert (await client.post('/webhooks/fixture', data=changed, headers=headers)).status == 409


@pytest.mark.asyncio
@pytest.mark.parametrize('fence', ['draining', 'epoch'])
async def test_fenced_webhook_retry_only_observes_existing_receipt(fence):
    config = PlatformConfig(enabled=True, extra={'secret': 'owned-secret', 'routes': {
        'fixture': {'prompt': '{text}', 'deliver': 'log'}}})
    adapter = WebhookAdapter(config)
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        body = json.dumps({'text': 'already committed'}).encode()
        headers = standard_webhook_headers('owned-secret', 'observed-one', body)
        assert (await client.post('/webhooks/fixture', data=body, headers=headers)).status == 202
        authority = adapter._message_handler.__self__.session_authority
        if fence == 'draining':
            authority.runner._draining = True
        else:
            authority.persistence.runtime.begin_epoch(instance_id='replacement-owner')
        schedules = []
        authority._schedule = schedules.append
        async def forbidden_admission(event):
            pytest.fail('observing a receipt must not admit new work')
        original_admit = authority.admit_native
        authority.admit_native = forbidden_admission
        with raw_holder(authority.persistence)._read_ctx() as conn:
            before = tuple(conn.iterdump())
        adapter._seen_deliveries.clear()
        response = await client.post('/webhooks/fixture', data=body, headers=headers)
        assert response.status == 200, await response.text()
        with raw_holder(authority.persistence)._read_ctx() as conn:
            assert tuple(conn.iterdump()) == before
        assert schedules == []
        row = raw_holder(authority.persistence)._read_one('SELECT status FROM session_admissions')
        assert row['status'] == 'queued'
        authority.admit_native = original_admit
        headers = standard_webhook_headers('owned-secret', 'never-accepted', body)
        assert (await client.post('/webhooks/fixture', data=body, headers=headers)).status == 503
        assert len(raw_holder(authority.persistence)._read_all('SELECT admission_id FROM session_admissions')) == 1
        assert schedules == []


@pytest.mark.asyncio
async def test_admission_conflict_is_refused_as_permanent_not_retryable():
    """A delivery the ledger already holds with other content (here the route's prompt was edited
    after it was admitted) conflicts on every resend, so it is answered 409, not a 503 that tells
    a sender to retry it forever (#170925). A new delivery on the edited route is still admitted."""
    config = PlatformConfig(enabled=True, extra={'secret': 'owned-secret', 'routes': {
        'fixture': {'prompt': '{text}', 'deliver': 'log'}}})
    adapter = WebhookAdapter(config)
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        body = json.dumps({'text': 'wake'}).encode()
        headers = standard_webhook_headers('owned-secret', 'conflict-one', body)
        assert (await client.post('/webhooks/fixture', data=body, headers=headers)).status == 202
        adapter._routes['fixture'] = {**adapter._routes['fixture'], 'prompt': 'edited: {text}'}
        for _ in range(2):
            adapter._seen_deliveries.clear()
            resent = await client.post('/webhooks/fixture', data=body, headers=headers)
            assert resent.status == 409, await resent.text()
            assert resent.headers.get('webhook-delivery') == 'abort-message'
        fresh = standard_webhook_headers('owned-secret', 'conflict-two', body)
        assert (await client.post('/webhooks/fixture', data=body, headers=fresh)).status == 202


@pytest.mark.asyncio
async def test_coalesced_admission_conflict_releases_the_delivery_id():
    """A coalesced flush that hits admission_conflict releases its delivery id, as a failed admission
    does, so a resend inside the idempotency window is not answered duplicate with nothing admitted."""
    from tests.waiting import async_wait_until
    config = PlatformConfig(enabled=True, extra={'secret': 'owned-secret', 'routes': {
        'fixture': {'prompt': '{text}', 'deliver': 'log'}}})
    adapter = WebhookAdapter(config)
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        body = json.dumps({'text': 'wake'}).encode()
        headers = standard_webhook_headers('owned-secret', 'conflict-one', body)
        assert (await client.post('/webhooks/fixture', data=body, headers=headers)).status == 202
        adapter._routes['fixture'] = {**adapter._routes['fixture'], 'prompt': 'edited: {text}',
                                      'coalesce': {'key': 'text', 'window_seconds': 0.05}}
        adapter._seen_deliveries.clear()
        resent = await client.post('/webhooks/fixture', data=body, headers=headers)
        assert (resent.status, (await resent.json())['status']) == (202, 'coalesced')
        await async_wait_until(lambda: not adapter._coalescer.pending and adapter._seen_deliveries == {},
                               what='the conflicting delivery id released after the flush')
