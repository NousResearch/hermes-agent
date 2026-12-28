"""Route ``single_flight``: one session per entity — a wake for an entity with a live run joins
it as the next turn instead of opening a sibling session.

Admissions commit against the real authority (``mount_authority``); only execution is held at
scheduling, so a run stays "live" until the test settles its row through the store.
"""
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter, _WebhookDeliveryIdentity
from tests.gateway.fixtures.webhook_route_authority import mount_authority, standard_webhook_headers
from tests.fixtures.storage_holder import raw_holder
from tests.waiting import async_wait_until

SECRET = 'owned-secret'
URL = '/webhooks/fixture'


def _config(**route):
    base = {'prompt': 'wake for issue {issue.number}',
            'coalesce': {'key': '{issue.number}', 'window_seconds': 0.02, 'max_wait_seconds': 300},
            'single_flight': True, 'single_flight_idle_seconds': 0.2}
    base.update(route)
    return PlatformConfig(enabled=True, extra={'secret': SECRET, 'routes': {'fixture': base}})


def _body(number, text='wake'):
    return json.dumps({'issue': {'number': number}, 'text': text}).encode()


async def _post(client, body, delivery_id):
    return await client.post(URL, data=body, headers=standard_webhook_headers(SECRET, delivery_id, body))


def _authority(adapter):
    return adapter._message_handler.__self__.session_authority


def _rows(authority):
    return raw_holder(authority.persistence)._read_all(
        "SELECT request_id, target_session_id, payload_json, status FROM session_admissions ORDER BY seq")


def _chat_id(row):
    return json.loads(row['payload_json'])['native_text_v1']['source']['chat_id']


async def _settle(authority, session_id):
    """Settle the session's queued head (the row a live run would finish), releasing the delivery's
    finalization waiter so the lane drains exactly as it does after a real turn."""
    claimed = authority.persistence.admissions.claim(epoch=authority.epoch, session_id=session_id)
    authority.persistence.admissions.settle(epoch=authority.epoch, admission_id=claimed.admission_id,
                                            generation=claimed.generation, outcome="completed")
    await authority._resolve_settled_waiter(claimed.admission_id, "done")


def _ended(authority, session_id):
    return authority.persistence.sessions.get(session_id).ended_at is not None


@pytest.mark.asyncio
async def test_same_entity_second_event_queues_into_same_session():
    """(a) A second wake for a live entity parks, answers ``queued``, and lands as the next turn."""
    adapter = WebhookAdapter(_config())
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        first = await _post(client, _body(1, 'first'), 'wake-a1')
        assert (await first.json())['status'] == 'coalesced'
        authority = _authority(adapter)
        assert await async_wait_until(lambda: len(_rows(authority)) == 1, timeout=10,
                                      what='the first admission to commit')
        parked = await _post(client, _body(1, 'second'), 'wake-a2')
        assert parked.status == 202
        assert (await parked.json())['status'] == 'queued'
        assert len(_rows(authority)) == 1  # parked in memory, not yet committed
        await _settle(authority, _rows(authority)[0]['target_session_id'])
        assert await async_wait_until(lambda: len(_rows(authority)) == 2, timeout=10,
                                      what='the parked admission to commit')
        rows = _rows(authority)
        assert (rows[0]['request_id'], rows[1]['request_id']) == ('wake-a1', 'wake-a2')
        # One session, two turns: both admissions target one session under the entity chat id.
        assert rows[0]['target_session_id'] == rows[1]['target_session_id']
        assert _chat_id(rows[0]) == _chat_id(rows[1])


@pytest.mark.asyncio
async def test_other_entity_gets_its_own_session():
    """(b) An event for a different entity while the first is live starts its own session."""
    adapter = WebhookAdapter(_config())
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        first = await _post(client, _body(1), 'wake-a1')
        assert first.status == 202
        authority = _authority(adapter)
        assert await async_wait_until(lambda: len(_rows(authority)) == 1, timeout=10,
                                      what='the first admission to commit')
        other = await _post(client, _body(2), 'wake-b1')
        assert (await other.json())['status'] == 'coalesced'
        assert await async_wait_until(lambda: len(_rows(authority)) == 2, timeout=10,
                                      what='the second entity\'s admission to commit')
        rows = _rows(authority)
        assert rows[0]['target_session_id'] != rows[1]['target_session_id']
        assert _chat_id(rows[0]) != _chat_id(rows[1])


@pytest.mark.asyncio
async def test_idle_window_reuses_then_expires_into_a_new_session():
    """(c) Inside ``single_flight_idle_seconds`` an event joins the open session; past it, a new one."""
    adapter = WebhookAdapter(_config(single_flight_idle_seconds=5))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        await _post(client, _body(1), 'wake-a1')
        authority = _authority(adapter)
        assert await async_wait_until(lambda: len(_rows(authority)) == 1, timeout=10,
                                      what='the first admission to commit')
        session_id = _rows(authority)[0]['target_session_id']
        await _settle(authority, session_id)
        # The idle window is still open: the next event joins the still-live session.
        warm = await _post(client, _body(1, 'warm'), 'wake-a2')
        assert (await warm.json())['status'] == 'coalesced'
        assert await async_wait_until(lambda: len(_rows(authority)) == 2, timeout=10,
                                      what='the idle-window admission to commit')
        rows = _rows(authority)
        assert rows[1]['target_session_id'] == session_id
        assert _chat_id(rows[1]) == _chat_id(rows[0])
        # Past the idle window the same entity starts a fresh session for the same chat id.
        await _settle(authority, session_id)
        assert await async_wait_until(lambda: _ended(authority, session_id), timeout=10,
                                      what='the entity session to end')
        cold = await _post(client, _body(1, 'cold'), 'wake-a3')
        assert (await cold.json())['status'] == 'coalesced'
        assert await async_wait_until(lambda: len(_rows(authority)) == 3, timeout=10,
                                      what='the post-idle admission to commit')
        rows = _rows(authority)
        assert rows[2]['target_session_id'] != session_id
        assert _chat_id(rows[2]) == _chat_id(rows[0])


@pytest.mark.asyncio
async def test_wait_bound_opens_a_new_session():
    """A parked event that outlives ``coalesce.max_wait_seconds`` opens a fresh session (new
    generation of the lane's chat id) instead of waiting forever."""
    adapter = WebhookAdapter(_config(coalesce={'key': '{issue.number}', 'window_seconds': 0.02,
                                             'max_wait_seconds': 0.05}))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        await _post(client, _body(1), 'wake-a1')
        authority = _authority(adapter)
        assert await async_wait_until(lambda: len(_rows(authority)) == 1, timeout=10,
                                      what='the first admission to commit')
        parked = await _post(client, _body(1, 'second'), 'wake-a2')
        assert (await parked.json())['status'] == 'queued'
        assert await async_wait_until(lambda: len(_rows(authority)) == 2, timeout=10,
                                      what='the bound-exceeded admission to commit')
        rows = _rows(authority)
        assert rows[0]['target_session_id'] != rows[1]['target_session_id']
        assert _chat_id(rows[0]) != _chat_id(rows[1])


@pytest.mark.asyncio
async def test_duplicate_delivery_is_rejected():
    """(d) Delivery-id idempotency is unchanged: a replayed delivery never re-runs."""
    adapter = WebhookAdapter(_config())
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        body = _body(1)
        await _post(client, body, 'wake-a1')
        authority = _authority(adapter)
        assert await async_wait_until(lambda: len(_rows(authority)) == 1, timeout=10,
                                      what='the first admission to commit')
        duplicate = await _post(client, body, 'wake-a1')
        assert duplicate.status == 200
        assert (await duplicate.json())['status'] == 'duplicate'
        assert len(_rows(authority)) == 1


@pytest.mark.asyncio
async def test_unresolved_key_dispatches_immediately():
    """(e) An event whose entity key does not resolve keeps its own per-delivery session."""
    adapter = WebhookAdapter(_config())
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        body = json.dumps({'text': 'no issue here'}).encode()
        response = await _post(client, body, 'wake-n1')
        assert response.status == 202
        assert (await response.json())['status'] == 'accepted'
        authority = _authority(adapter)
        assert await async_wait_until(lambda: len(_rows(authority)) == 1, timeout=10,
                                      what='the admission to commit')
        row = _rows(authority)[0]
        assert _chat_id(row) == _WebhookDeliveryIdentity.from_parts(None, 'fixture', 'wake-n1').session_chat_id


@pytest.mark.asyncio
async def test_two_routes_same_entity_get_separate_sessions():
    """Two ``single_flight`` routes on one profile resolving the same entity key get separate
    lanes: a live run on route A does not park route B's event, and each lands in its own
    session (the lane key is (profile, route, entity))."""
    route = {'prompt': 'wake for issue {issue.number}',
             'coalesce': {'key': '{issue.number}', 'window_seconds': 0.02, 'max_wait_seconds': 300},
             'single_flight': True, 'single_flight_idle_seconds': 0.2}
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={'secret': SECRET, 'routes': {
        'first': dict(route), 'second': dict(route)}}))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        body = _body(1)
        first = await client.post('/webhooks/first', data=body,
                                  headers=standard_webhook_headers(SECRET, 'wake-f1', body))
        assert (await first.json())['status'] == 'coalesced'
        authority = _authority(adapter)
        assert await async_wait_until(lambda: len(_rows(authority)) == 1, timeout=10,
                                      what="the first route's admission to commit")
        # Route B's lane is idle even though route A's run for the same entity is live — a
        # shared lane key would answer ``queued`` here and share the session.
        second = await client.post('/webhooks/second', data=body,
                                   headers=standard_webhook_headers(SECRET, 'wake-s1', body))
        assert second.status == 202
        assert (await second.json())['status'] == 'coalesced'
        assert await async_wait_until(lambda: len(_rows(authority)) == 2, timeout=10,
                                      what="the second route's admission to commit")
        rows = _rows(authority)
        assert rows[0]['target_session_id'] != rows[1]['target_session_id']
        assert _chat_id(rows[0]) == _WebhookDeliveryIdentity.from_parts(
            None, 'first', 'single-flight|first|1|gen:0').session_chat_id
        assert _chat_id(rows[1]) == _WebhookDeliveryIdentity.from_parts(
            None, 'second', 'single-flight|second|1|gen:0').session_chat_id


@pytest.mark.asyncio
async def test_flag_off_keeps_per_delivery_sessions():
    """(f) Without ``single_flight`` each delivery still gets its own session."""
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={'secret': SECRET, 'routes': {
        'fixture': {'prompt': 'wake for issue {issue.number}'}}}))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        await _post(client, _body(1, 'first'), 'wake-1')
        await _post(client, _body(1, 'second'), 'wake-2')
        authority = _authority(adapter)
        assert await async_wait_until(lambda: len(_rows(authority)) == 2, timeout=10,
                                      what='both admissions to commit')
        rows = _rows(authority)
        assert rows[0]['target_session_id'] != rows[1]['target_session_id']
        assert _chat_id(rows[0]) != _chat_id(rows[1])


@pytest.mark.asyncio
async def test_full_queue_refuses_and_releases(monkeypatch):
    """A parked queue at capacity answers 429 and releases the delivery, so a resend is processed."""
    import gateway.platforms.webhook_single_flight as single_flight
    monkeypatch.setattr(single_flight, '_PARKED_MAX', 1)
    adapter = WebhookAdapter(_config())
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        await _post(client, _body(1), 'wake-a1')
        authority = _authority(adapter)
        assert await async_wait_until(lambda: len(_rows(authority)) == 1, timeout=10,
                                      what='the first admission to commit')
        queued = await _post(client, _body(1, 'second'), 'wake-a2')
        assert (await queued.json())['status'] == 'queued'
        full = await _post(client, _body(1, 'third'), 'wake-a3')
        assert full.status == 429, await full.text()
        # The queue is still full while wake-a2 holds the only slot — a resend is refused again,
        # never answered "duplicate" (the receipt was released).
        assert (await _post(client, _body(1, 'third'), 'wake-a3')).status == 429
        await _settle(authority, _rows(authority)[0]['target_session_id'])
        assert await async_wait_until(lambda: len(_rows(authority)) == 2, timeout=10,
                                      what='the parked admission to commit')
        # Slot drained: the same delivery id parks instead of answering "duplicate".
        resent = await _post(client, _body(1, 'third'), 'wake-a3')
        assert resent.status == 202
        assert (await resent.json())['status'] == 'queued'
