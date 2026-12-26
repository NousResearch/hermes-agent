"""Maintenance view of queued and stuck (``unknown``) turns on the session authority."""
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.session_authority import SessionAuthority
from gateway.session_contract import AdmissionReceipt, SessionRef
from gateway.session_maintenance import discard_stuck_turn, maintenance_snapshot
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

KEY = 'maintenance-api-secret'


@pytest.fixture
def owned(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    db = storage_handle(tmp_path)
    runner = SimpleNamespace(_draining=False)
    epoch = db.runtime.begin_epoch(instance_id='maint-test')
    authority = SessionAuthority(runner, profile_id='default', instance_id='maint-test',
                                 epoch=epoch, persistence=db)
    seed_session(db, 'maint-session', 'api_server', title='Wedged chat')
    # A live entry with the pieces the pending read touches; the turn queue itself is durable.
    authority.sessions['maint-session'] = SimpleNamespace(
        event_stream=SimpleNamespace(lock=threading.Lock()), shown={}, settling={})
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={'key': KEY}))
    adapter.gateway_runner = SimpleNamespace(session_authority=authority)
    yield adapter, db, authority


def _stuck_turn(db, epoch, session_id='maint-session'):
    first, _ = db.admissions.admit(epoch=epoch, principal_id='user', session_id=session_id,
                                  request_id='req-stuck', payload={'text': 'first, lost turn'})
    claimed = db.admissions.claim(epoch=epoch, session_id=session_id)
    assert claimed.admission_id == first.admission_id
    assert db.admissions.mark_unknown(epoch=epoch, admission_id=claimed.admission_id,
                                      generation=claimed.generation) == 'unknown'
    return first, claimed


def _routes(adapter):
    app = web.Application()
    app.router.add_get('/api/sessions/maintenance', adapter._handle_session_maintenance)
    app.router.add_post('/api/sessions/{session_id}/admissions/{admission_id}/discard',
                        adapter._handle_discard_stuck_turn)
    return app


def test_snapshot_lists_queued_and_stuck_turns(owned):
    _, db, authority = owned
    first, claimed = _stuck_turn(db, authority.epoch)
    follower, _ = db.admissions.admit(epoch=authority.epoch, principal_id='user',
                                      session_id='maint-session', request_id='req-follower',
                                      payload={'text': 'runs after the lost one'})
    snapshot = maintenance_snapshot(authority)
    assert [row['session_id'] for row in snapshot['sessions']] == ['maint-session']
    entry = snapshot['sessions'][0]
    assert entry['title'] == 'Wedged chat'
    assert (entry['queued'], entry['stuck']) == (1, 1)
    stuck = entry['admissions'][0]
    assert stuck['admission_id'] == first.admission_id
    assert stuck['short_id'] == first.admission_id[:8]
    assert stuck['execution_generation'] == claimed.generation
    assert stuck['text'] == 'first, lost turn'
    assert follower  # the follower is queued, not listed as stuck


def test_snapshot_omits_sessions_with_nothing_waiting(owned):
    _, _, authority = owned
    assert maintenance_snapshot(authority) == {'sessions': []}


def _run(coro):
    import asyncio
    return asyncio.run(coro)


def test_discard_route_reuses_the_authority_resolution(owned):
    adapter, db, authority = owned
    first, claimed = _stuck_turn(db, authority.epoch)
    receipt = AdmissionReceipt(first.admission_id, SessionRef('default', 'maint-session'),
                               first.seq, 'terminal', 'interrupted', authority.epoch, claimed.generation)
    authority.resolve_unknown = AsyncMock(return_value=receipt)

    async def case():
        async with TestClient(TestServer(_routes(adapter))) as client:
            reply = await client.post(
                f'/api/sessions/maint-session/admissions/{first.admission_id}/discard',
                headers={'Authorization': f'Bearer {KEY}'})
            assert reply.status == 200, await reply.text()
            assert (await reply.json())['ok'] is True

    _run(case())
    authority.resolve_unknown.assert_awaited_once()
    actor, ref, admission_id, generation = authority.resolve_unknown.await_args.args
    assert actor.profile_id == 'default' and 'session:control' in actor.capabilities
    assert ref == SessionRef('default', 'maint-session')
    assert (admission_id, generation) == (first.admission_id, claimed.generation)


def test_discard_route_refuses_a_queued_turn(owned):
    adapter, db, authority = owned
    row, _ = db.admissions.admit(epoch=authority.epoch, principal_id='user',
                                 session_id='maint-session', request_id='req-queued',
                                 payload={'text': 'still queued'})
    authority.resolve_unknown = AsyncMock()

    async def case():
        async with TestClient(TestServer(_routes(adapter))) as client:
            reply = await client.post(
                f'/api/sessions/maint-session/admissions/{row.admission_id}/discard',
                headers={'Authorization': f'Bearer {KEY}'})
            assert reply.status == 409, await reply.text()
            assert (await reply.json())['error']['code'] == 'stale_generation'

    _run(case())
    authority.resolve_unknown.assert_not_awaited()


def test_maintenance_routes_require_auth(owned):
    adapter, _, _ = owned

    async def case():
        async with TestClient(TestServer(_routes(adapter))) as client:
            assert (await client.get('/api/sessions/maintenance')).status == 401
            assert (await client.post(
                '/api/sessions/maint-session/admissions/nope/discard')).status == 401

    _run(case())


def test_discard_requires_the_authority(owned):
    adapter, _, _ = owned
    adapter.gateway_runner = SimpleNamespace(session_authority=None)

    async def case():
        async with TestClient(TestServer(_routes(adapter))) as client:
            reply = await client.post('/api/sessions/maint-session/admissions/nope/discard',
                                      headers={'Authorization': f'Bearer {KEY}'})
            assert reply.status == 503
            assert (await reply.json())['error']['code'] == 'authority_unavailable'

    _run(case())
