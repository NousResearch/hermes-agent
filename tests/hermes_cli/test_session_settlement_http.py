"""Real session HTTP routes, mutation authority and SQLite attention receipts (#88549)."""
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from gateway.session_authority import LiveSession, SessionAuthority
from hermes_cli import web_server
from hermes_cli.web_routers.sessions import list_router, manage_router
from persistence.sqlite._holder import StoreHolder
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.mark.asyncio
@pytest.mark.parametrize('composed', [False, True], ids=['standalone', 'composed-authority'])
async def test_settlement_http_roundtrip_commits_real_sqlite_and_survives_reload(tmp_path, monkeypatch, composed):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(web_server, '_SESSION_TOKEN', 'synthetic-settlement-token')
    app = FastAPI()
    app.include_router(list_router)
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'route-thread', 'cli', title='Synthetic handled work')
        seed_messages(store, 'route-thread', {'role': 'assistant', 'content': 'Synthetic result'})
        path = raw_holder(store).db_path
        if composed:
            epoch = store.runtime.begin_epoch(instance_id='synthetic-owner')
            authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(tmp_path),
                instance_id='synthetic-owner', epoch=epoch, persistence=storage_handle(tmp_path))
            authority.sessions['route-thread'] = LiveSession(None, 'synthetic-route')
            app.state.session_authority = authority
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            url = '/api/sessions/route-thread'
            body = {'request_id': 'settle', 'expected_revision': 0, 'settled': True}
            assert (await client.patch(url, json=body)).status_code == 401
            client.headers['Authorization'] = 'Bearer synthetic-settlement-token'
            snapshot = await client.get(url + '/mutation-snapshot')
            assert snapshot.status_code == 200, snapshot.text
            assert snapshot.json()['runtime_revision'] == 0
            settled = await client.patch(url, json=body)
            assert settled.status_code == 200, settled.text
            assert settled.json()['settled'] is True
            durable = session_row(store, 'route-thread')
            assert durable['settled_at'] > 0 and not durable['archived']
            assert durable['runtime_revision'] == 1
            assert (await client.patch(url, json=body)).json() == settled.json()
            detail = await client.get(url)
            assert detail.status_code == 200, detail.text
            assert detail.json()['settled_at'] == durable['settled_at']
            activity = detail.json()['last_active']
            listing = await client.get('/api/sessions', params={'min_messages': 0})
            assert listing.status_code == 200, listing.text
            listed = next(row for row in listing.json()['sessions'] if row['id'] == 'route-thread')
            assert listed['settled_at'] == durable['settled_at']
            metadata = await client.patch(url, json={'request_id': 'title', 'expected_revision': 1, 'title': 'Synthetic renamed work'})
            assert metadata.status_code == 200, metadata.text
            assert session_row(store, 'route-thread')['settled_at'] == durable['settled_at']
            refused = await client.patch(url, json={'request_id': 'stale-restore', 'expected_revision': 0, 'settled': False})
            assert (refused.status_code, refused.json()['detail']) == (409, 'revision_conflict')
            assert session_row(store, 'route-thread')['settled_at'] == durable['settled_at']
            restored = await client.patch(url, json={'request_id': 'restore', 'expected_revision': 2, 'settled': False})
            assert restored.status_code == 200, restored.text
            assert restored.json()['settled'] is False
            reloaded = await client.get(url)
            assert reloaded.json()['settled_at'] is None
            assert reloaded.json()['settlement_active_at'] > 0
            assert reloaded.json()['last_active'] == activity
            active_list = await client.get('/api/sessions', params={'min_messages': 0})
            assert active_list.status_code == 200, active_list.text
            active_row = next(row for row in active_list.json()['sessions'] if row['id'] == 'route-thread')
            assert active_row['settled_at'] is None
            assert active_row['settlement_active_at'] == reloaded.json()['settlement_active_at']
            assert active_row['last_active'] == activity
    peer = StoreHolder(path)
    try:
        row = peer._read_one('SELECT settled_at,settlement_active_at,archived,title FROM sessions WHERE id=?', ('route-thread',))
        assert row['settled_at'] is None and row['settlement_active_at'] > 0
        assert not row['archived'] and row['title'] == 'Synthetic renamed work'
    finally:
        peer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('composed', [False, True], ids=['standalone', 'composed-authority'])
@pytest.mark.parametrize('change', ['pin', 'read-result', 'explicit-return', 'unchanged'])
async def test_automatic_settle_checks_owner_state_even_when_snapshot_revision_is_current(tmp_path, monkeypatch, change, composed):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(web_server, '_SESSION_TOKEN', 'synthetic-settlement-token')
    app = FastAPI()
    app.include_router(list_router)
    app.include_router(manage_router)
    old = time.time() - 20 * 86400
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'stale-renderer', 'cli')
        if composed:
            epoch = store.runtime.begin_epoch(instance_id='synthetic-owner')
            authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(tmp_path),
                instance_id='synthetic-owner', epoch=epoch, persistence=storage_handle(tmp_path))
            authority.sessions['stale-renderer'] = LiveSession(None, 'synthetic-route')
            app.state.session_authority = authority
        seed_messages(store, 'stale-renderer', {'role': 'assistant', 'content': 'Synthetic handled result', 'timestamp': old})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost',
            headers={'Authorization': 'Bearer synthetic-settlement-token'}) as client:
            url = '/api/sessions/stale-renderer'
            observed = (await client.get(url)).json()['last_active']
            if change == 'read-result':
                seed_messages(store, 'stale-renderer', {'role': 'assistant', 'content': 'Synthetic fresh result'})
                store.sessions.set_read('stale-renderer')
            elif change in {'pin', 'explicit-return'}:
                remote = {'pinned': True} if change == 'pin' else {'settled': False}
                reply = await client.patch(url, json={'request_id': 'remote-intent', 'expected_revision': 0, **remote})
                assert reply.status_code == 200, reply.text
            snapshot = (await client.get(url + '/mutation-snapshot')).json()
            response = await client.patch(url, json={'request_id': 'automatic',
                'expected_revision': snapshot['runtime_revision'], 'settled': True, 'auto_settle_before': observed})
            if change == 'unchanged':
                assert response.status_code == 200, response.text
                assert session_row(store, 'stale-renderer')['settled_at'] > 0
            else:
                assert (response.status_code, response.json().get('detail')) == (409, 'session_busy'), response.text
                assert session_row(store, 'stale-renderer')['settled_at'] is None
            listing = await client.get('/api/sessions', params={'min_messages': 0})
            listed = next(row for row in listing.json()['sessions'] if row['id'] == 'stale-renderer')
            assert bool(listed['settled_at']) is (change == 'unchanged')
            assert listed['pinned'] is (change == 'pin')
