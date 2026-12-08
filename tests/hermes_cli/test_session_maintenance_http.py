"""Legacy bulk maintenance must exclude the real gateway owner reservation."""
import httpx
import pytest
from fastapi import FastAPI

from gateway.runtime_ownership import ProfileOwnership
from hermes_cli.web_routers.sessions import manage_router
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session


@pytest.mark.asyncio
async def test_maintenance_routes_refuse_live_owner_without_changing_rows(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    app = FastAPI()
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'ended-empty', 'cli', end_reason='complete')
        before = session_row(store, 'ended-empty')
        owner = ProfileOwnership()
        owner.reserve([tmp_path])
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                # A held lock without a control socket reads as a starting owner: routes that hand
                # over to the gateway answer a retryable 503; offline-only owner-backfill keeps 409.
                for method, path, body, expected_status in [
                        ('POST', 'bulk-delete', {'ids': ['ended-empty']}, 503),
                        ('DELETE', 'empty', None, 503),
                        ('POST', 'owner-backfill', {}, 409),
                        ('POST', 'prune', {'older_than_days': 1}, 503)]:
                    response = await client.request(method, '/api/sessions/' + path, json=body)
                    assert response.status_code == expected_status, (path, response.text)
                    detail = response.json()['detail']
                    assert 'maintenance' in detail.lower()
                    if expected_status == 503:
                        assert detail.startswith('owner_unavailable: starting: ')
                    assert session_row(store, 'ended-empty') == before
        finally:
            owner.close()


@pytest.mark.asyncio
async def test_exclusive_offline_maintenance_preserves_bulk_behavior(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    app = FastAPI()
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'parent', 'cli')
        seed_session(store, 'child', 'cli', parent_session_id='parent')
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
            result = await client.post('/api/sessions/bulk-delete', json={'ids': ['parent', 'absent']})
            assert result.status_code == 200, result.text
            assert result.json() == {'ok': True, 'deleted': 1, 'skipped_active': []}
            assert session_row(store, 'parent') is None
            assert session_row(store, 'child')['parent_session_id'] is None
