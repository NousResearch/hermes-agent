"""``include_internal`` adds the machine-source rows the human picker omits, read-only."""
from types import SimpleNamespace

import pytest
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.mark.asyncio
async def test_stored_picker_include_internal_lists_machine_rows_without_adopting(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    for sid, source in [('human-cli', 'cli'), ('kanban-run', 'kanban'), ('tool-run', 'tool'),
                        ('oneshot-run', 'oneshot'), ('api-run', 'api_server')]:
        seed_session(db, sid, source, model='m', cwd=str(tmp_path), end_reason='cli_exit')
        seed_messages(db, sid, {'role': 'user', 'content': sid + ' question'},
                      {'role': 'assistant', 'content': sid + ' answer'})
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    native = AuthorityConnection(authority, object(), {'provider': 'local', 'user_id': 'native',
        'profile_id': str(tmp_path), 'instance_id': 'owner'})

    async def listing(connection, **params):
        return await connection.dispatch({'id': 1, 'method': 'session.list', 'params': params})

    before = raw_holder_changes(db)
    assert {r['id'] for r in (await listing(native, scope='stored'))['result']['sessions']} == {'human-cli'}
    result = await listing(native, scope='stored', include_internal=True)
    assert 'result' in result, result
    rows = {r['id']: r for r in result['result']['sessions']}
    assert set(rows) == {'human-cli', 'kanban-run', 'tool-run', 'oneshot-run', 'api-run'}
    assert all(not row['running'] for row in rows.values())
    assert rows['kanban-run']['source'] == 'kanban' and rows['api-run']['source'] == 'api_server'
    # A listing never adopts: no live session, no write to the store.
    assert authority.sessions == {}
    assert raw_holder_changes(db) == before


@pytest.mark.asyncio
async def test_stored_picker_include_internal_validation(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    native = AuthorityConnection(authority, object(), {'provider': 'local', 'user_id': 'native',
        'profile_id': str(tmp_path), 'instance_id': 'owner'})

    async def listing(connection, **params):
        return await connection.dispatch({'id': 1, 'method': 'session.list', 'params': params})

    assert 'error' in await listing(native, include_internal=True)  # only valid with scope='stored'
    assert 'error' in await listing(native, scope='live', include_internal=True)
    assert 'error' in await listing(native, scope='stored', include_internal='yes')  # must be a bool


def raw_holder_changes(db):
    from tests.fixtures.storage_holder import raw_holder
    return raw_holder(db)._conn.total_changes
