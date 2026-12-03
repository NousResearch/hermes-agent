"""Canonical /model --global persists only explicit, committed selections (#145100)."""
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.fixtures.storage_read import session_row

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')


@pytest_asyncio.fixture
async def model_owner(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from hermes_cli import model_cost_guard, model_switch
    from hermes_cli.config import read_user_config_raw

    home = tmp_path / 'owned'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    path = home / 'config.yaml'
    path.write_text(json.dumps({'model': {'default': 'original', 'provider': 'custom',
                                         'base_url': 'http://127.0.0.1:9/v1'},
                               'agent': {'max_turns': 7}}))
    monkeypatch.setattr(run, '_load_gateway_config', lambda *a: read_user_config_raw(path))
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=True, new_model=k['raw_input'], target_provider='custom',
        base_url='http://127.0.0.1:9/v1'))
    monkeypatch.setattr(model_cost_guard, 'expensive_model_warning', lambda model, **k: (
        model_cost_guard.ExpensiveModelWarning(model, 'custom', None, None, 'test', 'Confirm expensive model')
        if model.startswith('pricey') else None))
    store = SessionStore(home / 'sessions', GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _resolve_session_agent_runtime=lambda **k: ('original', {}))
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = SessionAuthority(runner, profile_id=str(home), instance_id='owner', persistence=db,
                                 epoch=db.runtime.begin_epoch(instance_id='owner'))
    connection = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, connection.actor, dict(
        request_id='create', source='cli', cwd=str(tmp_path), model='original', toolsets=[]))

    async def pick(payload, request_id='pick', **fences):
        row = session_row(db, ref.session_id)
        return await connection.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': request_id, 'operation': 'model', 'payload': payload,
            'expected_revision': row['runtime_revision'], 'expected_generation': row['runtime_generation'],
            **fences}})

    yield SimpleNamespace(pick=pick, path=path, db=db, ref=ref, authority=authority, connection=connection)
    await connection.close()
    live = authority.sessions.get(ref.session_id)
    if live is not None and live.task is not None:
        await live.task
    store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('scope', ['global', 'session', None])
async def test_only_explicit_global_model_pick_changes_profile_default(model_owner, scope):
    owner = model_owner
    before = owner.path.read_bytes()
    payload = {'model': 'switched', **({'scope': scope} if scope else {})}
    response = await owner.pick(payload)
    assert 'result' in response, response
    assert response['result']['model'] == 'switched'
    assert session_row(owner.db, owner.ref.session_id)['model'] == 'switched'
    if scope == 'global':
        from hermes_cli.config import read_user_config_raw
        config = read_user_config_raw(owner.path)
        assert config['model']['default'] == 'switched'
        assert config['model']['provider'] == 'custom'
        assert config['agent'] == {'max_turns': 7}
    else:
        assert owner.path.read_bytes() == before


@pytest.mark.asyncio
async def test_global_confirmation_and_stale_revision_do_not_write_config(model_owner):
    owner = model_owner
    before = owner.path.read_bytes()
    row = session_row(owner.db, owner.ref.session_id)
    response = await owner.pick({'model': 'pricey', 'scope': 'global'})
    assert response['result']['status'] == 'confirmation_required', response
    assert owner.path.read_bytes() == before
    response = await owner.pick({'model': 'switched', 'scope': 'global'},
                                expected_revision=row['runtime_revision'] + 1)
    assert response['error']['data']['reason'] == 'revision_conflict', response
    assert owner.path.read_bytes() == before
    response = await owner.pick({'model': 'pricey', 'scope': 'global',
                                 'confirm': (await owner.pick({'model': 'pricey', 'scope': 'global'}))['result']['confirm']})
    assert response['result']['model'] == 'pricey', response
    from hermes_cli.config import read_user_config_raw
    assert read_user_config_raw(owner.path)['model']['default'] == 'pricey'


@pytest.mark.asyncio
async def test_replaying_global_selection_does_not_overwrite_a_newer_default(model_owner):
    owner = model_owner
    row = session_row(owner.db, owner.ref.session_id)
    payload = {'model': 'switched', 'scope': 'global'}
    first = await owner.pick(payload)
    assert first['result']['model'] == 'switched', first
    later = await owner.pick({'model': 'newer', 'scope': 'global'}, request_id='newer')
    assert later['result']['model'] == 'newer', later
    before = owner.path.read_bytes()
    replay = await owner.pick(payload, expected_revision=row['runtime_revision'],
                              expected_generation=row['runtime_generation'])
    assert replay['result'] == first['result'], replay
    assert owner.path.read_bytes() == before


@pytest.mark.asyncio
async def test_global_selection_writes_owning_profile_not_ambient_home(model_owner, tmp_path, monkeypatch):
    owner = model_owner
    foreign = tmp_path / 'foreign'
    foreign.mkdir()
    path = foreign / 'config.yaml'
    path.write_text('model: {default: unrelated, provider: custom}\n')
    before = path.read_bytes()
    monkeypatch.setenv('HERMES_HOME', str(foreign))
    response = await owner.pick({'model': 'switched', 'scope': 'global'})
    assert response['result']['model'] == 'switched', response
    from hermes_cli.config import read_user_config_raw
    assert read_user_config_raw(owner.path)['model']['default'] == 'switched'
    assert path.read_bytes() == before


@pytest.mark.asyncio
async def test_global_save_failure_reports_that_only_the_session_changed(model_owner, monkeypatch):
    from hermes_cli import model_switch
    owner = model_owner
    before = owner.path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError('simulated unwritable config')

    monkeypatch.setattr(model_switch, 'persist_model_selection', fail)
    response = await owner.pick({'model': 'switched', 'scope': 'global'})
    assert response['error']['data']['reason'] == 'storage_unavailable', response
    assert 'session model changed' in response['error']['data']['detail'].lower(), response
    assert owner.path.read_bytes() == before
    assert session_row(owner.db, owner.ref.session_id)['model'] == 'switched'


@pytest.mark.asyncio
async def test_unavailable_config_backend_is_reported_without_stopping_owner(model_owner, monkeypatch):
    from gateway.session_mutation_model import persist_global_selection
    from hermes_cli import model_switch
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from persistence.core.errors import AuthorityRefusal

    def unavailable(*args, **kwargs):
        raise ConfigBackendUnavailable('backend unavailable')

    monkeypatch.setattr(model_switch, 'persist_model_selection', unavailable)
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        persist_global_selection(model_owner.authority, None)


@pytest.mark.asyncio
async def test_global_selection_does_not_serialize_resolved_probe_credentials(model_owner, monkeypatch):
    from hermes_cli import model_switch
    owner = model_owner
    secret = 'probe-credential-must-stay-owner-private'
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=True, new_model=k['raw_input'], target_provider='custom',
        base_url='http://127.0.0.1:9/v1', api_key=secret))
    response = await owner.pick({'model': 'switched', 'scope': 'global'})
    assert response['result']['model'] == 'switched', response
    assert secret not in json.dumps(response)
    assert secret not in owner.path.read_text()
    raw = b''.join(path.read_bytes() for path in owner.path.parent.glob('state.db*'))
    assert secret.encode() not in raw


@pytest.mark.asyncio
async def test_new_session_inherits_saved_global_selection(model_owner):
    from gateway.session_local import create_local_session
    owner = model_owner
    response = await owner.pick({'model': 'switched', 'scope': 'global'})
    assert response['result']['model'] == 'switched', response
    fresh = create_local_session(owner.authority, owner.connection.actor, {
        'request_id': 'after-global', 'source': 'cli', 'cwd': str(owner.path.parent), 'toolsets': []})
    assert session_row(owner.db, fresh.session_id)['model'] == 'switched'
