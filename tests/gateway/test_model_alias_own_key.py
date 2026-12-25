"""A ``/model`` pick of an alias with its own address sends the alias's key there, however the alias names it, and never
the key of the profile the chat runs in."""
import json
from types import SimpleNamespace

import pytest

ALIAS_URL, PROFILE_URL = 'http://127.0.0.2:9/v1', 'http://127.0.0.1:9/v1'
PROFILE_KEYS = {'inline-reference': {'api_key': '${PROFILE_KEY}'}, 'inline': {'api_key': 'profile-inline'},
                'key_env': {'key_env': 'PROFILE_KEY'}}
ALIAS_KEYS = {'reference': ({'api_key': '${ALIAS_KEY}'}, 'alias-real'), 'key_env': ({'key_env': 'ALIAS_KEY'}, 'alias-real'),
              'inline': ({'api_key': 'alias-inline'}, 'alias-inline'), 'no-key': ({}, 'no-key-required')}


@pytest.mark.asyncio
@pytest.mark.parametrize('alias', ALIAS_KEYS)
@pytest.mark.parametrize('profile', PROFILE_KEYS)
async def test_a_picked_alias_uses_its_own_key(monkeypatch, profile, alias):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.run_turn_prepare import GatewayTurnPrepareMixin
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_policy import policy_for_source, policy_scope
    from hermes_constants import get_hermes_home
    from tests.fixtures.storage_read import session_row
    alias_key, expected = ALIAS_KEYS[alias]
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / 'config.yaml').write_text(json.dumps({
        'model': {'provider': 'custom', 'default': 'm', 'base_url': PROFILE_URL, **PROFILE_KEYS[profile]},
        'model_aliases': {'fast': {'model': 'x', 'provider': 'custom', 'base_url': ALIAS_URL, **alias_key}}}))
    monkeypatch.setattr(run, '_hermes_home', home)
    monkeypatch.setenv('PROFILE_KEY', 'profile-real')
    monkeypatch.setenv('ALIAS_KEY', 'alias-real')
    store = SessionStore(home / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None, _evict_cached_agent=lambda route: None,
                             _set_session_reasoning_override=lambda route, value: None, _handle_message=None,
                             _peek_session_state=lambda key: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    runner._resolve_session_agent_runtime = (
        lambda **kw: GatewayTurnPrepareMixin._resolve_session_agent_runtime(runner, **kw))
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id='i')
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})

    async def call(method, **params):
        reply = await owner.dispatch({'id': 1, 'method': method, 'params': params})
        assert 'result' in reply, reply
        return reply['result']

    async def pick(model):
        row = session_row(authority.persistence, sid)
        await call('session.mutate', session_id=sid, operation='model', payload={'model': model}, request_id=f'pick-{model}',
                   expected_revision=row['runtime_revision'], expected_generation=row['runtime_generation'])

    def route():
        source = authority.sessions[sid].source
        with policy_scope(policy_for_source(runner, source), authority=authority):
            model, runtime = runner._resolve_session_agent_runtime(source=source)
        return model, runtime.get('base_url'), runtime.get('api_key')
    try:
        sid = (await call('session.create', source='gui', cwd=str(home), request_id='create'))['session_id']
        assert route()[:2] == ('m', PROFILE_URL)
        await pick('fast')
        assert route() == ('x', ALIAS_URL, expected)
        receipt = json.dumps(authority.persistence.bindings.receipt(sid).policy)
        assert not any(key in receipt for key in ('alias-real', 'alias-inline', 'profile-real', 'profile-inline'))
    finally:
        await owner.close()
        store.close_all_db_handles()
