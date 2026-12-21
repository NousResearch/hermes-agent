"""The canonical dispatcher speaks only the declared wire contract (``tui_gateway/contracts``)."""
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_group_controls import GROUP_METHODS
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tui_gateway.contracts.registry import CANONICAL_METHODS, METHODS


@pytest.fixture
def owner(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id='owned',
                                     instance_id='current', epoch=epoch, persistence=db)
        authority.sessions['s'] = LiveSession(None, 'route')
        yield AuthorityConnection(authority, object(), {'user_id': 'owner'}), db


def test_every_canonical_verb_has_a_declared_contract(owner):
    """Each name the authority answers is a ``METHODS`` (shared with the sidecar) or
    ``CANONICAL_METHODS`` declaration, so it is rendered into the generated TypeScript and
    OpenRPC; and no canonical declaration outlives its handler."""
    connection, _ = owner
    served = set(connection.handlers()) | set(GROUP_METHODS) | {'profiles.list'}
    assert sorted(served - set(METHODS) - set(CANONICAL_METHODS)) == []
    assert sorted(set(CANONICAL_METHODS) - served) == []


@pytest.mark.asyncio
async def test_declared_params_gate_canonical_verbs_before_their_handlers(owner):
    """An unknown or missing key is ``4001 invalid_params`` naming the field, including verbs
    whose handlers only ``.get`` their keys; a well-formed call is unaffected."""
    connection, db = owner
    revision = db.sessions.get('s').runtime_revision
    mutate = {'session_id': 's', 'request_id': 'r1', 'expected_revision': revision,
              'operation': 'rename', 'payload': {'title': 'Declared'}}
    try:
        for method, params, field in (
                ('prompt.receipt', {'session_id': 's', 'admission_id': 'a', 'bogus': 1}, 'bogus'),
                ('prompt.cancel', {'session_id': 's', 'bogus': 1}, 'bogus'),
                ('session.mutate', {**mutate, 'expected_revison': revision}, 'expected_revison')):
            response = await connection.dispatch({'id': 1, 'method': method, 'params': params})
            assert response['error']['code'] == 4001, (method, response)
            assert response['error']['data']['reason'] == 'invalid_params'
            assert field in response['error']['data']['fields'], (method, response)
        applied = await connection.dispatch({'id': 2, 'method': 'session.mutate', 'params': mutate})
        CANONICAL_METHODS['session.mutate'].result.model_validate(applied['result'])
        assert db.sessions.get('s').title == 'Declared'
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_account_usage_accepts_target_profile_in_the_real_canonical_dispatch(tmp_path, monkeypatch):
    """Desktop's targetProfile route reaches the target owner without opening the param set."""
    from tui_gateway.contracts.registry import canonical_param_problems

    root = tmp_path / 'root'
    target_home = root / 'profiles' / 'target'
    target_home.mkdir(parents=True)
    monkeypatch.setenv('HERMES_HOME', str(root))
    monkeypatch.setattr('hermes_cli.profiles._get_default_hermes_home', lambda: root)

    with open_persistence(profile_scope(home=root)) as launch_db, \
            open_persistence(profile_scope(home=target_home)) as target_db:
        runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False))
        launch = SessionAuthority(runner, profile_id=str(root), instance_id='launch',
                                  epoch=launch_db.runtime.begin_epoch(instance_id='launch'), persistence=launch_db)
        target = SessionAuthority(runner, profile_id=str(target_home), instance_id='target',
                                  epoch=target_db.runtime.begin_epoch(instance_id='target'), persistence=target_db)
        runner.session_authorities = [launch, target]
        for authority, db in ((launch, launch_db), (target, target_db)):
            seed_session(db, 's', 'test')
            authority.sessions['s'] = LiveSession(None, 'route')
        connection = AuthorityConnection(
            launch, object(), {'user_id': 'owner', 'profile_scope': 'host'})
        seen = []

        def handlers(owner):
            async def account_usage(ref, params):
                seen.append((owner.authority, ref, params))
                return {'lines': [], 'nous_route': False}

            return {'session.account_usage': account_usage}

        monkeypatch.setattr(AuthorityConnection, 'handlers', handlers)
        params = {'session_id': 's', 'profile': 'target'}
        try:
            response = await connection.dispatch({
                'id': 1, 'method': 'session.account_usage', 'params': params})

            contract = CANONICAL_METHODS['session.account_usage']
            assert canonical_param_problems(contract, params) == []
            assert response == {'jsonrpc': '2.0', 'id': 1,
                                'result': {'lines': [], 'nous_route': False}}, response
            assert len(seen) == 1
            authority, ref, handled_params = seen[0]
            assert authority is target
            assert (ref.profile_id, ref.session_id) == (str(target_home), 's')
            assert handled_params == params

            rejected = await connection.dispatch({
                'id': 2, 'method': 'session.account_usage',
                'params': {**params, 'unrelated': True}})
            assert rejected['error']['code'] == 4001, rejected
            assert rejected['error']['data']['reason'] == 'invalid_params'
            assert rejected['error']['data']['fields'] == ['unrelated']
            assert len(seen) == 1
        finally:
            await connection.close()
