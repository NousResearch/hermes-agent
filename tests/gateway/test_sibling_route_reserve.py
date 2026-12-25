"""A host-scoped connection's sibling route follows the profile's current authority."""
import sys
from pathlib import Path

import pytest

from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner
from tests.gateway.test_ticket_profile_scope import _Transport
from persistence_assembly import close_stores_under


def _link(link, target):
    """*link* as a folder link to *target*; a junction on Windows, which needs no privilege."""
    if sys.platform == 'win32':
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.asyncio
async def test_sibling_route_rebinds_after_the_profile_is_unserved_and_served_again(tmp_path, monkeypatch):
    """The Desktop's shared socket routed ``profile=beta`` once; beta is then removed and hot-served
    again (a new authority). The cached sibling connection must not keep routing to the retired
    authority, which refuses every admission for the rest of the socket's life."""
    from gateway.run_runtime import initialize_gateway_runtime, serve_profile_runtime, unserve_profile_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import authority_for_profile_id, owner_scope
    from gateway.session_controls import AuthorityConnection
    root, homes = _reserve_homes(tmp_path, monkeypatch)
    process_ownership.reserve([home for _, home in homes])
    beta_home = homes[2][1]
    retired, connection, runner = [], None, None
    try:
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        store = runner.session_ticket_store
        ticket = store.mint(profile_id=str(root.resolve()), subject='uid:desk', purpose='interactive', scope='host')
        grant = store.redeem(ticket, profile_id=None, purpose='interactive')
        launch = authority_for_profile_id(runner, grant['profile_id'])
        identity = {'user_id': grant['subject'], 'provider': 'local', 'profile_id': grant['profile_id'],
                    'instance_id': grant['instance_id'], 'capabilities': grant['capabilities'],
                    'native_bootstrap': True, 'profile_scope': 'host'}
        with owner_scope(launch):
            connection = AuthorityConnection(launch, _Transport(), identity, operator=True)

        async def create():
            with owner_scope(launch):
                return await connection.dispatch({'id': 1, 'method': 'session.create', 'params': {
                    'profile': 'beta', 'request_id': f'c{len(retired)}', 'source': 'cli', 'cwd': str(tmp_path), 'model': 'm',
                    'toolsets': []}})
        assert 'result' in await create()
        old = runner.session_authorities.for_home(beta_home)
        assert await unserve_profile_runtime(runner, beta_home) is True
        runner._profile_adapters.pop('beta', None)  # as GatewayRunner._unserve_profile does
        retired.append(old)
        new = await serve_profile_runtime(runner, 'beta', beta_home)
        assert new is not old
        reply = await create()
        assert 'result' in reply, f'the socket still routes beta to its retired authority: {reply}'
        assert reply['result']['session_id'] in new.sessions
    finally:
        if connection is not None:
            with owner_scope(connection.authority):
                await connection.close()
        for authority in [*retired, *(getattr(runner, 'session_authorities', None) or [])]:
            close_stores_under(authority.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(Path(home))


@pytest.mark.asyncio
@pytest.mark.parametrize('scope, linked', [('host', False), ('host', True), ('profile', False)],
                         ids=['host', 'host-linked-folder', 'profile'])
async def test_a_socket_opened_on_the_profile_itself_follows_it_to_its_new_owner(tmp_path, monkeypatch, scope, linked):
    """The Desktop's window was opened on beta, so its own socket is attached to beta's owner. Beta
    leaves this gateway and comes back: the socket reaches the new owner, whether or not the frame
    names the profile, and the other profiles on it are served all along. A ticket for one profile
    is a grant from the owner that ended, and stays refused. ``profiles/beta`` may be a link to a
    folder of another name."""
    from gateway.run_runtime import initialize_gateway_runtime, serve_profile_runtime, unserve_profile_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection
    root, homes = _reserve_homes(tmp_path, monkeypatch)
    if linked:
        _link(homes[2][1], homes[2][1].rename(tmp_path / 'beta-data'))
    process_ownership.reserve([home for _, home in homes])
    other, beta_home = homes[1][0], homes[2][1]
    retired, connection, runner, sent = [], None, None, []
    try:
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        first = runner.session_authorities.for_home(beta_home)
        identity = {'user_id': 'uid:desk', 'provider': 'local', 'profile_id': first.profile_id,
                    'instance_id': first.instance_id, 'native_bootstrap': True, 'profile_scope': scope}
        with owner_scope(first):
            connection = AuthorityConnection(first, _Transport(), identity, operator=True)

        async def ask(method, **params):
            sent.append(method)
            with owner_scope(first):
                return await connection.dispatch({'id': len(sent), 'method': method, 'params': params})

        async def create(**params):
            return await ask('session.create', request_id=f'c{len(sent)}', source='cli', cwd=str(tmp_path), model='m',
                             toolsets=[], **params)
        chat = (await create())['result']['session_id']
        for _ in range(2):  # it may leave and come back more than once in a window's life
            old = runner.session_authorities.for_home(beta_home)
            assert await unserve_profile_runtime(runner, beta_home) is True
            runner._profile_adapters.pop('beta', None)
            retired.append(old)
            for params in ({}, {'profile': 'beta'}):
                assert (await create(**params))['error']['data'] == {'reason': 'runtime_retired'}
            if scope == 'host':
                assert 'result' in await create(profile=other)
            new = await serve_profile_runtime(runner, 'beta', beta_home)
            for params in ({}, {'profile': 'beta'}):
                reply = await create(**params)
                if scope == 'profile':
                    assert reply['error']['data'] == {'reason': 'runtime_retired'}
                    continue
                assert reply['result']['session_id'] in new.sessions
                resumed = await ask('session.resume', session_id=chat, **params)
                assert 'result' in resumed, resumed
    finally:
        if connection is not None:
            with owner_scope(connection.authority):
                await connection.close()
        for authority in [*retired, *(getattr(runner, 'session_authorities', None) or [])]:
            close_stores_under(authority.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(Path(home))
