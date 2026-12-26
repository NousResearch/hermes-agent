"""A host-scoped gateway socket's profile context across profile-less RPCs.

The remote Desktop dials one shared host-scoped socket to a multiplexed gateway and names its
profile on session RPCs; its 45 s silent-turn probe (``session.active_list``) names none. An
explicit ``profile`` on one request must NOT change what a later profile-less request means (the
socket still answers for its own profile); only the server-marked unbound remote socket widens an
unpinned ``session.active_list`` probe to every serving profile, with retiring/failing siblings
skipped so one broken profile never silences the probe.
"""
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from persistence_assembly import close_stores_under
from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner
from tests.gateway.test_ticket_profile_scope import _Transport
from tests.fixtures.storage_seed import seed_session


@asynccontextmanager
async def _served_profiles(tmp_path, monkeypatch):
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import authority_for_profile_id

    root, homes = _reserve_homes(tmp_path, monkeypatch)
    process_ownership.reserve([home for _, home in homes])
    runner = None
    try:
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        launch = authority_for_profile_id(runner, str(root.resolve()))
        beta = runner.session_authorities.for_home(homes[2][1])
        yield root, runner, launch, beta
    finally:
        for authority in list(getattr(runner, 'session_authorities', None) or []):
            close_stores_under(authority.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(Path(home))


def _identity(launch, root, **extra):
    return {'user_id': 'uid:desk', 'provider': 'local', 'profile_id': str(root.resolve()),
            'instance_id': launch.instance_id,
            'capabilities': ['session:create', 'session:read', 'session:submit', 'session:control',
                             'session:approve', 'session:respond', 'session:operator'],
            'native_bootstrap': True, 'profile_scope': 'host', **extra}


def _seed_live(authority, session_id):
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    seed_session(authority.persistence, session_id, 'telegram')
    authority.sessions[session_id] = LiveSession(
        SessionSource(platform=Platform.TELEGRAM, chat_id=session_id), session_id)


@pytest.mark.asyncio
async def test_explicit_profile_request_does_not_change_the_sockets_own_profile(tmp_path, monkeypatch):
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection

    async with _served_profiles(tmp_path, monkeypatch) as (root, _runner_state, launch, beta):
        connection = None
        with owner_scope(launch):
            try:
                connection = AuthorityConnection(launch, _Transport(), _identity(launch, root), operator=True)
                base = {'source': 'cli', 'cwd': str(tmp_path), 'model': 'm', 'toolsets': []}
                routed = await connection.dispatch({'id': 1, 'method': 'session.create',
                                                    'params': {'profile': 'beta', 'request_id': 'r-b', **base}})
                assert 'result' in routed, routed
                first = routed['result']['session_id']
                assert beta.persistence.sessions.get(first) is not None
                assert launch.persistence.sessions.get(first) is None
                # No profile on the follow-up: the socket's own profile answers, not beta.
                follow = await connection.dispatch({'id': 2, 'method': 'session.create',
                                                    'params': {'request_id': 'r-b2', **base}})
                assert 'result' in follow, follow
                second = follow['result']['session_id']
                assert launch.persistence.sessions.get(second) is not None
                assert beta.persistence.sessions.get(second) is None
            finally:
                if connection is not None:
                    await connection.close()


@pytest.mark.asyncio
async def test_unbound_remote_active_list_reports_every_served_profile(tmp_path, monkeypatch):
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection

    async with _served_profiles(tmp_path, monkeypatch) as (root, _runner_state, launch, beta):
        _seed_live(launch, 'launch-chat')
        _seed_live(beta, 'beta-chat')
        connection = None
        with owner_scope(launch):
            try:
                identity = _identity(launch, root, unbound_remote_socket=True)
                connection = AuthorityConnection(launch, _Transport(), identity, operator=True)
                reply = await connection.dispatch({'id': 1, 'method': 'session.active_list', 'params': {}})
                assert 'result' in reply, reply
                ids = {row['id'] for row in reply['result']['sessions']}
                assert {'launch-chat', 'beta-chat'} <= ids, ids
            finally:
                if connection is not None:
                    await connection.close()


@pytest.mark.asyncio
async def test_profile_bound_host_socket_active_list_stays_on_its_own_profile(tmp_path, monkeypatch):
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection

    async with _served_profiles(tmp_path, monkeypatch) as (root, _runner_state, launch, beta):
        _seed_live(launch, 'launch-chat')
        _seed_live(beta, 'beta-chat')
        connection = None
        with owner_scope(launch):
            try:
                connection = AuthorityConnection(launch, _Transport(), _identity(launch, root), operator=True)
                reply = await connection.dispatch({'id': 1, 'method': 'session.active_list', 'params': {}})
                assert 'result' in reply, reply
                ids = {row['id'] for row in reply['result']['sessions']}
                assert 'launch-chat' in ids, ids
                assert 'beta-chat' not in ids, ids
            finally:
                if connection is not None:
                    await connection.close()


@pytest.mark.asyncio
async def test_unbound_remote_active_list_skips_a_retiring_sibling(tmp_path, monkeypatch):
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection

    async with _served_profiles(tmp_path, monkeypatch) as (root, _runner_state, launch, beta):
        _seed_live(launch, 'launch-chat')
        _seed_live(beta, 'beta-chat')
        beta.retiring = True
        connection = None
        with owner_scope(launch):
            try:
                identity = _identity(launch, root, unbound_remote_socket=True)
                connection = AuthorityConnection(launch, _Transport(), identity, operator=True)
                reply = await connection.dispatch({'id': 1, 'method': 'session.active_list', 'params': {}})
                assert 'result' in reply, reply
                ids = {row['id'] for row in reply['result']['sessions']}
                assert 'launch-chat' in ids, ids
                assert 'beta-chat' not in ids, ids
            finally:
                if connection is not None:
                    await connection.close()


@pytest.mark.asyncio
async def test_unbound_remote_active_list_isolates_a_failing_sibling(tmp_path, monkeypatch):
    from gateway import session_active_list
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection

    async with _served_profiles(tmp_path, monkeypatch) as (root, _runner_state, launch, beta):
        _seed_live(launch, 'launch-chat')
        _seed_live(beta, 'beta-chat')
        original = session_active_list._rows_for

        async def flaky(authority, actor, current):
            if authority is beta:
                raise RuntimeError('beta store unavailable')
            return await original(authority, actor, current)

        monkeypatch.setattr(session_active_list, '_rows_for', flaky)
        connection = None
        with owner_scope(launch):
            try:
                identity = _identity(launch, root, unbound_remote_socket=True)
                connection = AuthorityConnection(launch, _Transport(), identity, operator=True)
                reply = await connection.dispatch({'id': 1, 'method': 'session.active_list', 'params': {}})
                assert 'result' in reply, reply
                ids = {row['id'] for row in reply['result']['sessions']}
                assert 'launch-chat' in ids, ids
                assert 'beta-chat' not in ids, ids
            finally:
                if connection is not None:
                    await connection.close()


@pytest.mark.asyncio
async def test_unbound_remote_active_list_with_explicit_profile_stays_on_that_profile(tmp_path, monkeypatch):
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection

    async with _served_profiles(tmp_path, monkeypatch) as (root, _runner_state, launch, beta):
        _seed_live(launch, 'launch-chat')
        _seed_live(beta, 'beta-chat')
        connection = None
        with owner_scope(launch):
            try:
                identity = _identity(launch, root, unbound_remote_socket=True)
                connection = AuthorityConnection(launch, _Transport(), identity, operator=True)
                reply = await connection.dispatch({'id': 1, 'method': 'session.active_list',
                                                    'params': {'profile': 'beta'}})
                assert 'result' in reply, reply
                ids = {row['id'] for row in reply['result']['sessions']}
                assert 'beta-chat' in ids, ids
                assert 'launch-chat' not in ids, ids
            finally:
                if connection is not None:
                    await connection.close()


@pytest.mark.asyncio
async def test_unbound_remote_profile_less_resume_routes_to_live_sibling(tmp_path, monkeypatch):
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection

    async with _served_profiles(tmp_path, monkeypatch) as (root, _runner_state, launch, beta):
        _seed_live(beta, 'beta-chat')
        connection = None
        with owner_scope(launch):
            try:
                identity = _identity(launch, root, unbound_remote_socket=True)
                connection = AuthorityConnection(launch, _Transport(), identity, operator=True)
                reply = await connection.dispatch({'id': 1, 'method': 'session.resume',
                                                     'params': {'session_id': 'beta-chat'}})
                assert 'result' in reply, reply
                assert reply['result']['session_id'] == 'beta-chat', reply
            finally:
                if connection is not None:
                    await connection.close()


@pytest.mark.asyncio
async def test_unbound_remote_profile_less_resume_routes_to_stored_sibling(tmp_path, monkeypatch):
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection

    async with _served_profiles(tmp_path, monkeypatch) as (root, _runner_state, launch, beta):
        seed_session(beta.persistence, 'beta-stored', 'api_server')
        connection = None
        with owner_scope(launch):
            try:
                identity = _identity(launch, root, unbound_remote_socket=True)
                connection = AuthorityConnection(launch, _Transport(), identity, operator=True)
                reply = await connection.dispatch({'id': 1, 'method': 'session.resume',
                                                     'params': {'session_id': 'beta-stored'}})
                assert 'result' in reply, reply
                assert reply['result']['session_id'] == 'beta-stored', reply
            finally:
                if connection is not None:
                    await connection.close()


@pytest.mark.asyncio
async def test_profile_bound_host_socket_profile_less_resume_keeps_own_authority(tmp_path, monkeypatch):
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection

    async with _served_profiles(tmp_path, monkeypatch) as (root, _runner_state, launch, beta):
        _seed_live(beta, 'beta-chat')
        connection = None
        with owner_scope(launch):
            try:
                connection = AuthorityConnection(launch, _Transport(), _identity(launch, root), operator=True)
                reply = await connection.dispatch({'id': 1, 'method': 'session.resume',
                                                     'params': {'session_id': 'beta-chat'}})
                assert reply.get('error', {}).get('message') == 'not_found', reply
            finally:
                if connection is not None:
                    await connection.close()


@pytest.mark.asyncio
async def test_unbound_remote_active_list_propagates_own_authority_failure(tmp_path, monkeypatch):
    import sqlite3

    from gateway import session_active_list
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection

    async with _served_profiles(tmp_path, monkeypatch) as (root, _runner_state, launch, beta):
        _seed_live(launch, 'launch-chat')
        _seed_live(beta, 'beta-chat')
        original = session_active_list._rows_for

        async def locked(authority, actor, current):
            if authority is launch:
                raise sqlite3.OperationalError('database is locked')
            return await original(authority, actor, current)

        monkeypatch.setattr(session_active_list, '_rows_for', locked)
        connection = None
        with owner_scope(launch):
            try:
                identity = _identity(launch, root, unbound_remote_socket=True)
                connection = AuthorityConnection(launch, _Transport(), identity, operator=True)
                reply = await connection.dispatch({'id': 1, 'method': 'session.active_list', 'params': {}})
                assert reply.get('error', {}).get('message') == 'storage_unavailable', reply
            finally:
                if connection is not None:
                    await connection.close()
