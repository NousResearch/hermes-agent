"""A session's own readouts for a chat in another served profile, asked for by ``session_id`` alone.

The Hermes Mobile iOS app names no profile on these calls, so they reached the launch authority, which answered
``not_found`` for every non-default profile's chat. A host-scoped connection is answered by the profile that holds
the session; a profile-bound one keeps the refusal.
"""
from pathlib import Path

import pytest

from persistence_assembly import close_stores_under
from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner

_SUBJECT = 'uid:desk'
_READOUTS = ('session.stats', 'session.account_usage', 'session.context_breakdown', 'session.info')


class _Transport:
    def write(self, frame):
        return True

    def close(self):
        pass


async def _usage_calls(tmp_path, monkeypatch, scope, damaged=None):
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import authority_for_profile_id, owner_scope
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    root, homes = _reserve_homes(tmp_path, monkeypatch)
    process_ownership.reserve([home for _, home in homes])
    connections, runner = [], None
    try:
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        ids = {name: str(home.resolve()) for name, home in homes}
        store = runner.session_ticket_store
        ticket = store.mint(profile_id=ids['default'], subject=_SUBJECT, purpose='interactive', scope=scope)
        grant = store.redeem(ticket, profile_id=None, purpose='interactive')
        authority = authority_for_profile_id(runner, grant['profile_id'])
        identity = {'user_id': grant['subject'], 'provider': 'local', 'profile_id': grant['profile_id'],
                    'instance_id': grant['instance_id'], 'capabilities': grant['capabilities'],
                    'native_bootstrap': True, 'profile_scope': grant.get('scope', 'profile')}
        with owner_scope(authority):
            connection = AuthorityConnection(authority, _Transport(), identity, operator=True)
        connections.append(connection)
        # A live local session under the sibling profile whose bot chat the client is showing.
        beta = authority_for_profile_id(runner, ids['beta'])
        with owner_scope(beta):
            beta_identity = {'user_id': _SUBJECT, 'provider': 'local', 'profile_id': beta.profile_id,
                             'instance_id': beta.instance_id,
                             'capabilities': ['session:create', 'session:read', 'session:submit',
                                              'session:control', 'session:approve', 'session:respond']}
            beta_connection = AuthorityConnection(beta, _Transport(), beta_identity)
            created = create_local_session(beta, beta_connection.actor, {
                'request_id': 'usage-sibling', 'source': 'cli', 'cwd': str(root), 'model': 'm',
                'toolsets': []})
        sid = created.session_id
        if damaged:  # another bot's store, damaged on disk while the gateway runs
            for name in ('state.db-wal', 'state.db'):
                path = Path(ids[damaged]) / name
                path.write_bytes(b'not a database ' * 4096 if name == 'state.db' else b'')
        replies = {}
        with owner_scope(connection.authority):
            for i, method in enumerate(_READOUTS, start=1):
                replies[method] = await connection.dispatch({'id': i, 'method': method,
                                                             'params': {'session_id': sid}})
        return replies
    finally:
        for connection in connections:
            with owner_scope(connection.authority):
                await connection.close()
        for authority in list(getattr(runner, 'session_authorities', []) or []):
            close_stores_under(authority.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(Path(home))


@pytest.mark.asyncio
@pytest.mark.parametrize('damaged', [None, 'alpha'])
async def test_host_scoped_connection_reads_usage_of_a_sibling_profile_session(tmp_path, monkeypatch, damaged):
    """An unrelated profile whose store cannot be read decides nothing."""
    replies = await _usage_calls(tmp_path, monkeypatch, 'host', damaged)
    for method, reply in replies.items():
        assert 'error' not in reply, (method, reply)
        assert 'result' in reply, (method, reply)


@pytest.mark.asyncio
async def test_profile_bound_connection_still_cannot_read_a_sibling_profile_session(tmp_path, monkeypatch):
    replies = await _usage_calls(tmp_path, monkeypatch, 'profile')
    for method, reply in replies.items():
        assert reply.get('error', {}).get('message') == 'not_found', (method, reply)
