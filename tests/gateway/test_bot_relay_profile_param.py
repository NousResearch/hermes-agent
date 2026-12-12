"""Desktop names ``profile`` on every plugin request over its shared socket; ``bot_relay.*``
frames are routed and served like ``session.*`` instead of being refused as unknown params.

Regression for #167510: ``relay_operation`` has a closed param set, so a ``profile`` that
survived dispatch was answered ``4001 invalid_params`` for roster sync, outbox drain and replies.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from bots import relay as bot_relay
from persistence_assembly import close_stores_under
from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner
from tests.gateway.test_ticket_profile_scope import _Transport


@pytest_asyncio.fixture
async def gateway(tmp_path, monkeypatch):
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import authority_for_profile_id, owner_scope
    from gateway.session_controls import AuthorityConnection

    root, homes = _reserve_homes(tmp_path, monkeypatch)
    process_ownership.reserve([home for _, home in homes])
    runner = _runner(root, homes)
    connections = []

    def connect(profile_id, *, scope='profile'):
        ticket = runner.session_ticket_store.mint(profile_id=str(Path(profile_id).resolve()),
                                                  subject='uid:desk', purpose='interactive', scope=scope)
        grant = runner.session_ticket_store.redeem(ticket, profile_id=None, purpose='interactive')
        authority = authority_for_profile_id(runner, grant['profile_id'])
        identity = {'user_id': grant['subject'], 'provider': 'local', 'profile_id': grant['profile_id'],
                    'instance_id': grant['instance_id'], 'capabilities': grant['capabilities'],
                    'native_bootstrap': True, 'profile_scope': grant.get('scope', 'profile')}
        with owner_scope(authority):
            connection = AuthorityConnection(authority, _Transport(), identity, operator=True)
        connections.append(connection)
        return connection

    try:
        await initialize_gateway_runtime(runner)
        yield SimpleNamespace(root=root, homes=dict(homes), connect=connect)
    finally:
        for connection in connections:
            with owner_scope(connection.authority):
                await connection.close()
        for authority in list(getattr(runner, 'session_authorities', []) or []):
            close_stores_under(authority.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(Path(home))


async def _call(connection, method, **params):
    from gateway.session_authorities import owner_scope
    with owner_scope(connection.authority):
        return await connection.dispatch({'id': 1, 'method': method, 'params': params})


@pytest.mark.asyncio
async def test_bot_relay_serves_the_profile_a_shared_socket_names(gateway):
    host = gateway.connect(gateway.root, scope='host')
    envelopes = {}
    for name in ('default', 'alpha'):
        envelope = bot_relay.enqueue_envelope(
            gateway.homes[name], target={'profile': 'remote', 'handle': 'remote', 'connection_id': 'peer'},
            message=f'M-{name}', sender_profile='sender', sender_handle='sender')
        envelopes[name] = envelope['id']
    reply_ids = {name: hashlib.sha256(name.encode()).hexdigest()[:32] for name in ('default', 'alpha')}
    # The gateway authority owns that profile's relay mailbox (the home bots/dm_delivery enqueues
    # into), so a sibling-routed frame must land in the profile's bot_relay/, never the launch root.
    for name in ('default', 'alpha'):  # own home, then a served sibling
        home = gateway.homes[name]
        agents = [{'profile': name, 'handle': name, 'connection_id': f'connection-{name}'}]
        roster = await _call(host, 'bot_relay.roster.sync', profile=name, agents=agents)
        assert 'result' in roster, (name, roster)
        assert [row['profile'] for row in bot_relay.read_remote_roster(home)] == [name]

        drained = await _call(host, 'bot_relay.outbox.drain', profile=name)
        assert 'result' in drained, (name, drained)
        assert [envelope['id'] for envelope in drained['result']['envelopes']] == [envelopes[name]]

        reply_id = reply_ids[name]
        answered = await _call(host, 'bot_relay.reply', profile=name, id=reply_id, reply=f'ok-{name}')
        assert 'result' in answered, (name, answered)
        reply_path = bot_relay.relay_root(home) / bot_relay.REPLIES_DIR / f'{reply_id}.json'
        assert json.loads(reply_path.read_text(encoding='utf-8'))['reply'] == f'ok-{name}'

        other = gateway.homes['alpha' if name == 'default' else 'default']
        assert not (bot_relay.relay_root(other) / bot_relay.REPLIES_DIR / f'{reply_id}.json').exists()


@pytest.mark.asyncio
async def test_a_profile_bound_socket_still_cannot_reach_a_sibling(gateway):
    alpha = gateway.connect(gateway.homes['alpha'])
    for method, params in (('bot_relay.roster.sync', {'agents': []}),
                           ('bot_relay.outbox.drain', {}),
                           ('bot_relay.reply', {'id': 'a' * 32, 'reply': 'ok'})):
        reply = await _call(alpha, method, profile='beta', **params)
        assert reply.get('error', {}).get('message') == 'profile_mismatch', (method, reply)
