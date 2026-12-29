"""Shared control behavior through real execution and transport boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys

from tests.gateway.fixtures.storage_handles import close_storage_handles
from tests.fixtures.child_env import hermes_child_env


def test_shared_approval_outlives_viewer_and_bypasses_fifo(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    home, state = tmp_path / 'home', tmp_path / 'state'
    home.mkdir()
    state.mkdir()
    env = hermes_child_env(('PATH', 'SYSTEMROOT', 'LANG', 'TZ', 'TIRITH_ENABLED'))
    env.update(HOME=str(home), USERPROFILE=str(home), HERMES_HOME=str(state), PYTHONPATH=str(repo))
    result = subprocess.run([sys.executable, str(Path(__file__).parent / 'fixtures' / 'authority_controls_peer.py')],
                            cwd=tmp_path, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=100, check=False)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr
    receipt = json.loads((state / 'receipt.json').read_text())
    print(json.dumps(receipt))
    assert receipt['real_terminal_effect'] and receipt['fifo_bypassed'] and receipt['detach_kept_pending']


def test_control_identity_rejects_foreign_and_retired_workers(tmp_path, monkeypatch):
    import asyncio
    import runpy
    fixture = runpy.run_path(str(Path(__file__).parent / 'fixtures' / 'control_boundaries.py'))
    asyncio.run(fixture['exercise_control_boundaries'](tmp_path, monkeypatch))


def test_bot_relay_methods_strip_top_level_profile(tmp_path, monkeypatch):
    """Host-scoped dispatch of bot_relay.{roster.sync,outbox.drain,reply} with a top-level
    ``profile`` routes to the served sibling authority, strips the routing key before
    ``relay_operation``, preserves nested roster-row ``profile`` values, and writes all
    relay artifacts under the sibling home rather than the launch home."""
    import asyncio
    from bots.relay import enqueue_envelope, relay_root
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import authority_for_profile_id, owner_scope
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import close_stores_under
    from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner

    class _Transport:
        def write(self, frame):
            return True

        def close(self):
            pass

    async def exercise():
        root, homes = _reserve_homes(tmp_path, monkeypatch)
        process_ownership.reserve([home for _, home in homes])
        connection, runner = None, None
        try:
            runner = _runner(root, homes)
            await initialize_gateway_runtime(runner)
            beta_home = next(home for name, home in homes if name == 'beta')
            store = runner.session_ticket_store
            ticket = store.mint(profile_id=str(root.resolve()), subject='uid:operator',
                                purpose='interactive', scope='host')
            grant = store.redeem(ticket, profile_id=None, purpose='interactive')
            authority = authority_for_profile_id(runner, grant['profile_id'])
            identity = {'user_id': grant['subject'], 'provider': 'local', 'profile_id': grant['profile_id'],
                        'instance_id': grant['instance_id'], 'capabilities': grant['capabilities'],
                        'native_bootstrap': True, 'profile_scope': grant.get('scope', 'profile')}
            with owner_scope(authority):
                connection = AuthorityConnection(authority, _Transport(), identity, operator=True)

            async def call(method, **params):
                with owner_scope(connection.authority):
                    return await connection.dispatch({'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params})

            # 1. Sibling profile routing: roster.sync, outbox.drain, reply
            target_agent = {'profile': 'remote', 'handle': 'remote', 'connection_id': 'peer-1'}
            synced = await call('bot_relay.roster.sync', profile='beta', agents=[target_agent])
            assert 'error' not in synced, synced
            assert synced['result'] == {'count': 1}

            beta_roster_path = relay_root(beta_home) / 'roster.json'
            root_roster_path = relay_root(root) / 'roster.json'
            assert beta_roster_path.exists()
            assert not root_roster_path.exists()
            roster_data = json.loads(beta_roster_path.read_text(encoding='utf-8'))
            assert roster_data['agents'][0]['profile'] == 'remote'

            queued = enqueue_envelope(
                beta_home, target=target_agent, message='ping-sibling',
                sender_profile='beta', sender_handle='beta',
            )
            drained = await call('bot_relay.outbox.drain', profile='beta')
            assert 'error' not in drained, drained
            assert [env['id'] for env in drained['result']['envelopes']] == [queued['id']]
            assert not (relay_root(root) / 'outbox').exists()

            replied = await call('bot_relay.reply', profile='beta', id=queued['id'], reply='SIBLING_ACK')
            assert 'error' not in replied, replied
            assert replied['result'] == {'ok': True}

            beta_reply_path = relay_root(beta_home) / 'replies' / f"{queued['id']}.json"
            root_reply_path = relay_root(root) / 'replies' / f"{queued['id']}.json"
            assert beta_reply_path.exists()
            assert not root_reply_path.exists()
            assert json.loads(beta_reply_path.read_text(encoding='utf-8'))['reply'] == 'SIBLING_ACK'

            # 2. Launch/own-home profile selector also strips top-level profile cleanly
            own_sync = await call('bot_relay.roster.sync', profile='default', agents=[target_agent])
            assert 'error' not in own_sync, own_sync
            assert own_sync['result'] == {'count': 1}
            own_queued = enqueue_envelope(
                root, target=target_agent, message='ping-own',
                sender_profile='default', sender_handle='default',
            )
            own_drain = await call('bot_relay.outbox.drain', profile='default')
            assert 'error' not in own_drain, own_drain
            assert [env['id'] for env in own_drain['result']['envelopes']] == [own_queued['id']]
            own_reply = await call('bot_relay.reply', profile='default', id=own_queued['id'], reply='OWN_ACK')
            assert 'error' not in own_reply, own_reply
            assert own_reply['result'] == {'ok': True}
            assert (relay_root(root) / 'replies' / f"{own_queued['id']}.json").exists()
        finally:
            if connection is not None:
                with owner_scope(connection.authority):
                    await connection.close()
            for auth in list(getattr(runner, 'session_authorities', []) or []):
                close_stores_under(auth.persistence.scope.profile_dir)
            for _, home in homes:
                process_ownership.release(Path(home))

    asyncio.run(exercise())
