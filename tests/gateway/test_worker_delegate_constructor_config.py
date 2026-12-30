"""Owner-reserved delegate rows must receive first-turn constructor settings."""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

import pytest

from tests.fixtures.child_env import hermes_child_env
from tests.gateway.fixtures.local_recovery_probe import daemon, rpc, websocket
from tests.gateway.test_worker_agent_execution import Model


@pytest.mark.platforms('linux')
def test_managed_delegate_persists_constructor_config(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user, scratch = tmp_path / 'state', tmp_path / 'user', tmp_path / 'tmp'
    home.mkdir(mode=0o700)
    user.mkdir()
    scratch.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'worker-model', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}},
        'platform_toolsets': {'cli': []}}))
    env = hermes_child_env(('PATH', 'LANG', 'TZ', 'TIRITH_ENABLED'))
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               TMPDIR=str(scratch), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url)

    async def create(desc):
        async with websocket(home, desc) as ws:
            response = await rpc(ws, 'session.create', request_id='delegate-parent',
                                 source='cli', model='worker-model', toolsets=[])
            assert 'result' in response, response
            return response['result']['session_id']

    try:
        with daemon(root, home, env, barrier=False) as (_, desc):
            sid = asyncio.run(create(desc))
            receipt = tmp_path / 'receipt.json'
            result = subprocess.run(
                [sys.executable, str(root / 'tests/gateway/fixtures/agent_persistence_worker.py')],
                cwd=root, env=env, input=json.dumps({
                    'home': str(home), 'url': url, 'session_id': sid,
                    'receipt': str(receipt), 'run_delegate': True}) + '\n',
                text=True, capture_output=True, timeout=90, check=False)
            assert result.returncode == 0, result.stdout + result.stderr
            proof = json.loads(receipt.read_text())
            child = proof['delegate']
            assert not proof['failed'], proof
            assert not child['failed'] and not child['failure'], child
            assert 'RECOVERY_ACK_WORKER_INFERENCE' in child['result'], child
            assert child['finished']['status'] == proof['finished']['status'] == 'terminal'
            assert proof['opens'] == [] and proof['fds'] == [], proof
            with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
                config, parent_id = db.execute(
                    'SELECT model_config,parent_session_id FROM sessions WHERE id=?',
                    (child['session_id'],)).fetchone()
                config = json.loads(config)
                parent = json.loads(db.execute(
                    'SELECT model_config FROM sessions WHERE id=?', (sid,)).fetchone()[0])
                assert db.execute('SELECT COUNT(*) FROM session_turn_leases').fetchone()[0] == 0
            # Print before assertions so the same regression test demonstrates main's omission.
            print('child model_config: ' + json.dumps(config, sort_keys=True))
            print('worker statuses: ' + json.dumps({
                'child': child['finished']['status'], 'parent': proof['finished']['status'],
                'failure': child['failure']}, sort_keys=True))
            assert parent == json.loads(child['parent_before']) == json.loads(child['parent_after'])
            print('parent model_config unchanged: true')
            assert parent_id == sid and config['_delegate_from'] == sid
            assert config.get('reasoning_config') == {'enabled': True, 'effort': 'high'}
            assert config.get('max_iterations') == 7
            assert len(peer.requests) == 2, peer.requests
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
