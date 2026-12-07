"""Ordinary startup recovers native admissions without a recovery fixture call."""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import hashlib
import hmac
import json
from pathlib import Path
import socket
import sqlite3
import threading
import time

import aiohttp

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon
from tests.waiting import async_wait_until


def test_native_queue_recovers_only_after_current_adapter_publication(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{peer.server_port}/v1'
    cfg = {'model': {'provider': 'custom', 'default': 'local-wire-stub', 'base_url': base},
           'gateway': {'multiplex_profiles': False},
           'platforms': {'webhook': {'enabled': True, 'extra': {'host': '127.0.0.1', 'port': port,
               'secret': 'owned-secret', 'routes': {'fixture': {'prompt': '{text}', 'deliver': 'log'}}}}},
           'auxiliary': {'title_generation': {'enabled': False}}, 'terminal': {'cwd': str(home)}}
    config = home / 'config.yaml'
    config.write_text(json.dumps(cfg), encoding='utf-8')
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, PYTHONUNBUFFERED='1')
    def rows():
        with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
            return dict(db.execute('SELECT request_id,status FROM session_admissions'))
    async def submit():
        body = json.dumps({'text': 'SAFE_QUEUE'}).encode()
        headers = {'X-GitHub-Delivery': 'safe', 'X-GitHub-Event': 'push',
                   'X-Hub-Signature-256': 'sha256=' + hmac.new(b'owned-secret', body, hashlib.sha256).hexdigest()}
        async with aiohttp.ClientSession() as client:
            async with client.post(f'http://127.0.0.1:{port}/webhooks/fixture', data=body, headers=headers) as response:
                assert response.status == 202, await response.text()
        assert rows() == {'safe': 'queued'}
    def diagnostic():
        """What a stalled recovery leaves behind: the admission row, its session's turn state and the
        child gateway's log tail (the CI timeout had none of it to say where the turn stopped)."""
        with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            def query(sql, *args):
                return [dict(row) for row in db.execute(sql, args)]
            admissions = query('SELECT seq,admission_id,request_id,target_session_id,intent,status,outcome,'
                               'owner_epoch,generation FROM session_admissions')
            targets = sorted({row['target_session_id'] for row in admissions})
            marks = ','.join('?' * len(targets))
            state = {
                'now': time.time(), 'admissions': admissions,
                'runtime_epoch': query('SELECT epoch,instance_id FROM runtime_epoch'),
                'sessions': query(f'SELECT id,source,started_at,ended_at,end_reason,message_count '
                                  f'FROM sessions WHERE id IN ({marks})', *targets),
                'turn_leases': query(f'SELECT conversation_id,holder,acquired_at,expires_at '
                                     f'FROM session_turn_leases WHERE conversation_id IN ({marks})', *targets),
                'messages': query(f'SELECT session_id,role,timestamp,finish_reason,substr(content,1,80) AS content '
                                  f'FROM messages WHERE session_id IN ({marks}) ORDER BY id', *targets),
            }
        logs = sorted((home / 'logs').glob('*.log')) + [home / 'restart.log']
        tails = [f'--- {path.name} (last 200 lines) ---\n' + '\n'.join(
                     path.read_text(encoding='utf-8-sig', errors='replace').splitlines()[-200:])
                 for path in logs if path.exists()]
        return json.dumps(state, indent=1, default=str) + '\n' + '\n'.join(tails)
    async def settled():
        try:
            await async_wait_until(lambda: rows()['safe'] == 'terminal', timeout=25, interval=.05,
                                   what='the recovered admission to settle')
        except AssertionError as exc:
            raise AssertionError(f'{exc}\n{diagnostic()}') from exc
    evidence = []
    try:
        with daemon(root, home, env, barrier=True, fixture='api_recovery_daemon.py') as (proc, desc):
            asyncio.run(submit())
            evidence.append({'pid': proc.pid, 'epoch': desc['authority_epoch'], 'rows': rows()})
            proc.kill()
            proc.wait(timeout=10)
        # No current transport: keep the durable row, do not spend its claim.
        cfg['platforms']['webhook']['enabled'] = False
        config.write_text(json.dumps(cfg), encoding='utf-8')
        with daemon(root, home, env, barrier=False) as (proc, desc):
            assert rows() == {'safe': 'queued'} and not peer.requests
            evidence.append({'pid': proc.pid, 'epoch': desc['authority_epoch'], 'rows': rows()})
        cfg['platforms']['webhook']['enabled'] = True
        config.write_text(json.dumps(cfg), encoding='utf-8')
        # Changed connector authority and an absent configured route both fail closed.
        extra = cfg['platforms']['webhook']['extra']
        for secret, routes in [('changed-secret', {'fixture': {'prompt': '{text}', 'deliver': 'log'}}),
                               ('owned-secret', {})]:
            extra['secret'], extra['routes'] = secret, routes
            config.write_text(json.dumps(cfg), encoding='utf-8')
            with daemon(root, home, env, barrier=False) as (proc, desc):
                assert rows() == {'safe': 'queued'} and not peer.requests
                evidence.append({'pid': proc.pid, 'epoch': desc['authority_epoch'], 'rows': rows()})
        extra['routes'] = {'fixture': {'prompt': '{text}', 'deliver': 'log'}}
        config.write_text(json.dumps(cfg), encoding='utf-8')
        for _ in range(2):
            with daemon(root, home, env, barrier=False) as (proc, desc):
                asyncio.run(settled())
                assert peer.requests, '\n'.join(p.read_text(encoding='utf-8-sig') for p in (home / 'logs').glob('*.log')) + (home / 'restart.log').read_text(encoding='utf-8-sig')
                evidence.append({'pid': proc.pid, 'epoch': desc['authority_epoch'], 'rows': rows()})
        assert len(peer.requests) == 1, peer.requests
        assert 'SAFE_QUEUE' in json.dumps(peer.requests)
        print(json.dumps({'boots': evidence, 'inferences': len(peer.requests)}))
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
