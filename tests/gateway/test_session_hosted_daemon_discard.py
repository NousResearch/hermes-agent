"""Hosted-room unknown-execution discard releases only its followers after daemon restart."""
import asyncio
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading
import time

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.test_session_hosted_daemon import RoomModel


def test_room_unknown_discard_releases_only_its_followers(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    target = home / 'profiles' / 'two'
    target.mkdir(parents=True)
    model = ThreadingHTTPServer(('127.0.0.1', 0), RoomModel)
    model.requests = []
    model.blocked, model.release = threading.Event(), threading.Event()
    threading.Thread(target=model.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{model.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False}, 'hosted_rooms': {'profiles': {'two': str(target)}},
        'model': {'provider': 'custom', 'default': 'gpt-4o', 'base_url': base, 'supports_vision': True},
        'agent': {'image_input_mode': 'native'},
        'platform_toolsets': {'gui': [], 'bot_room': []},
        'auxiliary': {'title_generation': {'enabled': False}},
        'terminal': {'cwd': str(home)},
        # The unknown-execution discard is under test: what a lost turn gets with boot resume off
        # (or stale / out of attempts); resume on is covered by test_admission_resume_lost.py.
        'desktop': {'auto_continue': {'enabled': False}},
    }))
    # The named profile runs its own gateway beside the host: `gateway.standalone: true` is the
    # opt-out (`multiplex_profiles: false` is retired and rewritten to true at boot).
    (target / 'config.yaml').write_text(json.dumps(json.loads((home / 'config.yaml').read_text())
                                                   | {'gateway': {'standalone': True}}))
    env = child_env() | dict(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
        PYTHONPATH=str(root), OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, PYTHONUNBUFFERED='1')
    members = [{'member_id': 'one', 'profile': 'default', 'handle': 'one'},
               {'member_id': 'two', 'profile': 'two', 'handle': 'two'}]

    async def state(ws):
        reply = await rpc(ws, 'groups.state', room_id='unknown')
        assert 'result' in reply, reply
        return reply['result']['driver_status']

    previous = {}

    async def first(proc, desc):
        async with websocket(home, desc) as ws:
            for room in ('unknown', 'unrelated'):
                reply = await rpc(ws, 'groups.create', room_id=room, name=room, members=members)
                assert 'result' in reply, reply
            reply = await rpc(ws, 'groups.send', room_id='unknown', event_id='started',
                              payload={'text': '@two BLOCK_HOSTED', 'thread_id': 'thread'})
            assert reply['result']['accepted'], reply
            assert await asyncio.to_thread(model.blocked.wait, 25)
            reply = await rpc(ws, 'groups.send', room_id='unknown', event_id='follower',
                              payload={'text': 'FOLLOWER_HOSTED', 'thread_id': 'thread'})
            assert reply['result']['accepted'], reply
            with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
                previous["lease"] = db.execute("SELECT process_generation FROM hosted_room_driver_leases WHERE room_id=?", ("unknown",)).fetchone()[0]
            proc.kill()
            await asyncio.to_thread(proc.wait, 10)
        # The restarted owner cannot steal its own gateway's live lease (a fresh process generation),
        # so it would wait out the 30 s TTL (acquire_lease -> LeaseHeldError until expiry). Expire the
        # row as the TTL running out would; the takeover below still goes through the real acquire path.
        with sqlite3.connect(home / 'state.db') as db:
            db.execute('UPDATE hosted_room_driver_leases SET expires_at=? WHERE room_id=?', (time.time() - 1, 'unknown'))

    async def recovered(desc):
        async with websocket(home, desc) as ws:
            # ``first`` expired the killed owner's lease: the restarted owner takes it and offers discard.
            deadline = time.monotonic() + 90
            while True:
                snapshot = await state(ws)
                actions = [a for a in snapshot['pending_actions'] if a['kind'] == 'discard']
                if actions:
                    with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
                        lease = db.execute('SELECT process_generation FROM hosted_room_driver_leases WHERE room_id=?', ('unknown',)).fetchone()
                    if lease is not None and lease[0] != previous['lease']:
                        break
                assert time.monotonic() < deadline, f'restarted owner never took the lease and offered discard: {snapshot}'
                await asyncio.sleep(.1)
            assert len(model.requests) == 1, model.requests
            control = {k: v for k, v in actions[0].items() if k != 'kind'}
            for method, params, reason in [
                ('groups.retry', control, 'unknown_execution'),
                ('groups.discard', {**control, 'execution_generation': control['execution_generation'] + 1}, 'stale_generation'),
                ('groups.discard', control | {'room_id': 'unrelated'}, 'stale_generation'),
            ]:
                reply = await rpc(ws, method, **({'room_id': 'unknown'} | params))
                assert reply.get('error', {}).get('message') == reason, reply
            reply = await rpc(ws, 'groups.discard', room_id='unknown', **control)
            assert reply.get('result', {}).get('discarded'), reply
            same = await rpc(ws, 'groups.discard', room_id='unknown', **control)
            assert same == reply, (same, reply)
            deadline = time.monotonic() + 30
            while True:
                snapshot = await state(ws)
                if snapshot['counts'].get('settled', 0) >= 2:
                    break
                assert time.monotonic() < deadline, f'the follower never settled after discard: {snapshot}'
                await asyncio.sleep(.1)
            assert snapshot['counts'].get('cancelled') == 1, snapshot
            assert len(model.requests) == 3, model.requests
    try:
        with daemon(root, target, env | {'HERMES_HOME': str(target)}, barrier=False), daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(first(proc, desc))
        model.release.set()
        with daemon(root, target, env | {'HERMES_HOME': str(target)}, barrier=False), daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(recovered(desc))
    finally:
        model.release.set()
        model.shutdown()
        model.server_close()
