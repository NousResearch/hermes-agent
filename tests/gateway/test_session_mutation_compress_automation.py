"""A manual compress carries the conversation's /goal, /loop and heartbeat with it.

Desktop and the goal controls read ``goal:<current segment>``; a rotating compress that left the
rows on the closed parent made a paused goal vanish from the chat.
"""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading

import pytest
from session_rules.automation import GoalState, HeartbeatState, LoopState
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.test_session_mutation_compress import SummaryModel
from tests.waiting import async_wait_until


def _automation_rows():
    return {'goal': GoalState(goal='ship the research notes', status='paused', created_at=1.0).to_json(),
            'loop': LoopState(prompt='check CI', status='paused', interval_seconds=60.0).to_json(),
            'heartbeat': HeartbeatState(prompt='still there?', interval_seconds=600, status='paused').to_json()}


def _rows(db, session_id):
    return {family: db.execute('SELECT value FROM state_meta WHERE key=?', (f'{family}:{session_id}',)).fetchone()
            for family in ('goal', 'loop', 'heartbeat')}


@pytest.mark.parametrize('in_place', [False, True])
def test_manual_compress_carries_automation_to_the_live_segment(tmp_path, in_place):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), SummaryModel)
    peer.requests = []
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    cfg = {'gateway': {'multiplex_profiles': False, 'managed_workers': False},
           'model': {'provider': 'custom', 'default': 'original', 'base_url': url},
           'auxiliary': {'title_generation': {'enabled': False},
                         'compression': {'provider': 'custom', 'model': 'summary', 'base_url': url}},
           'platform_toolsets': {'cli': []},
           'compression': {'protect_first_n': 1, 'protect_last_n': 2, 'min_tail_user_messages': 1,
                           'in_place': in_place}}
    (home / 'config.yaml').write_text(json.dumps(cfg), encoding='utf-8')
    (home / 'models_dev_cache.json').write_text(json.dumps({'custom': {'id': 'custom', 'models': {
        name: {'id': name, 'name': name, 'limit': {'context': 1000000, 'output': 4000}}
        for name in ('original', 'summary')}}}), encoding='utf-8')
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')
    seeded = _automation_rows()

    async def run(desc):
        async with websocket(home, desc) as ws:
            async def call(method, **params):
                response = await rpc(ws, method, **params)
                assert 'result' in response, response
                return response['result']
            sid = (await call('session.create', source='cli', request_id='owner', toolsets=[],
                              model='original', provider='custom', base_url=url))['session_id']
            await call('session.resume', session_id=sid)
            for i in range(4):
                text = f'HISTORY_{i}'
                await call('prompt.submit', session_id=sid, input_id=text, text=text)
                def terminal():
                    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
                        row = db.execute('SELECT status FROM session_admissions WHERE request_id=?', (text,)).fetchone()
                    return row and row[0] == 'terminal'
                await async_wait_until(terminal, timeout=30, what=f'{text} terminal')
            with closing(sqlite3.connect(home / 'state.db')) as db, db:
                for family, value in seeded.items():
                    db.execute('INSERT OR REPLACE INTO state_meta (key, value) VALUES (?, ?)', (f'{family}:{sid}', value))
            before = await call('session.resume', session_id=sid)
            result = await call('session.mutate', session_id=sid, request_id='compress', operation='compress',
                                payload={}, expected_revision=before['revision'],
                                expected_generation=before['execution_generation'])
            control = (await call('session.control.read', session_id=sid))['control']
            return sid, result, control
    try:
        with daemon(root, home, env, barrier=False) as (_, desc):
            sid, result, control = asyncio.run(run(desc))
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
    child = result['target_session_id']
    assert (child == sid) is in_place
    assert control['goal'] and control['goal']['title'] == 'ship the research notes', control
    assert control['goal']['status'] == 'paused'
    assert control['loop']['prompt'] == 'check CI' and control['heartbeat']['status'] == 'paused', control
    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
        live, parent = _rows(db, child), _rows(db, sid)
    if in_place:  # same segment: the rows are left exactly as they were
        assert {k: v[0] for k, v in live.items()} == seeded
        return
    for family, value in seeded.items():
        assert json.loads(live[family][0]) == json.loads(value), family  # moved whole, status kept
        assert json.loads(parent[family][0])['status'] == 'cleared', family  # one live copy


def test_rotation_carry_rolls_back_with_its_publication(tmp_path, monkeypatch):
    """The carry rides the publication's transaction: a receipt write that fails after it leaves
    the rows on the parent, never on a child that does not exist."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from hermes_cli.goals import manager as goals
    from hermes_state import SessionDB
    from persistence.sqlite.workers._compression import publish_on_connection

    db = SessionDB(tmp_path / 'state.db')
    db.create_session('parent', source='cli')
    db.append_message('parent', role='user', content='hello')
    seeded = _automation_rows()
    for family, value in seeded.items():
        db.set_meta(f'{family}:parent', value)
    holder = goals._get_session_db()._store.holder()
    with holder._lock:
        conn = holder._conn
        if not conn.in_transaction:
            conn.execute('BEGIN IMMEDIATE')
        publish_on_connection(holder, conn, parent_session_id='parent', child_session_id='child', source='cli',
                              messages=[{'role': 'user', 'content': 'summary'}], require_compression_lease=False)
        assert conn.execute("SELECT value FROM state_meta WHERE key='goal:child'").fetchone() is not None
        conn.rollback()
    assert {f: db.get_meta(f'{f}:parent') for f in seeded} == seeded
    assert all(db.get_meta(f'{f}:child') is None for f in seeded)
    assert db.get_session('child') is None
