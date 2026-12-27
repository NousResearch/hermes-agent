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
from hermes_cli.goals.manager import NEEDS_USER_PAUSE_PREFIX, GoalState
from session_rules.automation import HeartbeatState, LoopState
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.test_session_mutation_compress import SummaryModel
from tests.waiting import async_wait_until


def _with_future_field(raw):
    return json.dumps(dict(json.loads(raw), added_by_a_later_release={'kept': True}))


def _automation_rows():
    """Command-side rows: a goal paused on the user (its blocker sequence decides which reply resumes it) with
    recorded progress, and a field from a newer release on every family."""
    goal = GoalState(goal='ship the research notes', status='paused', created_at=1.0,
                     paused_reason=NEEDS_USER_PAUSE_PREFIX + 'which bucket?', last_verdict='needs_user',
                     blocker_since=123.5, blocker_seq=7, criteria_initialized=True, subgoals=['draft'],
                     evidence={'draft': ['done', 'notes.md written']})
    return {family: _with_future_field(state.to_json()) for family, state in (
        ('goal', goal), ('loop', LoopState(prompt='check CI', status='paused', interval_seconds=60.0)),
        ('heartbeat', HeartbeatState(prompt='still there?', interval_seconds=600, status='paused')))}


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
        assert live[family][0] == value, family  # moved byte for byte: blocker, evidence, newer fields
        assert json.loads(parent[family][0]) == dict(json.loads(value), status='cleared'), family  # one live copy


def _rotate(parent, child):
    """A manual compress's publication (``compress_in_transaction`` publishes and commits this way)."""
    from hermes_cli.goals import manager as goals
    from persistence.sqlite.workers._compression import publish_on_connection
    holder = goals._get_session_db()._store.holder()
    with holder._lock:
        conn = holder._conn
        if not conn.in_transaction:
            conn.execute('BEGIN IMMEDIATE')
        publish_on_connection(holder, conn, parent_session_id=parent, child_session_id=child, source='cli',
                              messages=[{'role': 'user', 'content': 'summary'}], require_compression_lease=False)
        conn.commit()


@pytest.mark.parametrize('stale', [False, True])
def test_a_judgement_racing_manual_compresses_lands_on_the_continuation(tmp_path, monkeypatch, stale):
    """The viewer judges a CLI turn off the session's mutation lock (``session.automation``), so manual compresses
    may rotate the conversation mid-judge, more than once. The goal verdict and the loop's stop decision then
    apply exactly once to the rows on the live continuation, instead of failing against the archived parent (the
    goal turn dropped as superseded, the tick claimed forever). A row changed on the continuation meanwhile (a
    replaced goal, a paused loop) wins: the stale decision is dropped, never written over it."""
    from itertools import pairwise
    from types import SimpleNamespace
    import hermes_cli.goals as goals_pkg
    from gateway.session_viewer_automation import invoke
    from hermes_cli.goals import manager as goals
    from hermes_cli.loops import LoopManager
    from hermes_state import SessionDB

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    db = SessionDB(tmp_path / 'state.db')
    chains = {'goal': ['g0', 'g1', 'g2'], 'loop': ['l0', 'l1', 'l2']}
    for first, *_ in chains.values():
        db.create_session(first, source='cli')
        db.append_message(first, role='user', content='hello')
    goals.GoalManager('g0').set('ship the notes')
    LoopManager('l0').set('check CI', interval_seconds=300, until='CI is green')
    loop = LoopManager('l0')
    loop.state.next_due_at = 0
    assert loop.fire_tick()
    pending = {'goal': ('continue', 'progress', False, None, False), 'loop': ('done', 'green', False, None, False)}
    running = []

    def judge(*_a, **_k):  # the auxiliary judge model; two compresses land while it runs
        kind = running[-1]
        chain = chains[kind]
        for parent, child in pairwise(chain):
            _rotate(parent, child)
        if stale and kind == 'goal':
            goals.GoalManager(chain[-1]).set('a different objective')
        elif stale:
            LoopManager(chain[-1]).pause()
        return pending[kind]
    monkeypatch.setattr(goals, 'judge_goal', judge)
    monkeypatch.setattr(goals_pkg, 'judge_goal', judge)

    runner = SimpleNamespace()
    running.append('goal')
    goal = invoke(runner, 'goal', 'g0', 'evaluate_after_turn', ['wrote the draft'], {'user_initiated': True})['value']
    running.append('loop')
    tick = invoke(runner, 'loop', 'l0', 'complete_tick', ['CI is green'], {})['value']
    live_goal, live_loop = goals.load_goal('g2'), LoopManager('l2').state
    assert [goals.load_goal(s).status for s in ('g0', 'g1')] == ['cleared', 'cleared']
    assert [LoopManager(s).state.status for s in ('l0', 'l1')] == ['cleared', 'cleared']
    if stale:  # the replacement and the pause stand untouched
        assert goal['verdict'] == 'superseded' and not goal['should_continue'], goal
        assert live_goal.goal == 'a different objective' and live_goal.turns_used == 0
        assert not tick['stopped'] and tick['reason'] == 'tick claim lost', tick
        assert live_loop.status == 'paused' and not live_loop.awaiting_response
        return
    assert goal['verdict'] == 'continue' and goal['should_continue'], goal
    assert live_goal.status == 'active' and live_goal.turns_used == 1 and live_goal.last_reason == 'progress'
    assert tick['stopped'] and tick['status'] == 'done', tick
    assert live_loop.status == 'done' and not live_loop.awaiting_response and not live_loop.queued_turn


@pytest.mark.parametrize('bad', ['{broken', '[]', 'null'])
def test_rotation_preserves_unreadable_rows_without_blocking_other_families(tmp_path, monkeypatch, bad):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from hermes_state import SessionDB

    with closing(SessionDB(tmp_path / 'state.db')) as db:
        db.create_session('parent', source='cli')
        db.append_message('parent', role='user', content='hello')
        seeded = _automation_rows()
        db.set_meta('goal:parent', bad)
        db.set_meta('heartbeat:parent', seeded['heartbeat'])
        db.set_meta('heartbeat:child', bad)
        db.set_meta('loop:parent', seeded['loop'])
        _rotate('parent', 'child')
        assert db.get_session('child')['parent_session_id'] == 'parent'
        assert db.get_meta('goal:parent') == bad and db.get_meta('goal:child') is None
        assert db.get_meta('heartbeat:child') == bad
        assert db.get_meta('heartbeat:parent') == seeded['heartbeat']
        assert db.get_meta('loop:child') == seeded['loop']
        assert json.loads(db.get_meta('loop:parent'))['status'] == 'cleared'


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
