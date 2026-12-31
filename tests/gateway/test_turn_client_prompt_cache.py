"""Prompt-cache guard: an announced client changes nothing the model is sent.

The same two-turn conversation runs twice on one real gateway process, recorded by a fake provider:
once from a connection that never said hello, once from one that announced a ``desktop`` label and
sent ``client.activity`` reports between the turns (so its turns carry the owner's client stamp and
its presence is tracked). Every provider request body (system prompt, tools, each message and any
cache marker) must be byte-identical across the two runs, request by request.
"""
from __future__ import annotations

import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading

import pytest

from hermes_cli.gateway_chat_view import GatewayChatView
from hermes_cli.gateway_client import GatewayClient
from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.waiting import wait_until

DESKTOP = {'name': 'hermes-desktop', 'version': '2.1.0', 'kind': 'desktop'}
TURNS = ('FIRST_TURN', 'SECOND_TURN')


def _terminal(home, request_id):
    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
        row = db.execute('SELECT status FROM session_admissions WHERE request_id=?', (request_id,)).fetchone()
    return row is not None and row[0] == 'terminal'


def _stamps(home):
    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
        return {rid: json.loads(payload).get('surface_v1')
                for rid, payload in db.execute('SELECT request_id, payload_json FROM session_admissions')}


def _settled(home):
    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
        return {rid: (status, outcome, generation) for rid, status, outcome, generation in db.execute(
            'SELECT request_id, status, outcome, generation FROM session_admissions')}


def _drained_or_wedged(home, rid):
    """True once ``rid`` settled; an ``unknown`` row (a lost execution) fails at once, not after the timeout."""
    rows = _settled(home)
    assert not any(status == 'unknown' for status, _, _ in rows.values()), rows
    return rows[rid][0] == 'terminal'


class RecordingServer(ThreadingHTTPServer):
    requests: list[dict]
    blocked: threading.Event
    release: threading.Event


@pytest.fixture
def recording_gateway(tmp_path, request):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    model = RecordingServer(('127.0.0.1', 0), Model)
    model.requests = []
    model.blocked, model.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=model.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{model.server_port}/v1'
    managed = getattr(request, 'param', False)
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False, 'managed_workers': managed},
        'model': {'provider': 'custom', 'default': 'local-wire-stub', 'base_url': base},
        'auxiliary': {'title_generation': {'enabled': False}},
        'platform_toolsets': {'gui': []}, 'terminal': {'cwd': str(home)},
    }))
    env = child_env() | dict(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
        PYTHONPATH=str(root), OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, PYTHONUNBUFFERED='1')
    try:
        with daemon(root, home, env, barrier=False) as (_proc, desc):
            yield home, desc, model, managed
    finally:
        model.release.set()
        model.shutdown()
        model.server_close()
        thread.join(timeout=5)


def test_provider_requests_are_byte_identical_with_and_without_an_announced_client(recording_gateway):
    home, desc, model, _ = recording_gateway
    bodies = {}

    async def conversation(desc, run, announce):
        async with websocket(home, desc) as ws:
            if announce:
                assert (await rpc(ws, 'client.capabilities', client=DESKTOP))['result']['client_activity'] is True
            created = await rpc(ws, 'session.create', request_id='conversation-' + run, source='gui',
                                cwd=str(home), toolsets=[])
            sid = created['result']['session_id']
            start = len(model.requests)
            for n, text in enumerate(TURNS):
                if announce and n:
                    for idle in (30, 0):
                        assert (await rpc(ws, 'client.activity', sessions=[sid], idle_seconds=idle,
                                          basis='system'))['result'] == {}
                reply = await rpc(ws, 'prompt.submit', session_id=sid, submission_id=f'{run}-{n}', text=text)
                assert reply.get('result', {}).get('status') == 'queued', reply
                await asyncio.to_thread(wait_until, lambda: _terminal(home, f'{run}-{n}'), timeout=60)
            bodies[run] = [json.dumps(body, sort_keys=True) for body in model.requests[start:]]

    async def drive(desc):
        await conversation(desc, 'plain', announce=False)
        await conversation(desc, 'announced', announce=True)

    asyncio.run(drive(desc))

    stamps = _stamps(home)
    assert stamps['plain-0'] is None and stamps['announced-1'] == {'client': DESKTOP}, 'the second run is stamped'
    assert len(bodies['plain']) == len(TURNS) and len(bodies['announced']) == len(TURNS), bodies
    for plain, announced in zip(bodies['plain'], bodies['announced']):
        assert announced == plain


@pytest.mark.asyncio
async def test_spoken_turn_defers_the_interface_switch_until_the_next_typed_turn(recording_gateway):
    home, desc, model, _ = recording_gateway
    async with websocket(home, desc) as ws:
        created = await rpc(ws, 'session.create', request_id='voice', source='gui', cwd=str(home), toolsets=[])
        sid = created['result']['session_id']
        for text, spoken in [('Read the summary', True), ('Show the file', False)]:
            reply = await rpc(ws, 'prompt.submit', session_id=sid, submission_id=text, text=text,
                              surface='cli', voice_turn=spoken)
            assert 'result' in reply, reply
            await asyncio.to_thread(wait_until, lambda: _terminal(home, text), timeout=60)

    voice, typed = (request['messages'] for request in model.requests)
    assert 'Markdown renders' in voice[0]['content']
    assert 'never read out URLs or file paths' in voice[-1]['content']
    assert 'no attachment channel' not in voice[-1]['content']
    assert typed[:len(voice)] == voice
    assert 'no attachment channel' in typed[-1]['content']


@pytest.mark.asyncio
async def test_terminal_submission_does_not_move_bot_chat_off_desktop(recording_gateway):
    home, desc, model, _ = recording_gateway
    async with websocket(home, desc) as ws:
        created = await rpc(ws, 'session.create', request_id='bot', title='Bot Chat', source='gui',
                            cwd=str(home), toolsets=[])
        sid = created['result']['session_id']
        reply = await rpc(ws, 'prompt.submit', session_id=sid, submission_id='bot-turn', text='Report', surface='cli')
        assert 'result' in reply, reply
        await asyncio.to_thread(wait_until, lambda: _terminal(home, 'bot-turn'), timeout=60)
    messages = model.requests[-1]['messages']
    assert 'Markdown renders' in messages[0]['content']
    assert 'no attachment channel' not in messages[-1]['content']


@pytest.mark.asyncio
@pytest.mark.parametrize('recording_gateway', [False, True], indirect=True, ids=['in-process', 'worker'])
async def test_queued_reply_follows_the_submitter_not_the_launch_or_last_viewer(recording_gateway):
    """Queued input from one sender with one interface setting is ONE follow-up turn (one pop, one
    ordered message); a change of sender or interface is a turn boundary. Each submission keeps its
    own receipt row and its own client stamp, and each turn is answered for ITS submitter."""
    home, desc, model, managed = recording_gateway
    async with websocket(home, desc) as terminal, websocket(home, desc) as app:
        created = await rpc(terminal, 'session.create', request_id='handoff', source='cli', cwd=str(home), toolsets=[],
                            model='local-wire-stub', provider='custom', base_url=f'http://127.0.0.1:{model.server_port}/v1',
                            api_key='loopback-only', ignore_rules=True)
        sid = created['result']['session_id']
        assert 'result' in await rpc(app, 'session.resume', session_id=sid)
        first = await rpc(terminal, 'prompt.submit', session_id=sid, submission_id='first', text='BLOCK_STARTED')
        assert 'result' in first, first
        assert await asyncio.to_thread(model.blocked.wait, 30)
        try:
            for peer, surface, text in ((app, 'desktop', 'video'), (app, 'desktop', 'archive'),
                                        (terminal, 'tui', 'inspect')):
                reply = await rpc(peer, 'prompt.submit', session_id=sid, submission_id=text, text=text,
                                  queued=True, surface=surface)
                assert reply.get('result', {}).get('status') == 'queued', reply
            async with websocket(home, desc) as ws, GatewayClient(ws) as cli:
                snapshot = await cli.rpc('session.resume', session_id=sid)
                receipt = await GatewayChatView(cli, snapshot, quiet=True).submit('back')
                assert receipt['status'] == 'queued'
                pending = (await cli.rpc('session.resume', session_id=sid))['pending']
                rid = next(row['input_id'] for row in pending if row['admission_id'] == receipt['admission_id'])
                assert _stamps(home)[rid]['surface'] == 'cli'
        finally:
            model.release.set()
        await asyncio.to_thread(wait_until, lambda: _drained_or_wedged(home, rid), timeout=60)

    # video + archive: same app connection, same desktop setting -> one turn. inspect (tui) and back
    # (cli) each change the interface -> their own turns, in FIFO order.
    first, desktop, tui, back = model.requests
    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
        children = db.execute('SELECT COUNT(*) FROM worker_executions').fetchone()[0]
        assert children == (len(model.requests) if managed else 0)
    settled = _settled(home)
    assert {r: (s, o) for r, (s, o, _) in settled.items()} == {
        r: ('terminal', 'completed') for r in ('first', 'video', 'archive', 'inspect', rid)}, settled
    generations = [settled[r][2] for r in ('first', 'video', 'archive', 'inspect', rid)]
    assert generations[1] == generations[2] and len(set(generations)) == 4, settled
    # Provenance survives the grouping: every receipt keeps the client that submitted it.
    stamps = _stamps(home)
    assert [stamps[r]['surface'] for r in ('video', 'archive', 'inspect', rid)] == ['desktop', 'desktop', 'tui', 'cli']
    assert 'no attachment channel' in first['messages'][0]['content']
    for previous, current in zip(model.requests, model.requests[1:]):
        assert current.get('tools') == previous.get('tools')
        assert current['messages'][:len(previous['messages'])] == previous['messages']
    hint = desktop['messages'][-1]['content']
    # Both texts in submission order, ahead of ONE switch notice for the turn's shared interface.
    assert hint.startswith('video\n\narchive\n\n'), hint
    assert hint.count('answered on a different interface') == 1, hint
    assert 'Markdown renders' in hint and 'MEDIA:/absolute/path/to/file' in hint
    assert 'desktop_preview' not in hint
    assert tui['messages'][-1]['content'].startswith('inspect\n\n') and 'terminal UI (TUI)' in tui['messages'][-1]['content']
    assert back['messages'][-1]['content'].startswith('back\n\n')
    assert 'cli' in back['messages'][-1]['content'] and 'superseded' in back['messages'][-1]['content']
