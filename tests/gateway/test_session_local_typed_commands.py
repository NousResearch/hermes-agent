"""Slash commands a third-party client types into a LOCAL session through ``prompt.submit``.

A real gateway daemon and websocket, loopback model. ``/new`` and ``/branch`` move the conversation
to another session row, which cannot happen inside their own admission: whatever form resolves to
them (alias, ``@bot`` suffix, quick-command alias) answers with the ``session.mutate`` operation to
use before its handler stops anything. A destructive-command confirmation an earlier local turn
raised is answered by the client's next typed turn.
"""
import asyncio
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import signal
import sqlite3
import threading

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket


def _run(tmp_path, texts, extra_config=None):
    """Submit ``hello``, each of *texts*, then ``after``; ``(completions, session ids, gateway log)``.
    A list in *texts* is sent in one go behind a running turn, so its later inputs wait in the queue."""
    root = Path(__file__).resolve().parents[2]
    home, user, work = tmp_path / 'state', tmp_path / 'user', tmp_path / 'work'
    home.mkdir(mode=0o700)
    user.mkdir()
    work.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'typed-model', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}}, **(extra_config or {})}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')
    completions = {}

    async def probe(desc):
        async with websocket(home, desc) as ws:
            sid = (await rpc(ws, 'session.create', request_id='typed', source='cli', toolsets=[],
                             cwd=str(work)))['result']['session_id']
            for step in [('hello', 'hello'), *texts, ('after', 'after')]:
                burst = [('running', 'BLOCK_STARTED'), *step] if isinstance(step, list) else [step]
                admitted = {}
                for label, text in burst:
                    reply = await rpc(ws, 'prompt.submit', session_id=sid, input_id=label, text=text)
                    admitted[reply['result']['admission_id']] = label
                    if text == 'BLOCK_STARTED':
                        assert await asyncio.to_thread(peer.blocked.wait, 30)
                peer.release.set()
                async with asyncio.timeout(45):
                    while not {label for label, _text in burst} <= set(completions):
                        frame = json.loads(await ws.recv())
                        event = frame.get('params') or {}
                        payload = event.get('payload') or {}
                        if event.get('type') == 'message.complete' and payload.get('admission_id') in admitted:
                            completions[admitted[payload['admission_id']]] = payload.get('text') or ''
    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=20)
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
    with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
        sessions = [row[0] for row in db.execute('SELECT id FROM sessions')]
    log = ''.join(p.read_text(errors='replace') for p in (home / 'logs').glob('*.log'))
    return completions, sessions, log


def test_route_moving_commands_answer_before_stopping_anything(tmp_path):
    forms = [('new', '/new'), ('reset', '/reset'), ('suffix', '/new@hermes'), ('quick', '/fresh'),
             ('branch', '/branch'), ('fork', '/fork')]
    completions, sessions, log = _run(tmp_path, forms, {
        'approvals': {'destructive_slash_confirm': False},
        'quick_commands': {'fresh': {'type': 'alias', 'target': '/new'}}})
    for label, operation in (('new', 'reset'), ('reset', 'reset'), ('suffix', 'reset'), ('quick', 'reset'),
                             ('branch', 'branch'), ('fork', 'branch')):
        assert f'operation `{operation}`' in completions[label], (label, completions[label])
    assert len(sessions) == 1, sessions  # no orphan branch row, no reset segment
    assert 'session_busy' not in log and 'admission_conflict' not in log
    assert 'RECOVERY_ACK_after' in completions['after']  # the conversation still runs


def test_destructive_confirm_is_answered_by_the_next_typed_turn(tmp_path):
    completions, _sessions, _log = _run(tmp_path, [('undo', '/undo'), ('approve', '/approve')])
    assert 'Confirm /undo' in completions['undo']
    assert 'Undid 1 turn' in completions['approve'], completions['approve']


def test_a_yes_meant_for_the_agent_never_confirms_an_undo(tmp_path):
    """The prompt was passed over for another message, or the "yes" was queued before the prompt went up."""
    completions, _sessions, _log = _run(tmp_path, [
        ('ignored', '/undo'), ('moved_on', 'tidy my notes'), ('yes_to_agent', 'yes'),
        [('queued', '/undo'), ('typed_before', 'yes')]])
    assert 'Confirm /undo' in completions['ignored'] and 'Confirm /undo' in completions['queued']
    for label in ('yes_to_agent', 'typed_before'):
        assert 'RECOVERY_ACK_' in completions[label] and 'Undid' not in completions[label], (label, completions)
