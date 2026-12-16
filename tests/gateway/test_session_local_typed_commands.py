"""Slash commands a third-party client types into a LOCAL session through ``prompt.submit``.

A real gateway daemon and websocket, loopback model. ``/new`` and ``/branch`` move the conversation
to another session row, which cannot happen inside their own admission: they are refused before
admission with the ``session.mutate`` operation to use. A destructive-command confirmation an
earlier local turn raised is answered by the client's next typed turn.
"""
import asyncio
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import signal
import sqlite3
import threading

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket


def _run(tmp_path, texts):
    """Submit ``hello`` and then each of *texts* in order; ``(replies, completions, admissions)``."""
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
        'auxiliary': {'title_generation': {'enabled': False}}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')
    replies, completions = {}, {}

    def admissions():
        with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
            return dict(db.execute('SELECT request_id, status FROM session_admissions'))

    async def probe(desc):
        async with websocket(home, desc) as ws:
            sid = (await rpc(ws, 'session.create', request_id='typed', source='cli', toolsets=[],
                             cwd=str(work)))['result']['session_id']
            for label, text in [('hello', 'hello'), *texts]:
                reply = await rpc(ws, 'prompt.submit', session_id=sid, input_id=label, text=text)
                replies[label] = reply.get('result') or reply.get('error')
                if 'result' not in reply:
                    continue
                admission = reply['result']['admission_id']
                async with asyncio.timeout(45):
                    while label not in completions:
                        frame = json.loads(await ws.recv())
                        event = frame.get('params') or {}
                        payload = event.get('payload') or {}
                        if event.get('type') == 'message.complete' and payload.get('admission_id') == admission:
                            completions[label] = payload.get('text') or ''
    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=20)
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
    return replies, completions, admissions()


def test_route_moving_commands_are_refused_before_admission(tmp_path):
    replies, _completions, admitted = _run(tmp_path, [('new', '/new'), ('reset', '/reset'), ('branch', '/branch')])
    for label, operation in (('new', 'reset'), ('reset', 'reset'), ('branch', 'branch')):
        assert replies[label]['data']['reason'] == 'unsupported_command', replies[label]
        assert f'operation `{operation}`' in replies[label]['data']['detail']
        assert label not in admitted  # nothing ran: no failed turn, no torn-down agent, no orphan branch row


def test_destructive_confirm_is_answered_by_the_next_typed_turn(tmp_path):
    _replies, completions, _admitted = _run(tmp_path, [('undo', '/undo'), ('approve', '/approve')])
    assert 'Confirm /undo' in completions['undo']
    assert 'Undid 1 turn' in completions['approve'], completions['approve']
