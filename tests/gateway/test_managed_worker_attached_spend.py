"""A budgeted one-shot turn run by a real managed worker meters every model call at the endpoint's
price and stops on its ceiling, the background completion it started included.

Real ``gateway.run`` daemon with ``managed_workers``, a real per-turn worker interpreter, a real
background process with ``notify_on_complete`` started by the model, and a loopback model priced
through its own ``/v1/models`` listing (every call costs ``CALL_USD``). The viewer that submitted the
turn stays attached throughout. Nothing in-process is stubbed: what is asserted is what reached the
model, what the worker wrote to ``state.db`` and which admissions the gateway recorded.
"""
import asyncio
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading

import pytest

from tests.fixtures.child_env import hermes_child_env
from tests.waiting import async_wait_until

ROOT = Path(__file__).resolve().parents[2]
CALL_USD = 0.002  # 1 prompt + 1 completion token at $0.001 each
SEEN: list[tuple[str, str, str]] = []  # every POST the loopback model received


class Model(BaseHTTPRequestHandler):
    """``START_x``: start a notifying background command. Anything else: one reply. Every POST is
    recorded as ``(tag, last role, text)`` so the test counts the calls each run paid for."""
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.split('?')[0] != '/v1/models':
            # Only the OpenAI-compatible listing: answering every path makes the local-server
            # sniffing take this endpoint for LM Studio and read no pricing from it.
            self.send_response(404)
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        body = {'object': 'list', 'data': [{'id': 'm', 'object': 'model', 'context_length': 128000,
                                            'pricing': {'prompt': '0.001', 'completion': '0.001', 'unit': 'per_token'}}]}
        self._send(json.dumps(body).encode(), 'application/json')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = body.get('messages') or [{'role': 'system'}]
        first = next((str(m.get('content')) for m in messages if m.get('role') == 'user'), '')
        last = messages[-1]
        text = str(last.get('content'))
        SEEN.append((first.removeprefix('START_'), last['role'], text))
        call = None
        if last['role'] == 'user' and text.startswith('START_'):
            tag = text.removeprefix('START_')
            call = {'command': f'sleep 1; echo DONE_{tag}', 'background': True, 'notify_on_complete': True}
        message = ({'role': 'assistant', 'content': None, 'tool_calls': [{'id': f'c{len(messages)}', 'index': 0,
                    'type': 'function', 'function': {'name': 'terminal', 'arguments': json.dumps(call)}}]}
                   if call else {'role': 'assistant', 'content': 'OK'})
        choice = {'index': 0, 'delta': message, 'finish_reason': 'tool_calls' if call else 'stop'}
        frame = {'id': 'spend', 'model': 'm', 'choices': [choice],
                 'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}
        if body.get('stream'):
            self._send(('data: ' + json.dumps(frame) + '\n\ndata: [DONE]\n\n').encode(), 'text/event-stream')
        else:
            choice['message'] = choice.pop('delta')
            self._send(json.dumps(frame).encode(), 'application/json')

    def _send(self, payload, kind):
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.mark.platforms("linux")
def test_managed_worker_meters_its_calls_and_its_completion_against_the_ceiling(tmp_path):
    from tests.gateway.fixtures.local_recovery_probe import daemon, rpc, websocket
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    (user / '.hushlogin').touch()  # bash -lic prints a sudo hint without it on sudo-group runners
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    SEEN.clear()
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False, 'managed_workers': True},
        'model': {'provider': 'custom', 'default': 'm', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}}, 'approvals': {'mode': 'off'},
        'platform_toolsets': {'cli': ['terminal']}}))
    env = hermes_child_env(('PATH', 'LANG', 'TZ'))
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(ROOT),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url)

    def query(sql, *args):
        with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
            return db.execute(sql, args).fetchall()

    def settled(sid, request_id):
        return any(r[0] == request_id and r[1] == 'terminal' for r in query(
            'SELECT request_id, status FROM session_admissions WHERE target_session_id=?', sid))

    def exited(tag):
        logs = home / 'logs' / 'process-output'
        return any(f'DONE_{tag}' in p.read_text(errors='replace') and p.with_suffix('.exit').exists()
                   for p in logs.glob('*.log'))

    sessions = {}

    async def run(ws, tag, usd):
        created = await rpc(ws, 'session.create', request_id=f's-{tag}', source='cli', cwd=str(home), model='m',
                            provider='custom', base_url=url, api_key='loopback-only', toolsets=['terminal'],
                            ignore_rules=True)
        sid = sessions[tag] = created['result']['session_id']
        ceiling = {'usd': usd, 'require_pricing': True, 'spent_usd': 0.0, 'unmetered': False}
        submitted = await rpc(ws, 'prompt.submit', session_id=sid, input_id=f'start-{tag}', text=f'START_{tag}',
                              finite=True, spend_ceiling=ceiling)
        assert 'result' in submitted, submitted
        await async_wait_until(lambda: settled(sid, f'start-{tag}'), timeout=90, interval=.1, what='START to settle')
        # Wait for both the terminal admission and the process exit. Inspect the final ledger
        # after daemon teardown, not a snapshot taken after an arbitrary quiet interval.
        await async_wait_until(lambda: exited(tag), timeout=30, interval=.1, what=f'DONE_{tag} to exit')

    async def exercise(desc):
        async with websocket(home, desc) as ws:
            # A: two calls (0.004) cross 0.003, so the turn stops before its completion is fed back.
            await run(ws, 'A', 1.5 * CALL_USD)
            # B: 0.004 of 0.005 lets the completion's one call through (0.006 in all), then it stops.
            await run(ws, 'B', 2.5 * CALL_USD)
    try:
        with daemon(ROOT, home, env, barrier=False) as (_owner, desc):
            asyncio.run(exercise(desc))
    finally:
        peer.shutdown()
        peer.server_close()

    calls = {tag: [(role, text) for t, role, text in SEEN if t == tag] for tag in 'AB'}
    # A: exactly the START call and the tool-result call reached the model; the exit never did.
    assert [r for r, _ in calls['A']] == ['user', 'tool'], SEEN
    assert not any('DONE_A' in text for _, text in calls['A']), SEEN
    # B: the completion was delivered inside the budgeted turn and paid for as its third call.
    assert [r for r, _ in calls['B']] == ['user', 'tool', 'user'], SEEN
    assert 'DONE_B' in calls['B'][2][1], SEEN

    def stop(tag):
        rows = query("SELECT content FROM messages WHERE session_id=? AND role='assistant' ORDER BY id", sessions[tag])
        return rows[-1][0]
    # The worker priced each call from the endpoint and reported the real total at its stop.
    assert stop('A').startswith('Spend ceiling reached: estimated $0.0040 of $0.003 ') and 'after 2 model call' in stop('A')
    assert stop('B').startswith('Spend ceiling reached: estimated $0.0060 of $0.005 ') and 'after 3 model call' in stop('B')
    # The attached viewer was never given a separate gateway-admitted completion turn for either run.
    for tag, sid in sessions.items():
        admitted = query('SELECT request_id FROM session_admissions WHERE target_session_id=?', sid)
        assert admitted == [(f'start-{tag}',)], (tag, admitted)
    # The turns ran in the managed worker, not in the gateway process.
    assert 'sleep 1' in (home / 'logs' / 'managed-worker.log').read_text(errors='replace')
