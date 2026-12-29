"""A manual compress whose requesting socket drops mid-summary (#161602).

Real ``gateway.run`` daemon, loopback model. Socket A sends ``session.mutate(compress)``; the summary
call blocks; A closes. Socket B reconnects and must learn the outcome without a second summary:
``session.updated`` live, ``session.events.since`` from the pre-compress cursor, and the same
receipt for an exact ``request_id`` retry, whether sent before or after the summary finishes.
"""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import sqlite3
import threading

import pytest
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.test_session_mutation_compress import SummaryModel
from tests.waiting import async_wait_until

SUMMARY_PROMPT = 'You are a summarization agent creating a context checkpoint.'


class SummaryServer(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(('127.0.0.1', 0), BlockingSummaryModel)
        self.requests: list[dict] = []
        self.summaries = 0
        self.summary_started, self.release = threading.Event(), threading.Event()


class BlockingSummaryModel(SummaryModel):
    """Holds each summary request until the test releases it; ordinary turns answer at once."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        server = self.server
        assert isinstance(server, SummaryServer)
        raw = self.rfile.read(int(self.headers['Content-Length']))
        if any(SUMMARY_PROMPT in str(m.get('content', '')) for m in json.loads(raw).get('messages', [])):
            server.summaries += 1
            server.summary_started.set()
            server.release.wait(60)
        self.rfile = io.BytesIO(raw)
        super().do_POST()


async def _recv_until(ws, predicate, timeout):
    try:
        async with asyncio.timeout(timeout):
            while True:
                frame = json.loads(await ws.recv())
                if predicate(frame):
                    return frame
    except TimeoutError:
        return None


def _is_session_updated(frame):
    return frame.get('method') == 'event' and frame['params'].get('type') == 'session.updated'


@pytest.mark.parametrize('schedule', ['resume_then_release', 'retry_before_release'])
def test_compress_survives_requester_disconnect_mid_summary(tmp_path, schedule):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = SummaryServer()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    cfg = {'gateway': {'multiplex_profiles': False, 'managed_workers': False},
           'model': {'provider': 'custom', 'default': 'original', 'base_url': url},
           'auxiliary': {'title_generation': {'enabled': False},
                         'compression': {'provider': 'custom', 'model': 'summary', 'base_url': url}},
           'platform_toolsets': {'cli': []},
           'compression': {'protect_first_n': 1, 'protect_last_n': 2, 'min_tail_user_messages': 2}}
    (home / 'config.yaml').write_text(json.dumps(cfg))
    (home / 'models_dev_cache.json').write_text(json.dumps({'custom': {'id': 'custom', 'models': {
        name: {'id': name, 'name': name, 'limit': {'context': 1000000, 'output': 4000}}
        for name in ('original', 'summary')}}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')

    def admission_terminal(request_id):
        with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
            row = db.execute('SELECT status FROM session_admissions WHERE request_id=?', (request_id,)).fetchone()
        return row is not None and row[0] == 'terminal'

    async def call(ws, method, **params):
        response = await rpc(ws, method, **params)
        assert 'result' in response, response
        return response['result']

    async def run(desc):
        async with websocket(home, desc) as a:
            sid = (await call(a, 'session.create', source='cli', request_id='owner', toolsets=[],
                              model='original', provider='custom', base_url=url))['session_id']
            await call(a, 'session.resume', session_id=sid)
            for i in range(6):
                await call(a, 'prompt.submit', session_id=sid, input_id=f'HISTORY_{i}', text=f'HISTORY_{i}')
                await async_wait_until(lambda i=i: admission_terminal(f'HISTORY_{i}'), timeout=30,
                                       what=f'HISTORY_{i} terminal')
            before = await call(a, 'session.resume', session_id=sid)
            params = dict(session_id=sid, request_id='compress-1', operation='compress', payload={},
                          expected_revision=before['revision'], expected_generation=before['execution_generation'])
            await a.send(json.dumps({'jsonrpc': '2.0', 'id': 'first', 'method': 'session.mutate', 'params': params}))
            assert await asyncio.to_thread(peer.summary_started.wait, 30)
        # A is closed while its summary call is still blocked on the model.

        async with websocket(home, desc) as b:
            if schedule == 'retry_before_release':
                await b.send(json.dumps({'jsonrpc': '2.0', 'id': 'early', 'method': 'session.mutate',
                                         'params': params}))
                # The retry joins the running compression: no answer (and no refusal) while it summarizes.
                assert await _recv_until(b, lambda f: f.get('id') == 'early', 2) is None
                peer.release.set()
                early = await _recv_until(b, lambda f: f.get('id') == 'early', 60)
                assert early is not None and 'result' in early, early
                committed = early['result']
            else:
                # Reconnect while the summary still runs: nothing is committed yet.
                pending = await call(b, 'session.events.since', session_id=sid,
                                     replay_epoch=before['replay_epoch'], last_sequence=before['last_sequence'])
                assert 'session.updated' not in [e.get('type') for e in pending['events']]
                assert (await call(b, 'session.resume', session_id=sid))['revision'] == before['revision']
                peer.release.set()
                frame = await _recv_until(b, _is_session_updated, 60)
                assert frame is not None, 'the reconnected viewer never saw the compress commit'
                committed = frame['params']['payload']
            assert committed['operation'] == 'compress'
            assert committed['revision'] == before['revision'] + 1

            since = await call(b, 'session.events.since', session_id=sid,
                               replay_epoch=before['replay_epoch'], last_sequence=before['last_sequence'])
            assert since['snapshot_required'] is False
            updates = [e for e in since['events'] if e.get('type') == 'session.updated']
            assert len(updates) == 1, since['events']
            assert updates[0]['payload']['revision'] == committed['revision']

            retry = await call(b, 'session.mutate', **params)
            assert (retry['operation'], retry['revision'], retry['target_session_id']) == (
                'compress', committed['revision'], committed['target_session_id'])
            assert (await call(b, 'session.resume', session_id=sid))['revision'] == committed['revision']
            assert peer.summaries == 1
        return sid, committed

    try:
        with daemon(root, home, env, barrier=False) as (_, desc):
            sid, committed = asyncio.run(run(desc))
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
    # One completion line for the one commit: the exact retries replay the receipt silently.
    done = [line for line in (home / 'logs' / 'agent.log').read_text().splitlines()
            if 'context compression done' in line]
    assert len(done) == 1, done
    assert f'session={sid}' in done[0] and f"revision={committed['revision']}" in done[0]
