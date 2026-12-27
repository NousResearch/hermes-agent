"""A Stop during a manual ``/compress`` cancels it: the chat keeps every message, and the summary that comes
back later is dropped. Before, a client's ``session.interrupt`` was accepted and changed nothing, and a
messaging ``/stop`` answered "No active task to stop." while the compaction went on to commit.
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

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.test_session_mutation_compress_memory import MemoryModel, _seed
from tests.gateway.test_stop_ends_background_delegations import _Adapter
from tests.waiting import async_wait_until


class SlowSummaryModel(MemoryModel):
    """Holds each summary request until the test releases it."""

    def do_POST(self):
        length = int(self.headers['Content-Length'])
        body = self.rfile.read(length)
        if b'You are a summarization agent creating a context checkpoint.' in body:
            self.server.summarizing.set()
            self.server.release.wait(60)
        self.rfile = io.BytesIO(body)
        super().do_POST()


def _rows(home):
    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
        return db.execute('SELECT id, role, content, active FROM messages ORDER BY id').fetchall()


def _status(home, request_id):
    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
        row = db.execute('SELECT status FROM session_admissions WHERE request_id=?', (request_id,)).fetchone()
    return row and row[0]


def test_interrupt_on_the_compressing_socket_cancels_the_compress(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    server = ThreadingHTTPServer(('127.0.0.1', 0), SlowSummaryModel)
    server.requests, server.operation = [], None
    server.summarizing, server.release = threading.Event(), threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_port}/v1'
    _seed(home, url)
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')

    async def run(desc):
        async with websocket(home, desc) as ws:
            async def call(method, **params):
                response = await rpc(ws, method, **params)
                assert 'result' in response, response
                return response['result']

            sid = (await call('session.create', source='cli', request_id='owner', toolsets=['memory'],
                              model='original', provider='custom', base_url=url))['session_id']

            async def turn(text):
                await call('prompt.submit', session_id=sid, input_id=text, text=text)
                await async_wait_until(lambda: _status(home, text) == 'terminal', timeout=30, what=f'{text} terminal')

            for text in (f'T{i}' for i in range(8)):
                await turn(text)
            state = await call('session.resume', session_id=sid)
            before = _rows(home)
            await ws.send(json.dumps({'jsonrpc': '2.0', 'id': 'compress', 'method': 'session.mutate', 'params': dict(
                session_id=sid, request_id='compress', operation='compress', payload={},
                expected_revision=state['revision'], expected_generation=state['execution_generation'])}))
            assert await asyncio.to_thread(server.summarizing.wait, 30)
            # Sent while the summary is still held: neither reply can depend on its release.
            await ws.send(json.dumps({'jsonrpc': '2.0', 'id': 'stop', 'method': 'session.interrupt', 'params': dict(
                session_id=sid, execution_generation=state['execution_generation'])}))
            async with asyncio.timeout(30):
                while (frame := json.loads(await ws.recv())).get('id') != 'compress':
                    pass
            assert frame['result']['status'] == 'noop', frame
            assert frame['result']['summary']['headline'].startswith('Compression cancelled')
            server.release.set()
            # The next turn is not held up, and every earlier message is still live.
            await turn('NEXT')
            assert _rows(home)[:len(before)] == before

    try:
        with daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(run(desc))
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_messaging_stop_cancels_only_this_chats_compress(monkeypatch):
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'u1')
    adapter, stopped = _Adapter(), []
    runner = GatewayRunner(config=GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token='x')}))
    runner.adapters = {Platform.TELEGRAM: adapter}

    def stop(chat):
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=chat, chat_type='dm', user_id='u1', user_name='t')
        return MessageEvent(text='/stop', message_type=MessageType.TEXT, source=source)

    class Summarizer:
        def __init__(self, chat):
            self.chat = chat

        def hard_interrupt(self, message=None, **_kw):
            stopped.append(self.chat)

    runner._manual_compress_agents = {
        adapter._event_session_key(stop(chat)): Summarizer(chat) for chat in ('mine', 'other')}
    reply = await runner._handle_stop_command(stop('mine'))
    assert stopped == ['mine'] and 'Stopped' in str(reply), reply
