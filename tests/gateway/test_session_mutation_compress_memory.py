"""An in-place ``session.mutate(compress)`` lets the next turn reload memory, as a rotating one does.

It commits without an agent, so the stored system prompt stayed and the next turn restored it verbatim: a saved
preference the user had replaced came back as current memory after the turns that replaced it were summarized.
"""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading

import pytest

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.test_session_mutation_model import CatalogModel
from tests.waiting import async_wait_until

OLD, NEW, KEPT = 'Prefers tabs for indentation', 'Prefers spaces for indentation', 'Lives in Lisbon'
OPERATIONS = {'patch': {'action': 'patch', 'old_text': OLD, 'content': NEW}, 'none': None}


def _text(message):
    content = message.get('content') or ''
    return content if isinstance(content, str) else ''.join(part.get('text', '') for part in content)


def _system(request):
    return _text(request['messages'][0])


def _expect(system, change):
    assert KEPT in system
    assert (OLD in system) is (change == 'none')
    assert (NEW in system) is (change == 'patch')


class MemoryModel(CatalogModel):
    """Answers CHANGE_PREFERENCE with the memory call under test, a summary request with a summary."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = body.get('messages') or [{}]
        summary = any('You are a summarization agent creating a context checkpoint.' in _text(m) for m in messages)
        if not summary:
            self.server.requests.append(body)
        operation = self.server.operation
        message = {'role': 'assistant', 'content': 'SUMMARY_OF_EARLIER_TURNS' if summary else
                   'ORDINARY_REPLY ' + 'historical detail ' * 700}
        finish = 'stop'
        if operation and not summary and messages[-1].get('role') == 'user' and 'CHANGE_PREFERENCE' in _text(messages[-1]):
            message, finish = {'role': 'assistant', 'content': None, 'tool_calls': [{
                'index': 0, 'id': 'call_memory', 'type': 'function', 'function': {
                    'name': 'memory', 'arguments': json.dumps({'target': 'user', 'operations': [operation]})}}]}, 'tool_calls'
        reply = {'id': 'fixture', 'choices': [{'index': 0, 'finish_reason': finish}],
                 'usage': {'prompt_tokens': 10, 'completion_tokens': 10, 'total_tokens': 20}}
        if body.get('stream'):
            reply['choices'][0]['delta'] = message
            payload, kind = f'data: {json.dumps(reply)}\n\ndata: [DONE]\n\n'.encode(), 'text/event-stream'
        else:
            reply['choices'][0]['message'] = message
            payload, kind = json.dumps(reply).encode(), 'application/json'
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def peer():
    server = ThreadingHTTPServer(('127.0.0.1', 0), MemoryModel)
    server.requests, server.operation = [], None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _seed(home, url, in_place=True):
    (home / 'memories').mkdir(parents=True, exist_ok=True)
    (home / 'memories' / 'USER.md').write_text(f'{OLD}\n§\n{KEPT}', encoding='utf-8')
    names = ('original', 'summary')
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False}, 'memory': {'nudge_interval': 0},
        'model': {'provider': 'custom', 'default': 'original', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False},
                      'compression': {'provider': 'custom', 'model': 'summary', 'base_url': url}},
        'platform_toolsets': {'cli': ['memory']},
        'compression': {'protect_first_n': 1, 'protect_last_n': 2, 'min_tail_user_messages': 1, 'in_place': in_place},
    }), encoding='utf-8')
    (home / 'models_dev_cache.json').write_text(json.dumps({'custom': {'id': 'custom', 'models': {
        name: {'id': name, 'name': name, 'limit': {'context': 1000000, 'output': 4000}} for name in names}}}),
        encoding='utf-8')


@pytest.mark.parametrize(('change', 'in_place'), [('patch', True), ('patch', False), ('none', True)])
def test_compress_mutation_lets_the_next_turn_reload_memory(tmp_path, peer, change, in_place):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    _seed(home, url, in_place)
    peer.operation = OPERATIONS[change]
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

                def terminal():
                    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
                        row = db.execute('SELECT status FROM session_admissions WHERE request_id=?', (text,)).fetchone()
                    return row and row[0] == 'terminal'
                await async_wait_until(terminal, timeout=30, what=f'{text} terminal')
                return _system(peer.requests[-1])

            before = [await turn(text) for text in ('HELLO', 'CHANGE_PREFERENCE', *(f'LATER_{i}' for i in range(7)))]
            # The saved change alone never touches the cached prompt.
            assert set(before) == {before[0]} and OLD in before[0]
            _expect((home / 'memories' / 'USER.md').read_text(encoding='utf-8'), change)
            state = await call('session.resume', session_id=sid)
            result = await call('session.mutate', session_id=sid, request_id='compress', operation='compress',
                                payload={}, expected_revision=state['revision'],
                                expected_generation=state['execution_generation'])
            assert (result['target_session_id'] == result['previous_target_session_id']) is in_place
            first = await turn('AFTER_COMPRESSION')
            assert 'SUMMARY_OF_EARLIER_TURNS' in json.dumps(peer.requests[-1]['messages'][1:])
            return before[0], first, await turn('ONE_MORE')

    with daemon(root, home, env, barrier=False) as (_, desc):
        before, first, second = asyncio.run(run(desc))
    _expect(first, change)
    assert second == first
    if change == 'none':
        assert first == before
