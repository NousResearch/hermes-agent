"""The agent continues a pinned Desktop chat itself: ``continue_chat`` runs the fenced rollover at the turn boundary."""
import asyncio
from contextlib import closing
import io
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.test_session_mutation_compress import SummaryModel
from tests.waiting import async_wait_until

TITLE = 'Field · Weekly field report form'
TRIGGER = 'AGENT_CONTINUE'


class ContinueModel(SummaryModel):
    """``SummaryModel``, plus: a turn whose newest user message carries ``TRIGGER`` calls ``continue_chat``
    once, then answers after the tool result."""

    def do_POST(self):
        length = int(self.headers['Content-Length'])
        raw = self.rfile.read(length)
        body = json.loads(raw)
        messages = body.get('messages') or []
        summary = any('You are a summarization agent creating a context checkpoint.' in str(m.get('content', ''))
                      for m in messages)
        last_user = next((m for m in reversed(messages) if m.get('role') == 'user'), {})
        if summary or TRIGGER not in str(last_user.get('content', '')):
            self.rfile = io.BytesIO(raw)
            return super().do_POST()
        self.server.requests.append(body)
        answered = messages and messages[-1].get('role') == 'tool'
        if answered:
            message = {'role': 'assistant', 'content': 'CONTINUE_ACK: this chat continues in a fresh context.'}
        else:
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                'index': 0, 'id': 'call-continue', 'type': 'function',
                'function': {'name': 'continue_chat', 'arguments': '{}'}}]}
        finish = 'stop' if answered else 'tool_calls'
        if body.get('stream'):
            frames = [{'id': 'fixture', 'choices': [{'index': 0, 'delta': {'role': 'assistant', **message},
                                                     'finish_reason': None}]},
                      {'id': 'fixture', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]}]
            payload = ''.join('data: ' + json.dumps(f) + '\n\n' for f in frames).encode() + b'data: [DONE]\n\n'
            kind = 'text/event-stream'
        else:
            payload = json.dumps({'id': 'fixture', 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}],
                                  'usage': {'prompt_tokens': 10, 'completion_tokens': 10, 'total_tokens': 20}}).encode()
            kind = 'application/json'
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _home(tmp_path, url, **compression):
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    cfg = {'gateway': {'multiplex_profiles': False, 'managed_workers': False},
           'model': {'provider': 'custom', 'default': 'original', 'base_url': url},
           'auxiliary': {'title_generation': {'enabled': False},
                         'compression': {'provider': 'custom', 'model': 'summary', 'base_url': url}},
           'platform_toolsets': {'cli': []},
           'tools': {'tool_search': {'defer': []}},
           'compression': {'in_place': True, 'protect_first_n': 1, 'protect_last_n': 2,
                           'min_tail_user_messages': 1, **compression}}
    (home / 'config.yaml').write_text(json.dumps(cfg))
    (home / 'models_dev_cache.json').write_text(json.dumps({'custom': {'id': 'custom', 'models': {
        name: {'id': name, 'name': name, 'limit': {'context': 1000000, 'output': 4000}}
        for name in ('original', 'summary')}}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(Path(__file__).resolve().parents[2]), OPENAI_API_KEY='loopback-only',
               OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1', HERMES_DISABLE_LAZY_INSTALLS='1')
    return home, env


def test_agent_continues_a_pinned_desktop_chat_once_and_not_a_cli_chat(tmp_path):
    root = Path(__file__).resolve().parents[2]
    peer = ThreadingHTTPServer(('127.0.0.1', 0), ContinueModel)
    peer.requests = []
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    home, env = _home(tmp_path, url)

    def rows(sql, *args):
        with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
            return db.execute(sql, args).fetchall()

    def summaries():
        return sum(any('You are a summarization agent creating a context checkpoint.' in str(m.get('content', ''))
                       for m in r.get('messages', [])) for r in peer.requests)

    async def run(desc):
        async with websocket(home, desc) as ws:
            async def call(method, **params):
                response = await rpc(ws, method, **params)
                assert 'result' in response, response
                return response['result']

            async def turn(sid, text):
                await call('prompt.submit', session_id=sid, input_id=text, text=text)
                await async_wait_until(
                    lambda: rows('SELECT status FROM session_admissions WHERE request_id=?', text) == [('terminal',)],
                    timeout=30, what=f'{text} terminal')

            # A CLI chat on the same gateway never gets the tool, and asking for it rotates nothing.
            cli = (await call('session.create', source='cli', request_id='not-desktop', toolsets=[],
                              model='original', provider='custom', base_url=url, cwd=str(tmp_path)))['session_id']
            await turn(cli, f'{TRIGGER} from the terminal')
            # The next claim runs every boundary edit first: a rotation the tool had queued lands before it.
            await turn(cli, 'CLI_AFTER')
            cli_tool = [m for r in peer.requests for m in r.get('messages', [])
                        if m.get('role') == 'tool' and m.get('tool_call_id') == 'call-continue']
            assert all('"rollover": "queued"' not in str(m.get('content')) for m in cli_tool), cli_tool
            assert rows('SELECT id FROM sessions WHERE parent_session_id=?', cli) == []
            assert summaries() == 0
            cli_requests = len(peer.requests)

            sid = (await call('session.create', source='gui', request_id='desktop',
                              model='original', provider='custom', base_url=url, cwd=str(tmp_path)))['session_id']

            async def mutate(op, payload, key):
                current = await call('session.resume', session_id=sid)
                return await call('session.mutate', session_id=sid, request_id=key, operation=op, payload=payload,
                                  expected_revision=current['revision'], expected_generation=current['execution_generation'])

            await mutate('rename', {'title': TITLE}, 'rename')
            await mutate('sidebar', {'pinned': True}, 'pin')
            for i in range(5):
                await turn(sid, f'HISTORY_{i}: Do not send the form without approval.')
            assert rows('SELECT id FROM sessions WHERE parent_session_id=?', sid) == []

            # An ordinary message; the model decides to continue the chat. No /continue, no client mutation.
            await turn(sid, f'{TRIGGER}: the context is long, carry on in a fresh one.')
            tool = [m for r in peer.requests[cli_requests:] for m in r.get('messages', [])
                    if m.get('role') == 'tool' and m.get('tool_call_id') == 'call-continue']
            assert tool and '"rollover": "queued"' in str(tool[-1].get('content')), tool
            await async_wait_until(lambda: rows('SELECT id FROM sessions WHERE parent_session_id=?', sid) != [],
                                   timeout=30, what='agent rollover successor')
            children = rows('SELECT id, title, pinned, end_reason FROM sessions WHERE parent_session_id=?', sid)
            assert len(children) == 1, children
            child = children[0][0]
            assert children[0][1:] == (TITLE, 1, None)
            assert rows('SELECT title, pinned, end_reason FROM sessions WHERE id=?', sid) == [(None, 1, 'compression')]
            # The reply was stored before the rotation: the turn finished in its own segment (the successor
            # may carry it again as part of the verbatim tail).
            assert (sid,) in rows("SELECT session_id FROM messages WHERE role='assistant' AND content LIKE 'CONTINUE_ACK%'")
            assert summaries() == 1
            assert any('Kanban board/card IDs' in str(message.get('content'))
                       for request in peer.requests for message in request.get('messages', []))
            assert not rows("SELECT 1 FROM messages WHERE role='user' AND content LIKE ?", '%Kanban board/card IDs%')
            resumed = await call('session.resume', session_id=sid)
            assert resumed['session_id'] == sid

            await turn(sid, 'FOLLOWUP_IN_SUCCESSOR')
            assert rows('SELECT session_id FROM messages WHERE content=?', 'FOLLOWUP_IN_SUCCESSOR') == [(child,)]
            assert 'SUMMARY_RETAINED_FACTS' in json.dumps(peer.requests[-1]['messages'])
            # Exactly one rotation: the boundary after the follow-up (run before this claim) rotates nothing.
            await turn(sid, 'SECOND_FOLLOWUP')
            assert rows('SELECT session_id FROM messages WHERE content=?', 'SECOND_FOLLOWUP') == [(child,)]
            assert summaries() == 1
            assert rows('SELECT id FROM sessions WHERE parent_session_id=?', child) == []
            assert rows('SELECT count(*) FROM sessions WHERE parent_session_id=? OR id=?', sid, sid) == [(2,)]

    try:
        with daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(run(desc))
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)


def test_a_refused_agent_rollover_is_reported_not_promised(tmp_path):
    """compression.checkpoint_required: the tool reports the refusal (nothing queued), nothing rotates, the
    next message stays in the same segment, and the manual /continue control is refused the same way."""
    root = Path(__file__).resolve().parents[2]
    peer = ThreadingHTTPServer(('127.0.0.1', 0), ContinueModel)
    peer.requests = []
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    home, env = _home(tmp_path, url, checkpoint_required=True)

    def rows(sql, *args):
        with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
            return db.execute(sql, args).fetchall()

    def summaries():
        return sum(any('You are a summarization agent creating a context checkpoint.' in str(m.get('content', ''))
                       for m in r.get('messages', [])) for r in peer.requests)

    async def run(desc):
        async with websocket(home, desc) as ws:
            async def call(method, **params):
                response = await rpc(ws, method, **params)
                assert 'result' in response, response
                return response['result']

            async def turn(sid, text):
                await call('prompt.submit', session_id=sid, input_id=text, text=text)
                await async_wait_until(
                    lambda: rows('SELECT status FROM session_admissions WHERE request_id=?', text) == [('terminal',)],
                    timeout=30, what=f'{text} terminal')

            sid = (await call('session.create', source='gui', request_id='desktop',
                              model='original', provider='custom', base_url=url, cwd=str(tmp_path)))['session_id']

            async def mutate(op, payload, key):
                current = await call('session.resume', session_id=sid)
                return await rpc(ws, 'session.mutate', session_id=sid, request_id=key, operation=op, payload=payload,
                                 expected_revision=current['revision'],
                                 expected_generation=current['execution_generation'])

            assert 'result' in await mutate('rename', {'title': TITLE}, 'rename')
            assert 'result' in await mutate('sidebar', {'pinned': True}, 'pin')
            for i in range(3):
                await turn(sid, f'HISTORY_{i}: Do not send the form without approval.')

            await turn(sid, f'{TRIGGER}: the context is long, carry on in a fresh one.')
            tool = [m for r in peer.requests for m in r.get('messages', [])
                    if m.get('role') == 'tool' and m.get('tool_call_id') == 'call-continue']
            assert tool, peer.requests
            content = str(tool[-1].get('content'))
            assert 'compression.checkpoint_required' in content and 'not continued' in content, content
            assert '"rollover": "queued"' not in content and '"success": true' not in content, content

            await turn(sid, 'NEXT_IN_SAME_SEGMENT')
            assert rows('SELECT session_id FROM messages WHERE content=?', 'NEXT_IN_SAME_SEGMENT') == [(sid,)]
            assert rows('SELECT id FROM sessions WHERE parent_session_id=?', sid) == []
            assert rows('SELECT title, pinned, end_reason FROM sessions WHERE id=?', sid) == [(TITLE, 1, None)]
            assert summaries() == 0

            # The manual control on the same chat: the same refusal, still no successor.
            manual = await mutate('compress', {'rollover': True}, 'manual-continue')
            assert 'compression_checkpoint_required' in json.dumps(manual), manual
            assert rows('SELECT id FROM sessions WHERE parent_session_id=?', sid) == []
            assert summaries() == 0

    try:
        with daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(run(desc))
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
