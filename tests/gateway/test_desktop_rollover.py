"""Desktop /continue rotates a pinned chat even when compression is configured in place."""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.test_session_mutation_compress import SummaryModel
from tests.waiting import async_wait_until

TITLE = 'Field · Weekly field report form'


def test_rollover_rotates_a_desktop_chat_and_refuses_other_surfaces(tmp_path):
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
           'compression': {'in_place': True, 'protect_first_n': 1, 'protect_last_n': 2,
                           'min_tail_user_messages': 1}}
    (home / 'config.yaml').write_text(json.dumps(cfg))
    (home / 'models_dev_cache.json').write_text(json.dumps({'custom': {'id': 'custom', 'models': {
        name: {'id': name, 'name': name, 'limit': {'context': 1000000, 'output': 4000}}
        for name in ('original', 'summary')}}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1',
               HERMES_DISABLE_LAZY_INSTALLS='1')

    def rows(sql, *args):
        with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
            return db.execute(sql, args).fetchall()

    async def run(desc):
        async with websocket(home, desc) as ws:
            async def call(method, **params):
                response = await rpc(ws, method, **params)
                assert 'result' in response, response
                return response['result']

            cli = (await call('session.create', source='cli', request_id='not-desktop', toolsets=[],
                              model='original', provider='custom', base_url=url, cwd=str(tmp_path)))['session_id']
            snap = await call('session.resume', session_id=cli)
            refused = await rpc(ws, 'session.mutate', session_id=cli, request_id='refuse', operation='compress',
                                payload={'rollover': True}, expected_revision=snap['revision'],
                                expected_generation=snap['execution_generation'])
            assert refused.get('error', {}).get('message') == 'invalid_params', refused
            assert 'Desktop' in json.dumps(refused['error'])

            sid = (await call('session.create', source='gui', request_id='desktop', toolsets=[],
                              model='original', provider='custom', base_url=url, cwd=str(tmp_path)))['session_id']

            async def snapshot():
                return await call('session.resume', session_id=sid)

            async def mutate(op, payload, key):
                current = await snapshot()
                return await call('session.mutate', session_id=sid, request_id=key, operation=op, payload=payload,
                                  expected_revision=current['revision'], expected_generation=current['execution_generation'])

            async def turn(text):
                await call('prompt.submit', session_id=sid, input_id=text, text=text)
                await async_wait_until(
                    lambda: rows('SELECT status FROM session_admissions WHERE request_id=?', text) == [('terminal',)],
                    timeout=30, what=f'{text} terminal')

            await mutate('rename', {'title': TITLE}, 'rename')
            await mutate('sidebar', {'pinned': True}, 'pin')
            for i in range(6):
                await turn(f'HISTORY_{i}: Do not send the form without approval.')
            result = await mutate('compress', {'rollover': True}, 'continue')
            child = result['target_session_id']
            assert result['previous_target_session_id'] == sid and child != sid
            calls = len(peer.requests)
            repeat = await mutate('compress', {'rollover': True}, 'continue-again')
            assert repeat.get('status') == 'noop' and repeat['target_session_id'] == child, repeat
            assert len(peer.requests) == calls
            assert rows('SELECT id FROM sessions WHERE parent_session_id=?', child) == []
            started = rows('SELECT started_at FROM sessions WHERE id=?', child)[0][0]
            with sqlite3.connect(home / 'state.db', timeout=5) as db:
                db.execute(
                    'INSERT INTO messages (session_id, role, content, timestamp, display_kind, active, _compressed_summary) '
                    'VALUES (?, ?, ?, ?, ?, 1, 0)',
                    (child, 'user', 'BACKGROUND_DONE', started + 5, 'process_complete'))
            after_card = await mutate('compress', {'rollover': True}, 'continue-after-completion')
            assert after_card.get('status') == 'noop' and after_card['target_session_id'] == child, after_card
            assert len(peer.requests) == calls
            assert rows('SELECT title, pinned, end_reason FROM sessions WHERE id=?', sid) == [(None, 1, 'compression')]
            assert rows('SELECT title, pinned, end_reason FROM sessions WHERE id=?', child) == [(TITLE, 1, None)]
            assert any('Kanban board/card IDs' in str(message.get('content'))
                       for request in peer.requests for message in request.get('messages', []))
            assert not rows("SELECT 1 FROM messages WHERE session_id=? AND role='user' AND content LIKE ?",
                            child, '%Kanban board/card IDs%')
            await turn('FOLLOWUP_IN_SUCCESSOR')
            assert rows('SELECT session_id FROM messages WHERE content=?', 'FOLLOWUP_IN_SUCCESSOR') == [(child,)]
            assert 'SUMMARY_RETAINED_FACTS' in json.dumps(peer.requests[-1]['messages'])

    try:
        with daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(run(desc))
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
