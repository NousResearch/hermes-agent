"""The meeting skill reaching a session through `-s` preload or `/meeting-action-items` (never through the
``skill_view`` tool call) marks that session before the content is handed out (WORK-043). Driven against a
real gateway daemon in a disposable home; markers are read back from its own ``state.db``."""
import asyncio
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import signal
import sqlite3
import threading

import pytest

from agent.meeting_recall import _session_prefix
from tests.gateway.fixtures.local_recovery_probe import Model, daemon, rpc, websocket
from tests.fixtures.child_env import hermes_child_env


def _skill(home, name, body):
    (home / 'skills' / name).mkdir(parents=True)
    (home / 'skills' / name / 'SKILL.md').write_text(f'---\nname: {name}\ndescription: fixture\n---\n\n# {name}\n{body}\n')


@pytest.mark.platforms("linux")
def test_preload_and_slash_meeting_skill_mark_their_own_session_once(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    peer.release.set()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    # The bundled skill, synced into this disposable home by the daemon itself (no fixture copy).
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'meeting-fixture', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}},
    }))
    _skill(home, 'plain-fixture', 'PLAIN_SKILL_BODY')
    env = hermes_child_env(('PATH', 'LANG', 'TZ', 'TIRITH_ENABLED'))
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               PYTHONUNBUFFERED='1', OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url)

    def markers(sid=None):
        with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
            prefix = _session_prefix(sid) if sid else 'meeting_recall:'
            return [k for (k,) in db.execute('SELECT key FROM state_meta WHERE key LIKE ?', (prefix + '%',))]

    async def probe(desc):
        async with websocket(home, desc) as ws:
            async def create(request_id, **params):
                reply = await rpc(ws, 'session.create', request_id=request_id, source='gui', toolsets=[], **params)
                assert 'result' in reply, reply
                return reply['result']['session_id']

            async def slash(sid, command):
                reply = await rpc(ws, 'slash.exec', session_id=sid, command=command)
                assert reply.get('result', {}).get('type') == 'skill', reply
                return reply['result']['message']

            preloaded = await create('preload', skills=['meeting-action-items'])
            assert len(markers(preloaded)) == 1  # marked at creation, before any turn serves the preload
            plain = await create('plain-preload', skills=['plain-fixture'])
            assert markers(plain) == []

            chat = await create('chat')
            # Text naming the skill (an instruction to another skill) is never a meeting signal.
            assert 'PLAIN_SKILL_BODY' in await slash(chat, 'plain-fixture summarize meeting-action-items')
            assert markers(chat) == []
            for command in ('meeting-action-items', 'meeting-action-items again',
                            'plain-fixture /meeting-action-items stacked'):
                assert '# Meeting Action Items' in await slash(chat, command)
                assert len(markers(chat)) == 1, command  # marked before the content returns, never duplicated
            assert len(markers()) == 2

            # After /new the slash marks the transcript the turn lands in, never the old conversation.
            logical = await create('reset-chat')
            reset = await rpc(ws, 'session.mutate', session_id=logical, request_id='reset', expected_revision=0,
                              expected_generation=0, operation='reset', payload={})
            target = reset['result']['target_session_id']
            assert target != logical, reset
            assert '# Meeting Action Items' in await slash(logical, 'meeting-action-items')
            assert (len(markers(target)), markers(logical)) == (1, [])

            # A tag write that fails after the creation committed: neither the exact request_id retry nor a
            # resume may serve the frozen preload untagged; once the store accepts the tag, the retry tags it.
            with sqlite3.connect(home / 'state.db') as db:
                db.execute("CREATE TRIGGER refuse_meeting_tag BEFORE INSERT ON state_meta "
                           "WHEN NEW.key LIKE 'meeting_recall:%' BEGIN SELECT RAISE(ABORT, 'tag refused'); END")
            for attempt in range(2):
                reply = await rpc(ws, 'session.create', request_id='refused-tag', source='gui', toolsets=[],
                                  skills=['meeting-action-items'])
                assert 'error' in reply, (attempt, reply)
            sid = next(row for (row,) in sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True).execute(
                "SELECT id FROM sessions WHERE id NOT IN (?, ?, ?) ORDER BY started_at DESC LIMIT 1",
                (preloaded, chat, plain)))
            assert 'error' in await rpc(ws, 'session.resume', session_id=sid)
            assert markers(sid) == []
            assert await create('plain-while-refused', skills=['plain-fixture'])  # ordinary creates unaffected
            with sqlite3.connect(home / 'state.db') as db:
                db.execute('DROP TRIGGER refuse_meeting_tag')
            assert await create('refused-tag', skills=['meeting-action-items']) == sid
            assert len(markers(sid)) == 1

    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            assert not peer.requests  # resolution alone served nothing to a model
            proc.send_signal(signal.SIGINT)
            assert proc.wait(timeout=20) == 0
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
