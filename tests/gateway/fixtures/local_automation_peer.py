"""Ordinary daemon + local authenticated clients + actual terminal completion."""
import asyncio
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading

from automation_peer import Model
from local_recovery_probe import daemon, websocket, rpc
from tests.waiting import async_wait_until
from tests.fixtures.child_env import hermes_child_env


def probe(base, source):
    restart = source == 'restart'
    watch = source == 'watch'
    source = 'gui' if restart or watch else source
    root = Path(__file__).resolve().parents[3]
    home, user = base / 'state', base / 'user'
    home.mkdir(); user.mkdir()
    model = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    model.requests = []
    model.watch = watch
    model.blocked, model.release = threading.Event(), threading.Event()
    model.gate = home / 'terminal-gate'
    threading.Thread(target=model.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{model.server_port}/v1'
    cfg = {'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'local-fixture', 'base_url': url},
        'terminal': {'cwd': str(home)}, 'approvals': {'mode': 'off'},
        'auxiliary': {'title_generation': {'enabled': False}}}
    (home / 'config.yaml').write_text(json.dumps(cfg))
    env = hermes_child_env(('PATH', 'LANG', 'TZ', 'TIRITH_ENABLED'))
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
        OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')

    def rows():
        with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute('SELECT * FROM session_admissions ORDER BY seq')]

    async def wait(predicate):
        await async_wait_until(predicate, timeout=30)

    def notes():
        with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
            return db.execute("SELECT display_kind, json_extract(display_metadata, '$.display_text') FROM messages"
                              " WHERE role='user' AND content LIKE ?", ('%REAL_TERMINAL_COMPLETION%',)).fetchall()

    def noted():
        # The completion written as a note (no model call), not the input row of a turn over it.
        with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
            return db.execute("SELECT display_kind FROM messages WHERE role='user' AND content LIKE ?"
                              " AND json_extract(display_metadata, '$.completion_note') IS NOT NULL",
                              ('%REAL_TERMINAL_COMPLETION%',)).fetchall()

    def completion_turns():
        # Model calls whose newest user input is the completion: an automation turn for it.
        return [r for r in model.requests if r.get('messages') and 'REAL_TERMINAL_COMPLETION' in str(next(
            (m.get('content', '') for m in reversed(r['messages']) if m['role'] == 'user'), ''))]

    async def unviewed(desc, sid):
        # No viewer is left: the completion is committed behind the running turn and the human follower,
        # in FIFO order. A process exit joins the waiting prompt in the same turn
        # (the work goes on while no client is connected); a watch match is written into the session as a
        # note (no model call, #134889 LC-7). Either way the next turn sees it.
        await wait(lambda: any(r['principal_id'].startswith('automation:') for r in rows()))
        automatic = [r for r in rows() if r['principal_id'].startswith('automation:')]
        assert len(automatic) == 1 and automatic[0]['status'] == 'queued', automatic
        assert json.loads(automatic[0]['request_id'])[0] == ('watch_match' if watch else 'completion'), automatic
        assert automatic[0]['seq'] > next(r for r in rows() if r['request_id'] == 'follower')['seq']
        assert not notes()
        model.release.set()
        await wait(lambda: all(r['status'] == 'terminal' for r in rows()))
        await async_wait_until(noted if watch else completion_turns, timeout=120)
        await asyncio.sleep(8)  # health: allow HX013 -- proves no second turn or note arrives
        assert all(r['outcome'] == 'completed' for r in rows()), rows()
        found = notes()
        if watch:  # a watch match is a notice, not the async-result card
            assert completion_turns() == [], 'an unviewed watch match started a model turn'
            assert len(found) == 1 and found[0][0] == 'internal_notification', found
            assert len(noted()) == 1, noted()
        else:
            assert len(completion_turns()) == 1, 'the unviewed completion must resume the parent once'
            assert noted() == [], 'a resumed completion is not also a note'
            # A result card would hide the human prompt in this mixed turn.
            assert found == [(None, None)], found
            latest = next(m for m in reversed(completion_turns()[0]['messages']) if m['role'] == 'user')
            text = str(latest['content'])
            assert text.index('HUMAN_FIFO_FOLLOWER') < text.index('[Internal notification, not user input]') < text.index('REAL_TERMINAL_COMPLETION'), text
        async with websocket(home, desc) as ws:
            assert 'result' in await rpc(ws, 'session.resume', session_id=sid)
            assert 'result' in await rpc(ws, 'prompt.submit', session_id=sid, input_id='after', text='AFTER_NOTE')
            await wait(lambda: next((r['status'] for r in rows() if r['request_id'] == 'after'), '') == 'terminal')
        users = [str(m.get('content')) for m in model.requests[-1]['messages'] if m['role'] == 'user']
        assert 'AFTER_NOTE' in users[-1] and any('REAL_TERMINAL_COMPLETION' in u for u in users), users
        assert 'HUMAN_FIFO_FOLLOWER' in str(users), users
        prefixes = {json.dumps([m for m in r['messages'] if m['role'] in ('system', 'developer')], sort_keys=True)
                    for r in model.requests if r.get('messages')}
        assert len(prefixes) == 1, 'the note changed the cached system prefix'
        return {'source': source, 'ledger': rows(), 'note': found, 'observer_closed_before_completion': True}

    async def run(desc):
        async with websocket(home, desc) as ws:
            result = await rpc(ws, 'session.create', request_id='automation', source=source,
                cwd=str(home), toolsets=['terminal'])
            assert 'result' in result, result
            sid = result['result']['session_id']
            async def submit(identity, text):
                reply = await rpc(ws, 'prompt.submit', session_id=sid, input_id=identity, text=text)
                assert 'result' in reply, reply
            await submit('spawn', 'SPAWN_AUTOMATION')
            await wait(lambda: rows()[0]['status'] == 'terminal')
            assert 'REAL_TERMINAL_COMPLETION' in json.dumps(model.requests)
            if restart:
                model.gate.touch()
                await wait(lambda: any(r['principal_id'].startswith('automation:') for r in rows()))
                assert rows()[-1]['status'] == 'queued', rows()
                return {'session_id': sid, 'committed': rows()}
            await submit('held', 'HOLD_AUTOMATION')
            assert await asyncio.to_thread(model.blocked.wait, 20)
            await submit('follower', 'HUMAN_FIFO_FOLLOWER')
        # Last observer closes while owner remains in a model call.
        model.gate.touch()
        return await unviewed(desc, sid)

    try:
        with daemon(root, home, env, barrier=restart, fixture='local_automation_daemon.py') as (proc, desc):
            try:
                receipt = asyncio.run(run(desc))
                receipt['daemon_pid'] = proc.pid
                if not restart:
                    print(json.dumps(receipt))
            except BaseException:
                print((home / ('first.log' if restart else 'restart.log')).read_text()[-15000:], file=sys.stderr)
                raise
        if restart:
            pids = [receipt['daemon_pid']]
            epochs = [desc['authority_epoch']]
            async def recovered(desc):
                await wait(lambda: all(r['status'] == 'terminal' for r in rows()))
                # Leave ordinary startup/watchers running before checking zero replay.
                await asyncio.sleep(8)  # health: allow HX013 -- proves recovery replays nothing in the window
                assert len(rows()) == len(receipt['committed']), rows()
                assert rows()[-1]['outcome'] == 'completed', rows()
                async with websocket(home, desc) as ws:
                    result = await rpc(ws, 'session.resume', session_id=receipt['session_id'])
                    assert 'result' in result, result
            for _ in range(2):
                with daemon(root, home, env, barrier=False) as (proc, desc):
                    pids.append(proc.pid); epochs.append(desc['authority_epoch'])
                    asyncio.run(recovered(desc))
            texts = [next((m.get('content', '') for m in reversed(r['messages']) if m['role'] == 'user'), '')
                     for r in model.requests if r.get('messages')]
            # The committed completion outlived two owners; with no viewer it resumed the parent once.
            assert len(completion_turns()) == 1, texts
            # A standalone completion still renders as a result card, unlike a mixed turn.
            found = notes()
            assert len(found) == 1 and noted() == [], found
            assert found[0][0] == 'process_complete', found
            assert str(found[0][1]).startswith('Background Process Finished: '), found
            assert len(set(pids)) == 3 and epochs == sorted(set(epochs))
            print(json.dumps({'pids': pids, 'epochs': epochs, 'ledger': rows(),
                              'model_inputs': texts, 'lost_producer_ack': True}))
    finally:
        model.gate.touch(); model.release.set()
        model.shutdown(); model.server_close()


if __name__ == '__main__':
    probe(Path(sys.argv[1]), sys.argv[2])
