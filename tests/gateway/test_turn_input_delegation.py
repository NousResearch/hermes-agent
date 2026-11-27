"""Delegation inherits profile context, never the parent's input projection transport."""
import asyncio
import json
from pathlib import Path

import pytest

from tests.gateway.fixtures.local_recovery_probe import daemon, rpc, websocket
from tests.gateway.test_managed_worker_delegation import _rows, _setup, _submit
from tests.waiting import async_wait_until

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('managed', [False, True])
@pytest.mark.parametrize('mode', ['inline', 'background'])
def test_child_input_never_enters_parent_transcript(tmp_path, managed, mode):
    home, peer, url, env = _setup(tmp_path)
    config = json.loads((home / 'config.yaml').read_text())
    config['gateway']['managed_workers'] = managed
    config['delegation'] = {'gateway_mode': mode}
    (home / 'config.yaml').write_text(json.dumps(config))

    async def exercise(desc):
        if managed or mode == 'inline':
            sid = await _submit(home, desc, url, 'DELEGATE')
        else:
            async with websocket(home, desc) as ws:
                created = await rpc(ws, 'session.create', request_id='parent', source='tui', cwd=str(home),
                                    model='m', provider='custom', base_url=url, api_key='loopback-only',
                                    toolsets=['delegation', 'todo'], ignore_rules=True)
                sid = created['result']['session_id']
                assert 'result' in await rpc(ws, 'prompt.submit', session_id=sid, input_id='run', text='DELEGATE')
        await async_wait_until(lambda: _rows(home,
            "SELECT status FROM session_admissions WHERE request_id='run'") == [('terminal',)],
            timeout=120, interval=.1, what='parent terminal')
        await async_wait_until(lambda: bool(_rows(home,
            "SELECT m.id FROM messages m JOIN sessions s ON s.id=m.session_id "
            "WHERE s.parent_session_id=? AND m.role='assistant' AND m.content='CHILD_RESULT_42'", sid)),
            timeout=120, interval=.1, what='child result persisted')
        async with websocket(home, desc) as ws:
            snap = (await rpc(ws, 'session.events.since', session_id=sid,
                              replay_epoch='', last_sequence=0))['result']
            snap = (await rpc(ws, 'session.events.since', session_id=sid,
                              replay_epoch=snap['epoch'], last_sequence=0))['result']
        projections = [e['payload'] for e in snap['events'] if e.get('payload', {}).get('input_row')]
        parents = _rows(home, 'SELECT id,role,content FROM messages WHERE session_id=?', sid)
        children = _rows(home, 'SELECT m.id FROM messages m JOIN sessions s ON s.id=m.session_id '
                         'WHERE s.parent_session_id=?', sid)
        print('DELEGATION_PROJECTION_RECEIPT', json.dumps({
            'managed': managed, 'mode': mode, 'projections': projections,
            'parent_rows': parents, 'child_rows': children, 'model': peer.seen}))
        tools = [json.loads(r[2]) for r in parents if r[1] == 'tool']
        if mode == 'inline':
            assert any('CHILD_RESULT_42' in r[2] for r in parents if r[1] == 'tool'), 'child must join'
        elif managed:
            # Managed workers end with the turn, so their existing contract joins instead of detaching.
            assert any('SYNCHRONOUSLY' in t.get('note', '') for t in tools)
        else:
            assert any(t.get('mode') == 'background' for t in tools), 'must exercise actual background dispatch'
        assert projections, 'parent input provenance must still publish'
        assert not ({p['input_row_id'] for p in projections} & {r[0] for r in children}), 'child input entered parent wire'
        assert all(p['input_row_id'] in {r[0] for r in parents} for p in projections)

    try:
        with daemon(ROOT, home, env, barrier=False) as (_, desc):
            asyncio.run(exercise(desc))
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
