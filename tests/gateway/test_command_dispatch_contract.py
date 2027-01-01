"""``/review`` and ``/refine`` answer ``command.dispatch`` within its declared wire contract.

Both methods share ``session_commands.execute_command``, which reports ``attachments_used`` for the two
commands whose own agent reads what the command carried. Only ``slash.exec``'s result declared the field,
so every ``command.dispatch`` of either command logged a contract violation. The method takes no files,
but its text can carry ``@`` references, so the answer is meaningful there too.

Real daemon (``python -m gateway.run``), loopback model. The daemon only logs a violation, so the replies
are checked here, where the suite makes the contract strict.
"""
import asyncio
import json
import signal
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.waiting import async_wait_until
from tui_gateway.contracts.registry import METHODS, check_result


@pytest.mark.platforms("linux")  # the daemon is stopped with SIGINT, which raises on Windows
def test_review_and_refine_dispatch_results_match_the_contract(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user, work = tmp_path / 'state', tmp_path / 'user', tmp_path / 'work'
    home.mkdir(mode=0o700)
    user.mkdir()
    work.mkdir()
    (work / 'notes.md').write_text('REFERENCED_NOTES\n')
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'dispatch-model', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}},
    }))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')
    out = {}

    async def probe(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, 'session.create', request_id='dispatch', source='cli', toolsets=[],
                                cwd=str(work))
            sid = created['result']['session_id']
            # Nothing to review yet: no agent took anything.
            for name in ('review', 'refine'):
                out[name] = await rpc(ws, 'command.dispatch', session_id=sid, name=name, arg='')
            ack = (await rpc(ws, 'prompt.submit', session_id=sid, input_id='warm', text='WARM_DISPATCH'))['result']

            async def terminal():
                receipt = await rpc(ws, 'prompt.receipt', session_id=sid, admission_id=ack['admission_id'])
                return receipt['result']['status'] == 'terminal'

            await async_wait_until(terminal, timeout=45, what='the warm turn settling')
            out['refine @file'] = await rpc(ws, 'command.dispatch', session_id=sid, name='refine',
                                            arg='check @file:notes.md')
            await async_wait_until(lambda: any('REFERENCED_NOTES' in json.dumps(r) for r in peer.requests),
                                   timeout=30, what='the review fork reading the referenced file')

    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=20)
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)

    used = {}
    for command, reply in out.items():
        assert 'result' in reply, (command, reply)
        check_result(METHODS['command.dispatch'], reply['result'])
        used[command] = reply['result'].get('attachments_used')
    assert used == {'review': False, 'refine': False, 'refine @file': True}, out
