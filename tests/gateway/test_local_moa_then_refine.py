"""``/moa`` then ``/refine`` on a local session (T7).

``/moa``'s turn runs on an agent built for the preset, and that agent is dropped when the turn
settles, so no cached agent is left. ``/refine`` used to read the conversation off the cached
agent, so straight after a ``/moa`` turn it answered "Nothing to refine yet". The conversation
belongs to the session (its stored transcript), so ``/refine`` still finds it.

Real daemon (``python -m gateway.run``), ``slash.exec`` (``session_commands.execute_command``),
loopback model.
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


@pytest.mark.platforms("linux")  # the daemon is stopped with SIGINT, which raises on Windows
def test_local_refine_finds_the_conversation_after_a_moa_turn(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user, work = tmp_path / 'state', tmp_path / 'user', tmp_path / 'work'
    home.mkdir(mode=0o700)
    user.mkdir()
    work.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'refine-model', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}},
        # /moa runs the default preset: its references and aggregator stay on the loopback model.
        'moa': {'presets': {'default': {'reference_models': [{'provider': 'custom', 'model': 'refine-model'}],
                                        'aggregator': {'provider': 'custom', 'model': 'refine-model'}}}},
    }))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')
    out = {}

    async def probe(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, 'session.create', request_id='moa-refine', source='cli', toolsets=[],
                                cwd=str(work))
            sid = created['result']['session_id']

            async def submit_and_settle(input_id, text, marker=None):
                ack = (await rpc(ws, 'prompt.submit', session_id=sid, input_id=input_id, text=text))['result']

                async def terminal():
                    # A committed row can still be presented as running until message.complete is published.
                    receipt = await rpc(ws, 'prompt.receipt', session_id=sid, admission_id=ack['admission_id'])
                    return receipt['result']['status'] == 'terminal'

                await async_wait_until(terminal, timeout=45, what=f'{input_id} turn terminal')
                if marker is not None:
                    snap = (await rpc(ws, 'session.resume', session_id=sid))['result']
                    assert marker in json.dumps(snap['messages']), snap

            await submit_and_settle('warm', 'WARM_REFINE', 'RECOVERY_ACK_WARM_REFINE')
            moa = (await rpc(ws, 'slash.exec', session_id=sid, command='moa compare the options'))['result']
            out['moa'] = moa
            # The client submits /moa's rewritten turn with its own input id; it settles either way.
            await submit_and_settle('moa', moa['message'])
            reply = await rpc(ws, 'slash.exec', session_id=sid, command='refine keep the naming')
            out['refine'] = reply.get('result') or reply.get('error')
            # The review fork reaches the model with the session's conversation and the focus.
            await async_wait_until(lambda: any('keep the naming' in json.dumps(r) for r in peer.requests),
                                   timeout=30, what='the review fork reaching the model')
            review = next(r for r in peer.requests if 'keep the naming' in json.dumps(r))
            out['review_saw_conversation'] = 'WARM_REFINE' in json.dumps(review['messages'])

    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=20)
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)

    assert out['moa']['type'] == 'send', out
    refine = out['refine']
    assert refine.get('type') == 'exec', out
    assert 'Nothing to refine' not in refine['output'], ('/refine lost the conversation after /moa', out)
    assert 'Reviewing this conversation' in refine['output'] and 'keep the naming' in refine['output'], out
    assert out['review_saw_conversation'], out
