"""A clarify question is not skipped while someone fills in its card (``clarify.activity``).

Driven through the real dispatcher against both of the owner's real waits: a question set
(``ask_clarify_batch``) and a single question (``wait_for_response`` with its durable record, which
refuses an answer past its deadline).
"""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from approval import clarify_gateway
from gateway.config import Platform
from tests.gateway import test_prompt_restore_across_restart as prompt_owner
from tests.waiting import async_wait_until

owner = prompt_owner.owner  # the fixture: a real authority over a real state.db
TIMEOUT_S = 3
QUESTION = {'qid': 'q0', 'question': 'Where?', 'choices': ['staging', 'prod'], 'multi_select': False}


class _Peer:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)
        return True

    def close(self):
        pass


async def _ask_batch(authority, sid):
    from gateway.session_clarify_batch import ask_clarify_batch
    peer, out = _Peer(), {}
    authority.sessions[sid].event_stream.fanout.attach(peer)
    turn = SimpleNamespace(_approval_owner=(authority, sid, 1), _ctx=SimpleNamespace(
        source=SimpleNamespace(platform=Platform.LOCAL), agent_holder=[SimpleNamespace(_interrupt_requested=False)]))
    worker = threading.Thread(target=lambda: out.update(ask_clarify_batch(turn, [QUESTION])), daemon=True)
    worker.start()
    await async_wait_until(lambda: any(f.get('method') == 'clarify' for f in peer.frames), what='the batch was asked')
    request_id = next(f['id'] for f in peer.frames if f.get('method') == 'clarify')
    answer = {'method': 'clarify.lock', 'params': {'request_id': request_id, 'question_id': 'q0', 'answer': 'staging'}}
    return request_id, worker, answer, lambda: (out.get('outcome'), out.get('answers', {}).get('q0'))


async def _ask_single(authority, sid, generation):
    live, out = authority.sessions[sid], {}
    entry = clarify_gateway.register('q-single', live.route, 'Where?', ['staging', 'prod'])
    await asyncio.to_thread(authority.register_clarify, sid, generation, entry, timeout_s=TIMEOUT_S)
    worker = threading.Thread(
        target=lambda: out.update(answer=clarify_gateway.wait_for_response('q-single', TIMEOUT_S)), daemon=True)
    worker.start()
    await async_wait_until(lambda: entry.wait_window is not None, what='the wait started')
    answer = {'method': 'clarify.respond', 'params': {
        'session_id': sid, 'execution_generation': generation, 'prompt_id': 'q-single', 'answer': 'staging'}}
    return 'q-single', worker, answer, lambda: ('submitted' if out['answer'] else 'timed_out', out['answer'])


@pytest.mark.asyncio
@pytest.mark.usefixtures('authority_cwd_in_tmp')
@pytest.mark.parametrize('kind', ['batch', 'single'])
@pytest.mark.parametrize('touched', [True, False])
async def test_a_question_waits_for_whoever_is_filling_in_its_card(owner, monkeypatch, kind, touched):
    from gateway.session_controls import AuthorityConnection
    monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: TIMEOUT_S)
    _runner, authority, ref = await owner()
    sid = ref.session_id
    generation = await prompt_owner._running_turn(authority, ref)
    connection = AuthorityConnection(authority, _Peer(), {'user_id': 'test-owner'}, operator=True)
    try:
        resumed = await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
        assert 'result' in resumed, resumed
        request_id, worker, answer, outcome = await (
            _ask_batch(authority, sid) if kind == 'batch' else _ask_single(authority, sid, generation))
        asked = time.monotonic()
        while touched and time.monotonic() < asked + TIMEOUT_S * 1.7:
            reply = await connection.dispatch({'id': 2, 'method': 'clarify.activity', 'params': {
                'session_id': sid, 'request_id': request_id}})
            assert reply.get('result') == {'status': 'ok'}, reply
            await asyncio.sleep(0.3)
        if touched:
            replied = await connection.dispatch({'id': 3, **answer})
            assert replied.get('result', {}).get('status') in ('ok', 'resolved'), replied
        await asyncio.to_thread(worker.join, 20)
        assert outcome() == (('submitted', 'staging') if touched else ('timed_out', None))
        late = await connection.dispatch({'id': 4, 'method': 'clarify.activity', 'params': {
            'session_id': sid, 'request_id': request_id}})
        assert late.get('result') == {'status': 'expired'}, 'a question that ended is not brought back'
    finally:
        await connection.close()
