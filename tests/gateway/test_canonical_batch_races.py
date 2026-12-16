"""Actual native waiter races, overflow reentry, and terminal identity controls."""
from concurrent.futures import Future, ThreadPoolExecutor
import threading

import pytest

from gateway.session_events import SessionEvents
from gateway import session_server_requests as requests
from tests.gateway.fixtures.canonical_batch_owner import Peer, QUESTIONS, in_process_batch_owner


def _ask(events, **kwargs):
    peer = Peer()
    peer.canonical_clarify_projection = True
    events.fanout.attach(peer)
    owner = in_process_batch_owner(events, peer)
    output = Future()

    def ask():
        try:
            output.set_result(requests.ask_viewer_result(events, 's', 'clarify', {'questions': QUESTIONS},
                                                         qids=['q0', 'q1'], batch_owner=(owner, 1), **kwargs))
        except BaseException as exc:
            output.set_exception(exc)

    # A broken lock boundary should fail rather than hanging pytest exit.
    worker = threading.Thread(target=ask, daemon=True)
    worker.start()

    def result():
        worker.join(3)
        assert not worker.is_alive()
        return output.result(timeout=0)

    return peer, result


def test_overflow_callback_can_snapshot_and_withdraw():
    events = SessionEvents()
    events.fanout._MAX_PENDING_FRAMES = 0
    observed = threading.Event()

    def overflow(transport):
        assert len(requests.canonical_batches(events, 's')) == 1
        assert requests.withdraw(events, 's', 'clarify') == 1
        observed.set()

    events.on_overflow = overflow
    _, result = _ask(events, timeout=1)
    assert observed.wait(3)
    assert result() == {'answers': {}, 'outcome': 'cancelled'}


@pytest.mark.parametrize('iteration', range(8))
def test_timeout_full_result_last_lock_and_withdraw_have_one_immutable_winner(iteration):
    events = SessionEvents()
    opened, timed_wait = Future(), threading.Event()

    def observe(frame):
        if frame['params']['type'] == 'clarify.batch.request':
            opened.set_result(frame['params']['payload'])

    events.observers.add(observe)
    peer, finish = _ask(events, timeout=.25, cancelled=timed_wait.set)
    projection = opened.result(timeout=3)
    rid, identity = projection['request_id'], projection['identity']
    options = {'identity': identity, 'transport': peer, 'session_ok': lambda *_: True}
    assert requests.lock_answer(rid, 'q0', None, **options) == ['q1']
    ready = [threading.Event() for _ in range(3)]

    def settle(index):
        ready[index].set()
        if index == 0:
            return requests.resolve({'id': rid, 'result': {'answers': {'q1': ''}, 'outcome': 'submitted'}}, **options)
        if index == 1:
            return requests.lock_answer(rid, 'q1', 'locked', **options)
        return requests.withdraw(events, 's', 'clarify')

    with ThreadPoolExecutor(max_workers=3) as pool:
        with events.lock:
            contenders = [pool.submit(settle, i) for i in range(3)]
            assert all(flag.wait(3) for flag in ready)
            assert timed_wait.wait(3), 'actual waiter never reached its timeout boundary'
        results = [future.result(timeout=3) for future in contenders]
    result = finish()
    winners = (results[0] is True, results[1] == [], results[2] == 1)
    assert sum(winners) <= 1
    expected = {
        (True, False, False): {'answers': {'q0': None, 'q1': ''}, 'outcome': 'submitted'},
        (False, True, False): {'answers': {'q0': None, 'q1': 'locked'}, 'outcome': 'submitted'},
        (False, False, True): {'answers': {'q0': None}, 'outcome': 'cancelled'},
        (False, False, False): {'answers': {'q0': None}, 'outcome': 'timed_out'},
    }[winners]
    assert result == expected
    assert not requests.resolve({'id': rid, 'result': {'answers': {'q0': 'late'}}}, **options)
    assert requests.lock_answer(rid, 'q0', 'late', **options) is None
    assert result == expected
    assert requests.canonical_batches(events, 's') == []
    assert requests.open_requests(events, 's') == []
    replay = events.since(events.epoch, 0)
    assert not any(f['type'] == 'clarify.batch.request' for f in replay['events'])
    withdrawals = [f['payload'] for f in replay['events'] if f['type'] == 'request.cancel']
    reason = 'timeout' if result['outcome'] == 'timed_out' else 'resolved'
    assert withdrawals == [{'id': rid, 'method': 'clarify', 'reason': reason, 'identity': identity}]
    assert all('answers' not in f for f in withdrawals)
