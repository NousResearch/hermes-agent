"""The negotiated batch projection shares the native waiter, never a scalar prompt."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from gateway.session_clarify_batch import ask_clarify_batch
from gateway.session_events import SessionEvents
from gateway import session_server_requests as requests
from tests.gateway.fixtures.canonical_batch_owner import QUESTIONS, Peer, in_process_batch_owner
from tests.waiting import wait_until


def _open(pool, events, *peers):
    authority = in_process_batch_owner(events, *peers, profile_id='owner', generation=7)
    turn = SimpleNamespace(_approval_owner=(authority, 's', 7), _ctx=SimpleNamespace())
    waiter = pool.submit(ask_clarify_batch, turn, QUESTIONS)
    wait_until(lambda: waiter.done() or all(peer.frames for peer in peers), timeout=3)
    if waiter.done():
        raise AssertionError(f'premature settlement: {waiter.result()}')
    return waiter


def test_canonical_projection_and_legacy_request_share_one_waiter(monkeypatch):
    monkeypatch.setattr('approval.clarify_gateway.get_clarify_timeout', lambda: 3)
    events = SessionEvents()
    canonical, legacy, unregistered = Peer(), Peer(), Peer()
    canonical.canonical_clarify_projection = True
    for peer in (canonical, legacy, unregistered):
        events.fanout.attach(peer)
    with ThreadPoolExecutor(1) as pool:
        waiter = _open(pool, events, canonical, legacy)
        opening = canonical.frames[0]
        assert opening['method'] == 'event'
        assert opening['params']['type'] == 'clarify.batch.request'
        projection = opening['params']['payload']
        rid = projection['request_id']
        assert legacy.frames[0]['id'] == rid and legacy.frames[0]['method'] == 'clarify'
        assert not any(f.get('method') == 'clarify' for f in canonical.frames)
        assert projection['identity'] == {'profile_id': 'owner', 'authority_epoch': 1,
                                          'stream_id': events._key, 'execution_generation': 7}
        assert requests.canonical_batches(events, 's') == [projection]
        assert requests.open_requests(events, 's', canonical=True) == []
        assert len(requests.open_requests(events, 's')) == 1
        result = {'answers': {'q0': '', 'q1': None}, 'outcome': 'submitted'}
        assert requests.resolve({'id': rid, 'result': result}, transport=legacy)
        assert waiter.result(timeout=2) == result
    assert not any(frame.get('id') == rid or frame.get('params', {}).get('type') == 'clarify.batch.request'
                   for frame in unregistered.frames)
    assert requests.canonical_batches(events, 's') == []


def test_native_only_open_does_not_publish_but_can_recover_on_canonical_socket(monkeypatch):
    monkeypatch.setattr('approval.clarify_gateway.get_clarify_timeout', lambda: 3)
    events, native, reconnect = SessionEvents(), Peer(), Peer()
    events.fanout.attach(native)
    with ThreadPoolExecutor(1) as pool:
        waiter = _open(pool, events, native)
        rid = native.frames[0]['id']
        assert events.sequence == 0
        assert requests.lock_answer(rid, 'q0', 'red', transport=native, session_ok=lambda *_: True) == ['q1']
        events.fanout.detach(native)
        reconnect.canonical_clarify_projection = True
        events.fanout.attach(reconnect)
        raw, (batch,) = requests.replay_batch_requests(events, 's', reconnect, entitled=True)
        assert not raw and batch['replayed'] and batch['request_id'] == rid
        assert batch['answers'] == {'q0': 'red'}
        assert requests.lock_answer(rid, 'q1', '', transport=reconnect, identity=batch['identity'],
                                    session_ok=lambda *_: True) == []
        assert waiter.result(timeout=2) == {'answers': {'q0': 'red', 'q1': ''}, 'outcome': 'submitted'}
