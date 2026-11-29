"""A worker store whose owner never answered in time must not latch itself shut.

``worker.persist`` resolves the same journal sequence to the same receipt, so a reply that
outlived the receive budget is a lost ACK, not a broken store: the entry stays durably pending
for an exact retry. Latching ``failure`` on that timeout made one slow owner reply poison every
later call in the process, so a finished turn failed at its close-time flush and the owner booked
the attempt ``unknown`` — which the dispatcher reports as ``crashed``.
"""
import pytest

from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError


class _Rpc:
    """An owner link whose next N replies time out, then recovers."""

    def __init__(self, timeouts=0, result=None):
        self.timeouts = timeouts
        self.result = {'value': 'assistant'} if result is None else result
        self.calls = 0

    def __call__(self, method, **params):
        self.calls += 1
        if self.timeouts:
            self.timeouts -= 1
            raise TimeoutError('worker_receipt_timeout')
        return self.result


@pytest.fixture
def scope():
    return {'epoch': 1, 'execution_id': 'worker', 'session_id': 'owned', 'generation': 0}


@pytest.fixture
def store(tmp_path, scope):
    made = []

    def make(rpc):
        value = RuntimeSessionStore(rpc, scope, tmp_path / 'outbox')
        made.append(value)
        return value

    yield make
    for value in made:
        value.failure = None
        value.journal['pending'] = []
        value.close()


def test_a_timeout_leaves_the_entry_pending_and_does_not_latch(store, scope):
    rpc = _Rpc(timeouts=1)
    subject = store(rpc)
    with pytest.raises(TimeoutError):
        subject._apply('session.tail_role', {})
    assert subject.failure is None
    assert len(subject.journal['pending']) == 1
    # The retry the next operation runs resolves the original receipt and commits both writes.
    assert subject._apply('session.tail_role', {}) == {'value': 'assistant'}
    assert subject.failure is None and subject.journal['pending'] == []


def test_a_lost_ack_does_not_block_later_operations(store, scope):
    rpc = _Rpc(timeouts=1)
    subject = store(rpc)
    with pytest.raises(TimeoutError):
        subject._apply('session.tail_role', {})
    # The old behaviour refused every later call with WorkerPersistenceError('pending_receipt').
    subject._apply('usage.main', {})
    assert subject.failure is None and subject.journal['pending'] == []


def test_flush_token_counts_settles_a_pending_entry(store, scope):
    rpc = _Rpc(timeouts=1)
    subject = store(rpc)
    with pytest.raises(TimeoutError):
        subject._apply('session.tail_role', {})
    assert subject.journal['pending']
    assert subject.flush_token_counts() is True
    assert subject.journal['pending'] == [] and subject.failure is None


def test_a_definitive_failure_still_latches(store, scope):
    class _Refused(_Rpc):
        def __call__(self, method, **params):
            raise WorkerPersistenceError('permission_denied')

    subject = store(_Refused())
    with pytest.raises(WorkerPersistenceError):
        subject._apply('session.tail_role', {})
    assert subject.failure == 'permission_denied'
    with pytest.raises(WorkerPersistenceError):
        subject._apply('session.tail_role', {})
