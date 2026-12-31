"""A managed worker's turn lease survives its periodic refresh (the store is the agent's session_db)."""
import time
from types import SimpleNamespace

import pytest

from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError, WorkerStoreContention
from agent.turn_facade_lease import LEASE_TTL_SECONDS, DurableTurnLease


def test_managed_worker_turn_survives_lease_refresh_tick(tmp_path):
    sent = []

    def rpc(method, **params):
        sent.append((method, params['operation'], params['payload']))
        return {'value': True}

    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    interrupts = []
    agent = SimpleNamespace(session_id='s', interrupt=lambda message, **kwargs: interrupts.append(message))
    lease = DurableTurnLease(agent, store, 's', 'holder', expires_at=time.time() + LEASE_TTL_SECONDS)
    lease.turn_active = True
    try:
        before = lease._authority_deadline
        assert lease.refresh_tick() is None
        assert interrupts == [] and lease.interrupt_message is None
        assert sent == [('worker.persist', 'turn.renew', {'holder': 'holder', 'ttl_seconds': LEASE_TTL_SECONDS})]
        assert lease._authority_deadline >= before
    finally:
        store.close()


def _contended_store(tmp_path, *, locked_holder):
    """A store whose owner answers while a sibling writer holds the state.db writer, then doesn't.

    The refusal is exactly what the worker RPC layer raises for the gateway's 5001
    ``data.reason == 'storage_contention'`` (run 1031's wire), so this exercises the real
    classification chain: wire reason -> ``WorkerStoreContention`` -> retryable latch -> refresher defer.
    """

    def rpc(method, **params):
        if locked_holder['locked']:
            raise WorkerStoreContention('storage_unavailable')
        if params['operation'] == 'transcript.append':
            return {'value': True, 'count': len(params['payload']['messages']), 'annotations': [{}] * len(params['payload']['messages'])}
        return {'value': True}

    return RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')


def test_a_busy_writer_refusal_defers_refresh_ticks_instead_of_killing_the_turn(tmp_path, caplog):
    """Run 1031 replay: a writer held past the renewal patience must defer with the designed
    retry warning, re-probe the SAME journal entry once the writer moves on, keep the lease (and
    the turn) alive, and still land the durable final save."""
    locked = {'locked': True}
    store = _contended_store(tmp_path, locked_holder=locked)
    interrupts = []
    agent = SimpleNamespace(session_id='s', interrupt=lambda message, **kwargs: interrupts.append(message))
    lease = DurableTurnLease(agent, store, 's', 'holder', expires_at=time.time() + LEASE_TTL_SECONDS)
    lease.turn_active = True
    try:
        with caplog.at_level('WARNING', logger='run_agent'):
            assert lease.refresh_tick() is None  # refused: the designed defer, not an interrupt
        assert interrupts == [] and lease.interrupt_message is None
        assert any('hit a SQLite lock; will retry' in record.getMessage() for record in caplog.records)
        # The failure is latched but retryable: the entry stays the journal's next pending one.
        assert store.failure == 'storage_unavailable' and store._failure_retryable
        assert [entry['operation'] for entry in store.journal['pending']] == ['turn.renew']
        locked['locked'] = False
        before = lease._authority_deadline
        assert lease.refresh_tick() is None  # re-probe lands on the same entry; renewal lands
        assert store.failure is None and not store.journal['pending']
        assert lease._authority_deadline > before and interrupts == []
        # And the turn's durable final save lands on the next write.
        assert store.append_messages_batch('s', [{'role': 'user', 'content': 'final'}]) == 1
        assert not store.journal['pending'] and interrupts == []
    finally:
        store.close()


def test_a_busy_writer_refusal_defers_an_admission_behind_the_same_writer(tmp_path):
    """The wire contention reason also restores ``acquire_turn_lease_waiting``'s designed
    contention deferral for admission (it catches StoreContention; a bare
    'storage_unavailable' string propagated and failed the admission)."""
    locked = {'locked': True}
    store = _contended_store(tmp_path, locked_holder=locked)
    notices = []
    timer = {'at': time.monotonic() + 0.2}

    def should_abort():
        if time.monotonic() >= timer['at']:
            locked['locked'] = False
        return False

    try:
        assert store.acquire_session_turn_lease(
            's', 'holder', wait_seconds=5, poll_interval_seconds=0.01,
            on_contended=lambda: notices.append(1), should_abort=should_abort)
        assert notices, 'the wait must report the contention deferral, not swallow it'
    finally:
        store.close()


def test_a_generic_storage_failure_stays_sticky_until_retry_or_adoption(tmp_path):
    """The other half of the split: a non-contention storage failure (outcome unknown) keeps the
    pre-existing sticky contract — a later write must not re-probe past it."""
    calls = []

    def rpc(method, **params):
        calls.append(params['operation'])
        raise RuntimeError('connection reset mid-commit')

    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    try:
        with pytest.raises(RuntimeError, match='connection reset'):
            store.refresh_session_turn_lease('s', 'holder')
        assert store.failure == 'connection reset mid-commit' and not store._failure_retryable
        with pytest.raises(WorkerPersistenceError, match='connection reset mid-commit'):
            store.refresh_session_turn_lease('s', 'holder')
        assert calls == ['turn.renew'], 'the sticky failure must not re-send past an unknown outcome'
    finally:
        with pytest.raises(WorkerPersistenceError, match='connection reset'):
            store.close()
