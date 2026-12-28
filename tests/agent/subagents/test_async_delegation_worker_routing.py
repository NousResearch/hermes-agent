"""Worker routing never falls through to raw canonical SQLite."""
from concurrent.futures import ThreadPoolExecutor
import os
import queue
import sqlite3
import time

import pytest

from agent import runtime_session_store
from agent.subagents import background as ledger


class Store:
    def __init__(self):
        self.scope = {'pid': os.getpid(), 'session_id': 'parent'}
        self.calls = []

    def _apply(self, operation, payload):
        self.calls.append((operation, payload))
        if operation == 'delegation.read':
            return {'value': {'delegation_id': payload['delegation_id'], 'result': {'summary': 'done'}}}
        return {'value': {'state': 'pending', 'owned': bool(payload.get('claim_id'))}
                if operation == 'delegation.status' else True}


def test_worker_ledger_paths_are_closed_and_process_scoped(monkeypatch):
    from agent.subagents import worker_ledger as worker
    monkeypatch.setattr(runtime_session_store, '_worker_process', True)
    store = Store()
    monkeypatch.setattr(worker, '_store', None)
    worker.bind_worker_delegation_store(store)
    def forbidden(*args, **kwargs):
        pytest.fail('worker opened canonical SQLite')
    monkeypatch.setattr(sqlite3, 'connect', forbidden)
    record = {'delegation_id': 'deleg_owned', 'parent_session_id': 'parent', 'goal': 'inert',
              'dispatched_at': time.time(), 'session_key': '', 'origin_session_id': '', 'origin_ui_session_id': ''}
    event = dict(record, type='async_delegation', status='completed', completed_at=time.time())
    def exercise():
        ledger._persist_dispatch(record)
        ledger.record_unit_child('deleg_owned', {'task_index': 0, 'summary': 'partial'})
        ledger._persist_completion(event, {'summary': 'done'})
        assert ledger.claim_completion_delivery('deleg_owned', 'token')
        assert ledger.defer_completion_delivery('deleg_owned', 'token')
        assert ledger.release_completion_delivery('deleg_owned', 'token')
        assert ledger.drop_completion_delivery('deleg_owned', 'token')
        assert ledger.complete_completion_delivery('deleg_owned', 'token')
        assert ledger.get_durable_delegation('deleg_owned')
        assert ledger.get_event_delivery_state(event) == 'pending'
        assert ledger.get_event_delivery_claim_status(event, 'token') == ('pending', True)
        assert ledger.renew_event_delivery(event, 'token')
        assert ledger.restore_undelivered_completions(queue.Queue()) == 0
        with pytest.raises(runtime_session_store.WorkerPersistenceError, match='owner_only'):
            ledger.recover_abandoned_delegations()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(exercise).result()
    assert {name for name, _ in store.calls} == {'delegation.' + name for name in
        ('dispatch', 'child', 'complete', 'claim', 'defer', 'release', 'drop', 'ack', 'read', 'status', 'renew')}
    assert store.calls[0][1]['task'] == {'goal': 'inert'}


@pytest.mark.parametrize("bound", [False, True])
def test_worker_admission_failure_never_opens_local_storage_or_starts_work(monkeypatch, bound):
    from agent.subagents import worker_ledger as worker

    store = Store()

    def refuse(operation, payload):
        store.calls.append(operation)
        raise runtime_session_store.WorkerPersistenceError("private failure")

    monkeypatch.setattr(runtime_session_store, '_worker_process', True)
    monkeypatch.setattr(worker, '_store', None)
    monkeypatch.setattr(ledger, '_records', {})
    monkeypatch.setattr(ledger, '_ledger', lambda: pytest.fail("opened canonical SQLite"))
    monkeypatch.setattr(ledger, '_get_executor', lambda n: pytest.fail("tried to schedule"))
    if bound:
        monkeypatch.setattr(store, '_apply', refuse)
        worker.bind_worker_delegation_store(store)
    result = ledger.dispatch_async_delegation(
        goal='inert', context=None, toolsets=None, role='leaf', model=None,
        session_key='', parent_session_id='parent', runner=lambda: pytest.fail("ran"),
    )
    assert result == {"status": "rejected", "reason": "admission_failed", "error": ledger.ADMISSION_ERROR}
    assert store.calls == (['delegation.dispatch'] if bound else [])
    assert not ledger._records
