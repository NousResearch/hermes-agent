"""Ledger retry durability shares the worker sequence and epoch boundary."""
import os
import time

import psutil
import pytest

from hermes_cli.process_identity import worker_birth
from agent.runtime_session_store import RuntimeSessionStore
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.mark.parametrize('split', [False, True])
@pytest.mark.parametrize('rejected', [False, True])
def test_lost_ack_reopens_owner_and_replays_same_ledger_receipt(tmp_path, split, rejected):
    from persistence.authority.coordination import OwnerStamp
    from agent.runtime_session_store import WorkerPersistenceError
    from agent.subagents.worker_ledger import WorkerDelegationLedger
    from gateway.session_worker_delegation import persist_worker_delegation
    db = storage_handle(tmp_path)
    seed_session(db, 'parent', 'cli')
    handle = storage_handle(tmp_path)
    epoch = db.runtime.begin_epoch(instance_id='first')
    db.worker_executions.register(epoch=epoch, execution_id='worker', session_id='parent',
                                  generation=0, kind='compute', adoption_secret='private')
    scope = dict(epoch=epoch, execution_id='worker', session_id='parent', generation=0,
                 pid=os.getpid(), birth=worker_birth(psutil.Process()))
    lost = [True]
    def rpc(method, **params):
        assert method == 'worker.persist'
        pid, birth = params.pop('pid'), params.pop('birth')
        result = persist_worker_delegation(handle, **params, worker_pid=pid, worker_birth=birth)
        if lost.pop() if lost else False:
            raise TimeoutError('lost_ack')
        return result
    store = RuntimeSessionStore(rpc, scope, tmp_path / 'outbox', adopted={'dispatch_receipts': True}, max_bytes=8192)
    try:
        record = dict(delegation_id='deleg_owned', goal='inert', dispatched_at=time.time(),
                      parent_session_id='parent', session_key='', origin_ui_session_id='', origin_session_id='',
                      context='共' * 800, goals=['inert', 'second'], task_indexes=[0] if split else [0, 1])
        siblings = []
        if split:
            with pytest.raises(AuthorityRefusal, match='invalid_params'):
                WorkerDelegationLedger(store).dispatch(record, [dict(record, delegation_id='overlap')])
            siblings = [dict(record, delegation_id='deleg_second', goal='second', task_indexes=[1])]
        with pytest.raises(WorkerPersistenceError, match='outbox_full'):
            WorkerDelegationLedger(store).dispatch(dict(record, goal='x' * 8192), siblings)
        occupied = 'deleg_second' if split else 'deleg_owned'
        if rejected:
            db.coordination.record_delegation_dispatch(
                delegation_id=occupied, origin_session='', origin_ui_session_id='', parent_session_id='parent',
                dispatched_at=time.time(), owner=OwnerStamp(pid=os.getpid(), started_at=None),
                task={'goal': 'original', 'registration_id': 'original'})
        with pytest.raises(TimeoutError, match='lost_ack'):
            WorkerDelegationLedger(store).dispatch(record, siblings)
        db.close()
        db = storage_handle(tmp_path)
        replacement = db.runtime.begin_epoch(instance_id='second')
        with pytest.raises(AuthorityRefusal, match='stale_epoch'):
            store.retry_pending()
        adopted = db.worker_executions.adopt(epoch=replacement, execution_id='worker', session_id='parent',
                                             generation=0, adoption_secret='private')
        store.adopt({'owner_epoch': adopted.owner_epoch})
        with pytest.raises(WorkerPersistenceError, match='unsupported_producer'):
            store.retry_pending()
        store.adopt({'owner_epoch': adopted.owner_epoch, 'dispatch_receipts': True})
        if rejected:
            db.coordination.delete_unscheduled_delegation(delegation_id=occupied, registration_id='original')
            assert not db.coordination.list_inflight_delegations()
            assert store.retry_pending() == [{'refused': 'admission_conflict'}]
            assert not db.coordination.list_inflight_delegations()
            ledger = WorkerDelegationLedger(store)
            ledger.dispatch(record, siblings)
            assert ledger.read(occupied)['state'] == 'running'
            return
        assert store.retry_pending() == [{'value': None}]
        for row in db.coordination.list_inflight_delegations():
            assert row.task['goals'] == record['goals'] and row.task['context'] == record['context']
        ledger = WorkerDelegationLedger(store)
        store.adopt({'owner_epoch': adopted.owner_epoch})
        with pytest.raises(WorkerPersistenceError, match='unsupported_producer'):
            ledger.dispatch(dict(record, task_indexes=[0]), [dict(record, delegation_id='other', task_indexes=[1])])
        store.adopt({'owner_epoch': adopted.owner_epoch, 'dispatch_receipts': True})
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            ledger.dispatch(record, siblings)
        assert ledger.read('deleg_owned')['state'] == 'running'
        # Transcript operations and ledger operations cannot consume the same sequence twice.
        db.worker_executions.persist_operation(epoch=replacement, execution_id='worker', session_id='parent', generation=0,
                                               sequence=4, operation='transcript.append', payload={'messages': [{'role': 'user', 'content': 'one'}]})
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            persist_worker_delegation(handle, epoch=replacement, execution_id='worker', session_id='parent', generation=0,
                sequence=4, operation='delegation.read', payload={'delegation_id': 'deleg_owned'},
                worker_pid=os.getpid(), worker_birth=scope['birth'])
        with raw_holder(db)._read_ctx() as conn:
            assert {row[0] for row in conn.execute('SELECT delegation_id FROM async_delegations')} == {
                'deleg_owned', *(item['delegation_id'] for item in siblings)}
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 4
    finally:
        store.close()
        db.close()


def test_receipt_fences_wrong_session_generation_and_owner_epoch(tmp_path):
    from gateway.session_worker_delegation import persist_worker_delegation
    db = storage_handle(tmp_path)
    try:
        seed_session(db, 'parent', 'cli')
        seed_session(db, 'foreign', 'cli')
        handle = storage_handle(tmp_path)
        epoch = db.runtime.begin_epoch(instance_id='first')
        db.worker_executions.register(epoch=epoch, execution_id='worker', session_id='parent',
                                      generation=0, kind='compute', adoption_secret='private')
        scope = dict(epoch=epoch, execution_id='worker', session_id='parent', generation=0,
            sequence=1, operation='delegation.read', payload={'delegation_id': 'none'},
            worker_pid=os.getpid(), worker_birth=worker_birth(psutil.Process()))
        for override, error in [({'session_id': 'foreign'}, 'permission_denied'),
                                ({'generation': 1}, 'stale_generation'),
                                ({'epoch': epoch + 1}, 'stale_epoch'),
                                ({'operation': 'execute_sql'}, 'invalid_params')]:
            with pytest.raises(AuthorityRefusal, match=error):
                persist_worker_delegation(handle, **(scope | override))
        with raw_holder(db)._read_ctx() as conn:
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 0
    finally:
        db.close()


def test_a_full_report_budget_reaches_the_worker_model_and_keeps_its_store_writable(tmp_path, monkeypatch):
    from agent import runtime_session_store
    from agent.subagents import background, worker_ledger
    from gateway.session_worker_delegation import persist_worker_delegation
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from persistence.authority import coordination as coordination_spec
    monkeypatch.setattr(runtime_session_store, '_worker_process', True)
    monkeypatch.setattr(worker_ledger, '_store', None)
    monkeypatch.setattr(coordination_spec, 'DELEGATION_MAX_DURABLE_PENDING', 1)
    background._reset_for_tests()
    token = set_hermes_home_override(str(tmp_path))
    db = storage_handle(tmp_path)
    seed_session(db, 'parent', 'cli')
    handle = storage_handle(tmp_path)
    epoch = db.runtime.begin_epoch(instance_id='first')
    db.worker_executions.register(epoch=epoch, execution_id='worker', session_id='parent',
                                  generation=0, kind='compute', adoption_secret='private')
    scope = dict(epoch=epoch, execution_id='worker', session_id='parent', generation=0,
                 pid=os.getpid(), birth=worker_birth(psutil.Process()))
    sent = []
    def rpc(method, **params):
        pid, birth = params.pop('pid'), params.pop('birth')
        sent.append(params['operation'])
        return persist_worker_delegation(handle, **params, worker_pid=pid, worker_birth=birth)
    store = RuntimeSessionStore(rpc, scope, tmp_path / 'outbox')
    try:
        store._apply('delegation.dispatch', dict(
            delegation_id='deleg_owed', task={'goal': 'inert'}, dispatched_at=time.time(), parent_session_id='parent',
            session_key='', origin_ui_session_id='', origin_session_id=''))
        started = []
        result = background.dispatch_async_delegation(
            goal='g', context=None, toolsets=None, role='leaf', model=None, session_key='', parent_session_id='parent',
            runner=lambda: started.append(True) or {'summary': 'not run'})
        assert result == {
            'status': 'rejected', 'reason': 'reports_full', 'error': background._REPORTS_FULL_ERROR,
        }
        assert started == [] and background.active_count() == 0
        # The refusal is the committed receipt of its sequence: nothing pending, nothing sticky, nothing to retract.
        assert (store.failure, store.journal['pending'], store.journal['next_sequence']) == (None, [], 3)
        assert sent == ['delegation.dispatch', 'delegation.dispatch']
        assert store._apply('delegation.read', {'delegation_id': 'deleg_owed'})['value']['state'] == 'running'
        with raw_holder(db)._read_ctx() as conn:
            assert conn.execute('SELECT COUNT(*) FROM async_delegations').fetchone()[0] == 1
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 3
    finally:
        store.close()
        db.close()
        reset_hermes_home_override(token)
        background._reset_for_tests()
