"""Same-turn carrier tokens stay owned across worker receipts and retries."""
from contextlib import contextmanager
from types import SimpleNamespace
import json
import os
import time

from hermes_cli import process_identity
import pytest

from agent.runtime_session_store import RuntimeSessionStore
from gateway.session_worker_delegation import persist_worker_delegation
from persistence.core.errors import AuthorityRefusal, DelegationClaimLostError
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.workers._executions import register_worker_execution
from persistence.sqlite.workers._gateway import worker_delegation_handlers
from persistence.sqlite.workers._receipt import mutate_worker_execution
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_session
from agent.subagents.worker_ledger import WorkerDelegationLedger


@contextmanager
def _worker(tmp_path, monkeypatch, *, delivery="with_work", complete=True):
    persistence = open_persistence(profile_scope(home=tmp_path))
    db = raw_holder(persistence)
    seed_session(persistence, 'parent', source='cli')
    epoch = begin_runtime_epoch(db, instance_id='owner')
    register_worker_execution(db, epoch=epoch, execution_id='worker', session_id='parent',
                              generation=0, kind='compute', adoption_secret='private')
    scope = dict(epoch=epoch, execution_id='worker', session_id='parent', generation=0,
                 pid=os.getpid(), birth=1.0)
    faults = {}

    def rpc(method, **params):
        assert method == 'worker.persist'
        pid, birth = params.pop('pid'), params.pop('birth')
        if params['operation'].startswith('delegation.'):
            return persist_worker_delegation(persistence, **params, worker_pid=pid, worker_birth=birth)
        hook = faults.pop('before_append', None)
        if hook:
            hook()
        result = mutate_worker_execution(db, **params)
        if faults.pop('lose_append_ack', False):
            raise TimeoutError('lost_append_ack')
        return result

    store = RuntimeSessionStore(rpc, scope, tmp_path / 'outbox')
    remote = WorkerDelegationLedger(store)
    record = dict(delegation_id='deleg_owned', parent_session_id='parent', goal='inert',
                  dispatched_at=time.time(), session_key='', origin_ui_session_id='', origin_session_id='',
                  result_delivery=delivery, parent_turn_id='turn-current' if delivery != 'after_turn' else '')
    # These tests own transaction/receipt semantics; process authentication is
    # covered by the existing worker bridge suite, not an OS subprocess here.
    with monkeypatch.context() as identity:
        identity.setattr(process_identity, 'worker_birth', lambda _proc: 1.0)
        remote.dispatch(record)
    event = dict(record, type='async_delegation', status='completed', completed_at=time.time(), summary='EVIDENCE')
    if complete:
        remote.complete(event, {'summary': 'EVIDENCE'})
        assert remote.claim('deleg_owned', 'carrier-token')
    try:
        yield persistence, db, store, remote, faults, scope, event
    finally:
        store.close()
        persistence.close()


def _carrier():
    return [
        {'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': 'call', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': 'call', 'tool_name': 'terminal', 'content': 'original EVIDENCE',
         'display_metadata': {'delegation_delivery': 'tool_boundary', 'delegation_event_ids': ['deleg_owned']},
         '_delegation_delivery_claims': {'deleg_owned': 'carrier-token'}},
    ]


@pytest.mark.parametrize('compression_append', [False, True])
def test_worker_lost_token_receipt_allows_ordinary_fallback_without_foreign_release(
        tmp_path, monkeypatch, compression_append):
    with _worker(tmp_path, monkeypatch) as (persistence, db, store, remote, faults, _scope, _event):
        assert remote.status('deleg_owned', 'carrier-token') == {'state': 'pending', 'owned': True}
        assert remote.renew('deleg_owned', 'carrier-token')
        assert not remote.renew('deleg_owned', 'foreign-token')
        rows = _carrier()

        def takeover():
            db._execute_write(lambda conn: conn.execute(
                "UPDATE async_delegations SET delivery_claim='foreign-token' WHERE delegation_id='deleg_owned'"))

        before_revision = session_row(persistence, 'parent')['runtime_revision']
        faults['before_append'] = takeover
        kwargs = {'turn_lease_ttl_seconds': 120.0} if compression_append else {}
        with pytest.raises(DelegationClaimLostError):
            store.append_messages_batch('parent', rows, **kwargs)
        # The owner rejected the carrier in its transaction, but committed that
        # refusal's receipt. A fallback is now a new outbox entry, not a poisoned retry.
        assert store.journal['pending'] == [] and store.failure is None
        assert not transcript_rows(persistence, 'parent')
        assert session_row(persistence, 'parent')['runtime_revision'] == before_revision
        assert remote.status('deleg_owned', 'carrier-token') == {'state': 'pending', 'owned': False}
        assert not remote.release('deleg_owned', 'carrier-token')
        rows[-1]['content'] = 'original'
        rows[-1].pop('_delegation_delivery_claims')
        rows[-1].pop('display_metadata')
        assert store.append_messages_batch('parent', rows, **kwargs) == 2
        tool_rows = [row for row in transcript_rows(persistence, 'parent') if row['role'] == 'tool']
        assert [row['content'] for row in tool_rows] == ['original']
        with db._read_ctx() as conn:
            assert conn.execute('SELECT delivery_claim FROM async_delegations').fetchone()[0] == 'foreign-token'
            receipts = [json.loads(row[0]) for row in conn.execute('SELECT result_json FROM worker_receipts')]
        assert sum(result.get('delegation_claim_lost') is True for result in receipts) == 1
        assert 'carrier-token' not in str(transcript_rows(persistence, 'parent'))
        assert remote.ack('deleg_owned', 'foreign-token')


def test_worker_committed_carrier_wins_takeover_and_lost_ack_replays_once(tmp_path, monkeypatch):
    with _worker(tmp_path, monkeypatch) as (persistence, db, store, remote, faults, scope, _event):
        foreign = worker_delegation_handlers('foreign-execution', scope['pid'], scope['birth'], None, None)
        for name in ('delegation.status', 'delegation.renew'):
            with pytest.raises(AuthorityRefusal, match='permission_denied'):
                db._execute_write(lambda conn: foreign[name](
                    db, conn, 'parent', {'delegation_id': 'deleg_owned', 'claim_id': 'carrier-token'}))
        owner = worker_delegation_handlers('worker', scope['pid'], scope['birth'], None, None)
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            db._execute_write(lambda conn: owner['delegation.complete'](
                db, conn, 'parent', {'event': dict(_event, parent_turn_id='foreign-turn'), 'result': {}}))
        faults['lose_append_ack'] = True
        rows = _carrier()
        with pytest.raises(TimeoutError, match='lost_append_ack'):
            store.append_messages_batch('parent', rows)
        handlers = worker_delegation_handlers('worker', scope['pid'], scope['birth'], None, None)
        contender = db._execute_write(lambda conn: handlers['delegation.claim'](
            db, conn, 'parent', {'delegation_id': 'deleg_owned', 'claim_id': 'contender'}))
        assert contender == {'value': False}
        assert len(store.retry_pending()) == 1
        assert store.journal['pending'] == [] and store.failure is None
        assert remote.status('deleg_owned', 'carrier-token') == {'state': 'delivered', 'owned': False}
        tool_rows = [row for row in transcript_rows(persistence, 'parent') if row['role'] == 'tool']
        assert [row['content'] for row in tool_rows] == ['original EVIDENCE']
        assert 'carrier-token' not in str(transcript_rows(persistence, 'parent'))
        with db._read_ctx() as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM worker_receipts WHERE result_json LIKE '%annotations%'"
            ).fetchone()[0] == 1


def test_worker_after_turn_default_keeps_ordinary_delivery(tmp_path, monkeypatch):
    with _worker(tmp_path, monkeypatch, delivery='after_turn') as (persistence, db, _store, remote, _faults, scope, event):
        assert remote.status('deleg_owned', 'carrier-token') == {'state': 'pending', 'owned': True}
        assert remote.ack('deleg_owned', 'carrier-token')
        assert remote.status('deleg_owned')['state'] == 'delivered'
        owner = worker_delegation_handlers('worker', scope['pid'], scope['birth'], None, None)
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            db._execute_write(lambda conn: owner['delegation.complete'](
                db, conn, 'parent', {'event': dict(event, result_delivery='inject', parent_turn_id='forged'),
                                    'result': {}}))
        assert transcript_rows(persistence, 'parent') == []
