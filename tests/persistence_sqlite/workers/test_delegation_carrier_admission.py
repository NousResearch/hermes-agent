"""Same-turn delegation admission survives the typed SQLite boundary and receipted worker appends."""

import os

import pytest

from persistence import DelegationClaimLostError
from persistence.conversation.messages import NewMessage
from persistence.workers.delegations import WorkerDelegationClaim, WorkerDelegationCompletion, WorkerDelegationDispatch
pytest_plugins = ["tests.persistence_sqlite.workers._runtime_worker"]


def _dispatch(persistence, store):
    identity = dict(store.scope, worker_pid=os.getpid(), worker_birth=1.0)
    policy = {'result_delivery': 'with_work', 'parent_turn_id': 'turn'}
    task = {'goal': 'inert', **policy}
    persistence.worker_executions.dispatch_delegation(**identity, sequence=1,
        dispatch=WorkerDelegationDispatch('unit', task, 1.0, '', 'owned', '', ''), owner_started_at=None)
    event = dict(type='async_delegation', delegation_id='unit', status='completed', completed_at=2.0,
                 parent_session_id='owned', **policy)
    persistence.worker_executions.complete_delegation(**identity, sequence=2,
        completion=WorkerDelegationCompletion(event, {'summary': 'evidence'}))
    assert persistence.worker_executions.claim_delegation_delivery(**identity, sequence=3,
        claim=WorkerDelegationClaim('unit', 'private-token'))
    return identity


@pytest.mark.parametrize('writer', ['owner', 'worker', 'compression'])
@pytest.mark.parametrize('lost', [False, True])
def test_typed_carrier_admission_rolls_back_repairs_or_reconciles_commit(worker, writer, lost):
    persistence, store = worker
    _dispatch(persistence, store)
    holder = persistence.holder()
    old = persistence.messages.append_batch('owned', [NewMessage('assistant', '', tool_calls=({
        'id': 'call', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}},))])
    stamp = old.outcomes[0]
    baseline = [tuple(row) for row in holder._read_all('SELECT * FROM messages ORDER BY id')]
    rows = [
        {'role': 'assistant', 'content': 'repaired prefix', '_row_id': int(stamp.id),
         '_db_row_snapshot': stamp.db_row_snapshot, 'message_uid': stamp.message_uid,
         'tool_calls': [{'id': 'call', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': 'call', 'tool_name': 'terminal', 'content': 'original evidence',
         'display_metadata': {'delegation_delivery': 'tool_boundary', 'delegation_event_ids': ['unit']},
         '_delegation_delivery_claims': {'unit': 'private-token'}},
    ]
    if lost:
        assert persistence.coordination.release_delivery(delegation_id='unit', claim_id='private-token')
        assert persistence.coordination.claim_delivery(delegation_id='unit', claim_id='foreign-token')
    before_revision = holder._read_one('SELECT runtime_revision FROM sessions WHERE id=?', ('owned',))[0]

    def append():
        if writer == 'owner':
            return persistence.messages.append_batch('owned', [NewMessage.from_live(row) for row in rows])
        if writer == 'worker':
            return persistence.worker_executions.append_transcript(**store.scope, sequence=4, messages=rows)
        return persistence.worker_executions.append_compression_transcript(**store.scope, sequence=4, messages=rows,
            compression_lock_holder=None, turn_lease_holder=None, turn_lease_ttl_seconds=300.0)

    if lost:
        if writer == 'owner':
            with pytest.raises(DelegationClaimLostError):
                append()
        else:
            result = append()
            assert result.delegation_claim_lost and result.count == 0 and not result.annotations
        assert [tuple(row) for row in holder._read_all('SELECT * FROM messages ORDER BY id')] == baseline
        assert holder._read_one('SELECT runtime_revision FROM sessions WHERE id=?', ('owned',))[0] == before_revision
        assert persistence.coordination.delivery_claim_status(delegation_id='unit', claim_id='private-token') == ('pending', False)
        assert not persistence.coordination.renew_delivery(delegation_id='unit', claim_id='private-token')
        assert persistence.coordination.delivery_claim_status(delegation_id='unit', claim_id='foreign-token') == ('pending', True)
    else:
        append()
        assert not persistence.coordination.claim_delivery(delegation_id='unit', claim_id='contender')
        assert persistence.coordination.delivery_claim_status(delegation_id='unit', claim_id='private-token') == ('delivered', False)
        saved = holder._read_all('SELECT role,content,display_metadata FROM messages ORDER BY id')
        assert [row['content'] for row in saved] == ['repaired prefix', 'original evidence']
        assert 'private-token' not in str([tuple(row) for row in saved])


def test_worker_claim_status_and_renew_keep_exact_ownership(worker):
    persistence, store = worker
    identity = _dispatch(persistence, store)
    workers = persistence.worker_executions
    assert workers.delivery_delegation_status(**identity, sequence=4,
        claim=WorkerDelegationClaim('unit', 'private-token')) == {'state': 'pending', 'owned': True}
    assert workers.renew_delegation_delivery(**identity, sequence=5, claim=WorkerDelegationClaim('unit', 'private-token'))
    assert not workers.renew_delegation_delivery(**identity, sequence=6, claim=WorkerDelegationClaim('unit', 'foreign-token'))
    assert workers.delivery_delegation_status(**identity, sequence=7,
        claim=WorkerDelegationClaim('unit', '')) == {'state': 'pending', 'owned': False}
    assert persistence.coordination.get_delegation(delegation_id='unit').delivery_attempts == 1
