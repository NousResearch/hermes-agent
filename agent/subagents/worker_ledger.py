"""Process-bound worker ledger routing through the existing durable outbox.

Binding is private runtime wiring, not model tool surface or a storage fallback.
Fresh executor/helper threads retain the registered interpreter's owner boundary.
"""
import os
import threading

from agent.runtime_session_store import WorkerPersistenceError, call_off_event_loop, is_worker_process
from persistence import AuthorityRefusal
from persistence.authority.coordination import DELEGATION_ROUTE_KEYS, DELEGATION_TASK_FIELDS
from persistence.workers.delegations import SHARED_DISPATCH_KEYS, dispatch_units

_store = None
_lock = threading.Lock()
# The ``field`` the owner's own raise of a receipted dispatch refusal names, so both paths report the same check.
_RECEIPT_REFUSAL_FIELDS = {'delegation_capacity': 'outstanding_reports'}


def bind_worker_delegation_store(store):
    global _store
    if not is_worker_process() or store.scope['pid'] != os.getpid():
        raise WorkerPersistenceError('permission_denied')
    with _lock:
        if _store is not None and _store is not store:
            raise WorkerPersistenceError('worker_delegation_already_bound')
        _store = store


def worker_ledger():
    if not is_worker_process():
        return None
    with _lock:
        if _store is None or _store.scope['pid'] != os.getpid():
            raise WorkerPersistenceError('worker_delegation_ledger_unbound')
        return WorkerDelegationLedger(_store)


def require_ledger_owner():
    if is_worker_process():
        raise WorkerPersistenceError('worker_delegation_owner_only')


class WorkerDelegationLedger:
    def __init__(self, store):
        self.store = store

    def dispatch(self, record, siblings=()):
        from agent.subagents.background import _ROUTING_KEYS
        if any(record.get(key) for key in _ROUTING_KEYS):
            raise WorkerPersistenceError('unsupported_producer')
        # Reached from a tool callback, on Relay's loop (#139029).
        return call_off_event_loop(self.store._apply, 'delegation.dispatch', {
            key: record.get(key, '') for key in ('delegation_id', 'parent_session_id', 'session_key',
                'origin_ui_session_id', 'origin_session_id', 'dispatched_at')} | {'task': {
            key: record[key] for key in ('goal', 'goals', 'context', 'toolsets', 'role', 'model', 'is_batch', 'task_indexes',
                                         'task_keys', 'call_task_indexes', 'inline')
            if key in record}})['value']

    def complete(self, event, result, delivery='pending'):
        return self.store._apply('delegation.complete', {'event': event, 'result': result}
                                 | ({'delivery': delivery} if delivery != 'pending' else {}))['value']

    def child(self, delegation_id, entry):
        return self.store._apply('delegation.child', {'delegation_id': delegation_id, 'entry': entry})['value']

    def read(self, delegation_id):
        return self.store._apply('delegation.read', {'delegation_id': delegation_id})['value']

    def claim(self, delegation_id, claim_id):
        return self.store._apply('delegation.claim', {'delegation_id': delegation_id, 'claim_id': claim_id})['value']

    def ack(self, delegation_id, claim_id):
        return self.store._apply('delegation.ack', {'delegation_id': delegation_id, 'claim_id': claim_id})['value']

    def defer(self, delegation_id, claim_id):
        return self.store._apply('delegation.defer', {'delegation_id': delegation_id, 'claim_id': claim_id})['value']

    def release(self, delegation_id, claim_id):
        return self.store._apply('delegation.release', {'delegation_id': delegation_id, 'claim_id': claim_id})['value']

    def drop(self, delegation_id, claim_id):
        return self.store._apply('delegation.drop', {'delegation_id': delegation_id, 'claim_id': claim_id})['value']

    def unscheduled(self, delegation_id):
        return call_off_event_loop(self.store._apply, 'delegation.unscheduled', {'delegation_id': delegation_id})['value']
