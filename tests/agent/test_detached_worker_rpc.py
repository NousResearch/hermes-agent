"""One send per confirmed owner; native fence refusals are terminal."""

import contextvars
import json
import os
import queue
import threading
from types import SimpleNamespace

import pytest

import agent.managed_worker as worker_module
import agent.runtime_session_store as store_module
from agent.managed_worker import _adopt_worker
from agent.managed_worker_detach.channel import DetachedRPC
from agent.runtime_session_store import (
    WorkerOwnerUnavailable, WorkerPersistenceError, WorkerReceiptTimeout, WorkerRPC, _OwnerLink,
)


@pytest.mark.parametrize('mode,operation,expected_epochs', [
    ('attached', 'transcript.append', [8]),
    ('ambiguous', 'transcript.append', [8]),
    ('stale_epoch', 'transcript.append', [8, 9]),
    ('no_handoff', 'transcript.append', [8]),
    ('same_epoch', 'transcript.append', [8]),
    ('repeated_stale', 'transcript.append', [8, 9]),
    ('permission_denied', 'transcript.append', [8]),
    ('stale_generation', 'transcript.append', [8]),
    ('admission_conflict', 'transcript.append', [8]),
    ('reattached', 'transcript.append', [8, 9]),
    ('stale_epoch', 'execution.finish', [8, 9]),
    ('no_handoff', 'execution.finish', [8]),
    ('same_epoch', 'execution.finish', [8]),
    ('repeated_stale', 'execution.finish', [8, 9]),
    ('ambiguous', 'execution.finish', [8]),
    ('permission_denied', 'execution.finish', [8]),
    ('stale_generation', 'execution.finish', [8]),
    ('admission_conflict', 'execution.finish', [8]),
])
def test_detached_rpc_send_epochs(mode, operation, expected_epochs):
    sent = []
    channel = SimpleNamespace(lock=threading.RLock(), epoch=8, attachments=1, orphaned=False, reattached_at=0)
    rpc = WorkerRPC.__new__(WorkerRPC)
    rpc.lock, rpc.request_id, rpc.link = threading.Lock(), 0, None

    def advance():
        channel.attachments, channel.epoch = 2, 9

    def wait_for_attachment(seen):
        if channel.attachments != seen:
            return True
        if mode == 'reattached' and seen == 1:
            advance()
            return True
        return False

    class Replies:
        def get(self, *, timeout):
            if mode == 'repeated_stale':
                channel.attachments += 1
                channel.epoch += 1
                return {'error': {'message': 'stale_epoch'}}
            if len(sent) == 1:
                if mode in ('ambiguous', 'reattached'):
                    raise queue.Empty
                if mode in ('stale_epoch', 'permission_denied', 'stale_generation', 'admission_conflict'):
                    advance()  # Only stale_epoch after verified newer-epoch handoff may retry once.
                    return {'error': {'message': mode}}
                if mode == 'no_handoff':
                    return {'error': {'message': 'stale_epoch'}}
                if mode == 'same_epoch':
                    channel.attachments += 1
                    return {'error': {'message': 'stale_epoch'}}
            return {'result': {'count': 1}}

    def connect():
        link = _OwnerLink.__new__(_OwnerLink)
        link.ws = SimpleNamespace(send=lambda raw: sent.append(json.loads(raw)), close=lambda: None)
        link.attachment, link.awaiting, link.replies = channel.attachments, None, Replies()
        rpc.link = link
        return link

    channel.await_reattach, rpc._connection = wait_for_attachment, connect
    detached = DetachedRPC(rpc, channel)
    params = dict(execution_id='fixture', epoch=7, generation=3, sequence=4,
                  operation=operation, payload={} if operation == 'execution.finish' else {
                      'messages': [{'role': 'assistant', 'content': 'fixture'}]})
    if mode not in ('attached', 'reattached', 'stale_epoch'):
        error = 'worker_receipt_timeout' if mode == 'ambiguous' else mode
        if mode in ('no_handoff', 'same_epoch', 'repeated_stale'):
            error = 'stale_epoch'
        with pytest.raises((WorkerPersistenceError, TimeoutError), match=error):
            detached('worker.persist', **params)
    else:
        assert detached('worker.persist', **params) == {'count': 1}
    assert [frame['params'] for frame in sent] == [params | {'epoch': epoch} for epoch in expected_epochs]


class _AdoptChannel:
    """The DetachableChannel surface ``_adopt_worker`` reads: the attachment a successor confirmed."""

    def __init__(self, *, epoch, attachments):
        self.lock, self.orphaned, self.epoch, self.attachments = threading.RLock(), False, epoch, attachments

    def await_reattach(self, seen):
        return self.attachments > seen


@pytest.mark.parametrize('case,channel,replies,result', [
    # The owner stopped mid-adoption and its successor reattached at epoch 2: the turn follows it.
    ('successor_confirmed', dict(epoch=2, attachments=1), [2], ('adopted', 2, 1)),
    # Discovery failed before sending (no owner between gateways): one retry, once a successor confirmed.
    ('pre_send_failure', dict(epoch=2, attachments=1), ['unavailable', 2], ('adopted', 2, 2)),
    ('pre_send_no_successor', dict(epoch=None, attachments=0), ['unavailable', 2], ('unavailable', 1, 1)),
    # A newer epoch nobody confirmed on the control channel is not this worker's owner.
    ('unconfirmed_epoch', dict(epoch=None, attachments=0), [2], ('stale_epoch', 1, 1)),
    ('other_epoch', dict(epoch=3, attachments=1), [2], ('stale_epoch', 1, 1)),
    # A lost acknowledgement is ambiguous: never resent.
    ('ambiguous', dict(epoch=2, attachments=1), ['timeout', 2], ('timeout', 1, 1)),
    ('same_owner', dict(epoch=None, attachments=0), [1], ('adopted', 1, 1)),
])
def test_adoption_follows_only_a_confirmed_successor(case, channel, replies, result):
    sent = []
    errors = {'unavailable': WorkerOwnerUnavailable('owner_unavailable'), 'timeout': WorkerReceiptTimeout('lost')}

    def rpc(method, **params):
        sent.append((method, params))
        reply = replies[len(sent) - 1]
        if reply in errors:
            raise errors[reply]
        return {'owner_epoch': reply}

    scope = {'session_id': 's', 'execution_id': 'admission-worker:a', 'generation': 3, 'epoch': 1}
    try:
        _adopt_worker(rpc, scope, _AdoptChannel(**channel))
        verdict = 'adopted'
    except WorkerOwnerUnavailable:
        verdict = 'unavailable'
    except WorkerReceiptTimeout:
        verdict = 'timeout'
    except RuntimeError as exc:
        verdict = str(exc)
    assert (verdict, scope['epoch'], len(sent)) == result
    assert all(method == 'worker.adopt' and 'epoch' not in params for method, params in sent)


class _Adopted(Exception):
    pass


def test_a_detachable_worker_reads_its_controls_while_it_adopts(tmp_path, monkeypatch):
    """An owner that stops while ``worker.adopt`` is in flight is only noticed (and the worker only
    listens for its successor) if the controls reader already runs; the turn then carries the
    successor's confirmed epoch into its store."""
    reading, stores = [], []
    read_end, write_end = os.pipe()

    class RPC:
        def __init__(self, home):
            self.owner_attachment = None

        def __call__(self, method, **params):
            reading.append(any(t.name == 'managed-controls' and t.is_alive() for t in threading.enumerate()))
            return {'owner_epoch': 2}

        def close(self):
            pass

    def store(rpc, scope, outbox, adopted):
        stores.append(scope['epoch'])
        raise _Adopted

    monkeypatch.setattr(worker_module, 'bind_worker_policy', lambda frame: None)
    # The owner EOF this test ends with would otherwise end the test process as it ends a worker.
    monkeypatch.setattr(worker_module, '_die_with_owner', lambda *a, **k: None)
    monkeypatch.setattr(worker_module, '_drain_background_delegations', lambda *a: None)
    monkeypatch.setattr(store_module, 'WorkerRPC', RPC)
    monkeypatch.setattr(store_module, 'RuntimeSessionStore', store)
    channel = _AdoptChannel(epoch=2, attachments=1)
    channel.send = lambda *a, **k: None
    frame = {'home': str(tmp_path), 'route': 'route', 'detach_v1': {'socket': str(tmp_path / 'w.sock')},
             'scope': {'session_id': 's', 'execution_id': 'admission-worker:a', 'generation': 3, 'epoch': 1}}
    try:
        with pytest.raises(_Adopted):
            # A fresh context: the turn's runtime scope binding must not outlive this test.
            contextvars.Context().run(worker_module.execute, frame, channel, controls_in=os.fdopen(read_end, 'rb'))
    finally:
        os.close(write_end)
        for reader in [t for t in threading.enumerate() if t.name == 'managed-controls']:
            reader.join(timeout=10)
    assert reading == [True] and stores == [2]
