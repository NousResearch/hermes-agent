"""A worker whose owner stalls past the receipt wait resends the same journal entry instead of failing.

A stalled gateway event loop can leave one ``worker.persist`` unanswered for longer than the worker's
receipt wait. The owner's receipts are exact-retry per (execution, sequence, digest), so the store
redials and resends that entry until the owner has been silent for ``RECEIPT_RECOVERY_S``; before,
the first timeout stuck as the store's failure and every later save, lease refresh and close failed
with it (#147839).
"""
import json
import threading
from types import SimpleNamespace

import pytest

import agent.runtime_session_store as session_store
from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError, WorkerRPC

SCOPE = {'session_id': 's', 'execution_id': 'w', 'epoch': 1}


@pytest.fixture
def stalling_owner(monkeypatch):
    """A real loopback owner behind real ``WorkerRPC``: it commits the first request it reads but never
    replies (like a frozen loop), and answers a resend with the receipt it already stored."""
    from websockets.sync.server import serve
    from hermes_cli import gateway_client, gateway_runtime
    import hermes_cli.gateway_runtime_discovery as discovery

    state = SimpleNamespace(connections=0, committed=[], receipts={}, swallow=1)

    def handler(ws):
        state.connections += 1
        for raw in ws:
            request = json.loads(raw)
            sequence = request['params']['sequence']
            if sequence not in state.receipts:
                state.committed.append(sequence)
                state.receipts[sequence] = {'count': 1, 'annotations': [{}], 'value': True}
            if state.swallow:
                state.swallow -= 1
                continue
            ws.send(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': state.receipts[sequence]}))

    with serve(handler, '127.0.0.1', 0, subprotocols=['hermes-gateway-v1']) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        endpoint = SimpleNamespace(api_origin=f'http://127.0.0.1:{server.socket.getsockname()[1]}', control_home=None)
        monkeypatch.setattr(gateway_runtime, 'discover_gateway_endpoint',
                            lambda home, timeout: SimpleNamespace(state='ready', endpoint=endpoint))
        monkeypatch.setattr(discovery, 'query_identify', lambda home, timeout: {'pid': -1})
        monkeypatch.setattr(gateway_client, '_session_ticket', lambda home, endpoint, purpose: 'ticket')
        receive = session_store._OwnerLink.receive
        monkeypatch.setattr(session_store._OwnerLink, 'receive', lambda link, timeout: receive(link, min(timeout, 0.5)))
        try:
            yield state
        finally:
            server.shutdown()


def test_a_stalled_save_is_resent_and_the_turn_keeps_saving(stalling_owner, tmp_path):
    rpc = WorkerRPC(tmp_path)
    store = RuntimeSessionStore(rpc, SCOPE, tmp_path / 'private')
    try:
        assert store.append_messages_batch('s', [{'role': 'user', 'content': 'hi'}]) == 1
        assert store.refresh_session_turn_lease('s', 'holder') is True
        assert store.failure is None
        # One commit per entry: the resend resolved the first send's receipt on a new connection.
        assert (stalling_owner.connections, stalling_owner.committed) == (2, [1, 2])
    finally:
        store.close()
        rpc.close()


def _owner_unavailable():
    return session_store.WorkerOwnerUnavailable('owner_unavailable')


@pytest.mark.parametrize('after_timeout, cost, sends', [
    # Silent for the whole window: 20 s per attempt, the ninth reaches it and the failure stands.
    (lambda: session_store.WorkerReceiptTimeout('worker_receipt_timeout'), 20.0, 9),
    # Redials refused or failing once the owner went silent are the same stall: each pauses 1 s, the same
    # entry is resent, and no attempt starts once the pauses have used up the 160 s left.
    (ConnectionRefusedError, 0.0, 161),
    (_owner_unavailable, 0.0, 161),
    # An owner answer (here the same text discovery uses) ends the resends at once.
    (lambda: WorkerPersistenceError('owner_unavailable'), 0.0, 2),
])
def test_resends_stop_at_the_window_or_the_owners_answer(tmp_path, monkeypatch, after_timeout, cost, sends):
    clock = SimpleNamespace(now=1000.0)

    def sleep(seconds):
        clock.now += seconds
    monkeypatch.setattr(session_store, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    calls = []

    def rpc(method, **params):
        calls.append(params['sequence'])
        if len(calls) == 1:
            clock.now += 20.0
            raise session_store.WorkerReceiptTimeout('worker_receipt_timeout')
        clock.now += cost
        raise after_timeout()

    store = RuntimeSessionStore(rpc, SCOPE, tmp_path / 'private')
    try:
        with pytest.raises(type(after_timeout())):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'hi'}])
        assert calls == [1] * sends
        assert clock.now - 1000.0 <= session_store.RECEIPT_RECOVERY_S
        assert store.failure == str(after_timeout())
        assert len(store.journal['pending']) == 1  # kept for the next explicit retry or adoption
        with pytest.raises(WorkerPersistenceError):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'later'}])  # still sticky
    finally:
        store._outbox_owner.close()
