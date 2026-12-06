"""Managed-worker lost-receipt and turn-lease authority tests.

1. An attempt-0 ``ConnectionClosed`` after the send (the owner dropped the link before replying)
   leaves the outcome unknown just like ``WorkerReceiptTimeout`` and is resent within
   ``RECEIPT_RECOVERY_S``, applying once.
"""
import json
import threading
from types import SimpleNamespace

import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from agent import runtime_session_store as store_module
from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError, WorkerRPC
from persistence import PersistenceError
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def owner_db(tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, 'owned', 'cli')
    epoch = db.runtime.begin_epoch(instance_id='fixture')
    scope = dict(epoch=epoch, execution_id='worker', session_id='owned', generation=0)
    db.worker_executions.register(**scope, kind='compute', adoption_secret='secret')
    try:
        yield db, scope
    finally:
        db.close()


def _receipts(db, execution_id='worker'):
    with raw_holder(db)._read_ctx() as conn:
        rows = conn.execute('SELECT sequence FROM worker_receipts WHERE execution_id=? ORDER BY sequence',
                            (execution_id,)).fetchall()
    return [row[0] for row in rows]


def _contents(db, session_id='owned'):
    return [row['content'] for row in transcript_rows(db, session_id)]


def test_first_attempt_connection_closed_after_send_resends_and_commits_once(owner_db, monkeypatch, tmp_path):
    """A WebSocket drop after the owner received (and committed) the first send leaves the outcome
    unknown; the store redials and resends the identical entry so the owner returns its stored
    receipt instead of failing the worker."""
    from websockets.sync.server import serve
    from hermes_cli import gateway_client, gateway_runtime
    import hermes_cli.gateway_runtime_discovery as discovery

    db, scope = owner_db
    monkeypatch.setattr(store_module, '_RECOVERY_REDIAL_PAUSE_S', 0.05)
    state = SimpleNamespace(connections=0, sent=[], drop_once=True)

    def handler(ws):
        state.connections += 1
        for raw in ws:
            request = json.loads(raw)
            params = request['params']
            state.sent.append((params['sequence'], params['operation'], json.dumps(params['payload'])))
            try:
                reply = {'result': db.worker_executions.persist_operation(**params)}
            except PersistenceError as exc:
                reply = {'error': {'code': -32000, 'message': str(exc)}}
            if state.drop_once:
                state.drop_once = False
                ws.close(1011, 'owner dropped before reply')
                return
            ws.send(json.dumps({'jsonrpc': '2.0', 'id': request['id'], **reply}))

    with serve(handler, '127.0.0.1', 0, subprotocols=['hermes-gateway-v1']) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        endpoint = SimpleNamespace(api_origin=f'http://127.0.0.1:{server.socket.getsockname()[1]}',
                                   control_home=None)
        monkeypatch.setattr(gateway_runtime, 'discover_gateway_endpoint',
                            lambda home, timeout: SimpleNamespace(state='ready', endpoint=endpoint))
        monkeypatch.setattr(discovery, 'query_identify', lambda home, timeout: {'pid': -1})
        monkeypatch.setattr(gateway_client, '_session_ticket', lambda home, endpoint, purpose: 'ticket')
        rpc = WorkerRPC(tmp_path)
        store = RuntimeSessionStore(rpc, scope, tmp_path / 'outbox')
        try:
            rows = [{'role': 'user', 'content': 'dropped-once'}]
            assert store.append_messages_batch('owned', rows) == 1
            assert '_row_id' in rows[0]
            assert store.failure is None and store.journal['pending'] == []
            assert state.connections == 2
            assert len(state.sent) == 2 and state.sent[0] == state.sent[1]
            assert _contents(db) == ['dropped-once']
            assert _receipts(db) == [1]
        finally:
            store.close()
            rpc.close()
            server.shutdown()


def test_first_attempt_connection_closed_stops_at_upstream_recovery_window(tmp_path, monkeypatch):
    """Repeated attempt-0 ConnectionClosed failures stay bounded by upstream's RECEIPT_RECOVERY_S
    and latch the failure once the window expires."""
    clock = SimpleNamespace(now=1000.0)

    def sleep(seconds):
        clock.now += seconds

    monkeypatch.setattr(store_module, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    calls = []

    def rpc(method, **params):
        calls.append(params['sequence'])
        raise ConnectionClosedError(Close(1006, 'dropped'), None)

    scope = {'session_id': 'owned', 'execution_id': 'worker', 'epoch': 1}
    store = RuntimeSessionStore(rpc, scope, tmp_path / 'outbox')
    try:
        with pytest.raises(ConnectionClosedError):
            store.append_messages_batch('owned', [{'role': 'user', 'content': 'hi'}])
        # 1 initial send + 179 retries separated by 1 s pauses; the 180th fails at t=179 s and
        # the final 1 s pause exhausts RECEIPT_RECOVERY_S (180 s) before a 181st send can start.
        assert (calls, clock.now - 1000.0) == ([1] * 180, store_module.RECEIPT_RECOVERY_S)
        assert store.failure is not None and len(store.journal['pending']) == 1
        with pytest.raises(WorkerPersistenceError):
            store.append_messages_batch('owned', [{'role': 'user', 'content': 'later'}])
    finally:
        store._outbox_owner.close()
