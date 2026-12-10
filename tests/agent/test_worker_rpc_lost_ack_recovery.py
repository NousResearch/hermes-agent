"""Exact worker receipts reconcile a committed write whose WebSocket ACK is delayed."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from websockets.sync.server import serve

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def receipt_owner(monkeypatch, tmp_path):
    from hermes_cli import gateway_client, gateway_runtime
    import hermes_cli.gateway_runtime_discovery as discovery
    db = open_persistence(profile_scope(home=tmp_path), eager=True)
    epoch = db.runtime.begin_epoch(instance_id='test-owner')
    scopes = []
    for index in range(6):
        session_id = f'session-{index}'
        execution_id = f'execution-{index}'
        seed_session(db, session_id, 'cli')
        scope = {'epoch': epoch, 'execution_id': execution_id,
                 'session_id': session_id, 'generation': 0}
        db.worker_executions.register(**scope, kind='compute', adoption_secret=f'secret-{index}')
        scopes.append(scope)

    lock = threading.Lock()
    seen = set()
    retry_seen = {}
    for scope in scopes:
        retry_seen[(scope['execution_id'], 1)] = threading.Event()
    state = SimpleNamespace(requests=[], committed=set(), retry_seen=retry_seen, lock=lock, drop_replies=False,
                            delay_operation=None)

    def handler(ws):
        for raw in ws:
            request = json.loads(raw)
            key = (request['params'].get('execution_id'), request['params'].get('sequence'))
            with lock:
                state.requests.append(request)
                first = key not in seen
                seen.add(key)
                retry_event = state.retry_seen.setdefault(key, threading.Event())
            try:
                result = db.worker_executions.persist_operation(**request['params'])
            except Exception as exc:
                ws.send(json.dumps({'jsonrpc': '2.0', 'id': request['id'],
                                    'error': {'code': -32000, 'message': str(exc)}}))
                continue
            if first:
                state.committed.add(key)
            delay_ack = (state.delay_operation is None
                         or request['params']['operation'] == state.delay_operation)
            if first and delay_ack:
                # Hold the first ACK after the real SQLite transaction commits. The second
                # identical request must resolve to the same receipt before this gate opens.
                retry_event.wait(2)
            else:
                retry_event.set()
            if state.drop_replies:
                continue
            try:
                ws.send(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}))
            except Exception as exc:
                from websockets.exceptions import ConnectionClosed
                if not isinstance(exc, ConnectionClosed):
                    raise  # only the expected lost-ACK close is consumed by this fixture

    server = serve(handler, '127.0.0.1', 0, subprotocols=['hermes-gateway-v1'])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    endpoint = SimpleNamespace(api_origin=f'http://127.0.0.1:{server.socket.getsockname()[1]}', control_home=None)
    monkeypatch.setattr(gateway_runtime, 'discover_gateway_endpoint',
                        lambda home, timeout: SimpleNamespace(state='ready', endpoint=endpoint))
    monkeypatch.setattr(discovery, 'query_identify', lambda home, timeout: {'pid': -1})
    monkeypatch.setattr(gateway_client, '_session_ticket', lambda home, endpoint, purpose: 'test-ticket')
    try:
        yield state, db, scopes
    finally:
        for event in retry_seen.values():
            event.set()
        server.shutdown()
        db.close()


def _fast_receipts(monkeypatch):
    """Keep the real bounded receive/error path but scale its deadline for this controlled test."""
    from agent.runtime_session_store import _OwnerLink
    receive = _OwnerLink.receive
    monkeypatch.setattr(_OwnerLink, 'receive', lambda self, timeout: receive(self, min(timeout, 0.2)))


def test_six_workers_reconcile_lost_ack_without_duplicate_usage_or_transcript(
        receipt_owner, monkeypatch, tmp_path):
    from agent.runtime_session_store import RuntimeSessionStore, WorkerRPC

    state, db, scopes = receipt_owner
    _fast_receipts(monkeypatch)
    stores = [RuntimeSessionStore(WorkerRPC(tmp_path), scope, tmp_path / f'outbox-{index}')
              for index, scope in enumerate(scopes)]

    def write(index):
        store = stores[index]
        session_id = scopes[index]['session_id']
        if index % 2:
            store.queue_token_counts(session_id, input_tokens=5, output_tokens=2, api_call_count=1)
            return 'usage'
        store.append_messages_batch(session_id, [{'role': 'user', 'content': f'once-{index}'}])
        return 'transcript'

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            outcomes = list(pool.map(write, range(6)))
        assert outcomes == ['transcript', 'usage', 'transcript', 'usage', 'transcript', 'usage']
        assert len(state.committed) == 6
        assert len(state.requests) == 12  # each durable sequence was applied, then exact-receipt read
        assert all(not store.journal['pending'] and store.failure is None for store in stores)
        for index in range(6):
            row = session_row(db, scopes[index]['session_id'])
            if index % 2:
                assert (row['input_tokens'], row['output_tokens'], row['api_call_count']) == (5, 2, 1)
            else:
                messages = transcript_rows(db, scopes[index]['session_id'])
                assert [message['content'] for message in messages] == [f'once-{index}']
        with raw_holder(db)._read_ctx() as conn:
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 6
    finally:
        for store in stores:
            store._outbox_owner.close()
            store.rpc.close()


def test_exhausted_lost_ack_window_keeps_outcome_unknown_and_the_exact_entry_pending(
        receipt_owner, monkeypatch, tmp_path):
    from agent.runtime_session_store import RuntimeSessionStore, WorkerRPC

    state, db, scopes = receipt_owner
    state.drop_replies = True
    _fast_receipts(monkeypatch)
    # Each real unanswered request costs one second on this clock. Exhaust the
    # upstream recovery window after two sends without waiting 180 wall seconds.
    import agent.runtime_session_store as session_store
    monkeypatch.setattr(session_store, 'time', SimpleNamespace(monotonic=lambda: float(len(state.requests))))
    monkeypatch.setattr(session_store, 'RECEIPT_RECOVERY_S', 2.0)
    scope = scopes[0]
    store = RuntimeSessionStore(WorkerRPC(tmp_path), scope, tmp_path / 'pending-outbox')
    try:
        with pytest.raises(TimeoutError, match='worker_receipt_timeout'):
            store.queue_token_counts(scope['session_id'], input_tokens=5)
        assert len(state.requests) == 2  # the bounded window permits the initial write and one exact resend
        assert state.requests[0]['params'] == state.requests[1]['params']
        assert store.failure == 'worker_receipt_timeout'
        assert store.journal['pending'] == [{'sequence': 1, 'operation': 'usage.main',
                                             'payload': {'input_tokens': 5}}]
        assert session_row(db, scope['session_id'])['input_tokens'] == 5
        with raw_holder(db)._read_ctx() as conn:
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 1
    finally:
        store._outbox_owner.close()
        store.rpc.close()


@pytest.mark.parametrize(('scope_index', 'field', 'value', 'reason'), [
    (0, 'epoch', 0, 'stale_epoch'),
    (1, 'generation', 1, 'stale_generation'),
])
def test_owner_fences_do_not_become_ambiguous_receipt_retries(
        receipt_owner, monkeypatch, tmp_path, scope_index, field, value, reason):
    from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError, WorkerRPC

    state, db, scopes = receipt_owner
    _fast_receipts(monkeypatch)
    scope = dict(scopes[scope_index], **{field: value})
    store = RuntimeSessionStore(WorkerRPC(tmp_path), scope, tmp_path / 'stale-outbox')
    try:
        with pytest.raises(WorkerPersistenceError, match=reason):
            store.queue_token_counts(scope['session_id'], input_tokens=5)
        assert len(state.requests) == 1
        assert len(store.journal['pending']) == 1
        assert session_row(db, scope['session_id'])['input_tokens'] == 0
    finally:
        store._outbox_owner.close()
        store.rpc.close()


@pytest.mark.parametrize('reason', ['timeout', 'connection_closed', 'stale_generation', 'permission_denied'])
def test_initial_nonreceipt_errors_do_not_start_a_recovery_window(tmp_path, reason):
    from websockets.exceptions import ConnectionClosedError
    from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError

    errors = {'timeout': TimeoutError('dial_timeout'), 'connection_closed': ConnectionClosedError(None, None),
              'stale_generation': WorkerPersistenceError('stale_generation'),
              'permission_denied': PermissionError('permission_denied')}
    calls = []

    def rpc(method, **params):
        calls.append((method, params))
        raise errors[reason]

    store = RuntimeSessionStore(rpc, {'session_id': 's', 'execution_id': 'w', 'epoch': 1}, tmp_path / 'outbox')
    try:
        with pytest.raises(type(errors[reason])):
            store.queue_token_counts('s', input_tokens=5)
        assert len(calls) == 1
        assert calls[0][0] == 'worker.persist'
        assert store.journal['pending'] == [{'sequence': 1, 'operation': 'usage.main',
                                            'payload': {'input_tokens': 5}}]
        assert store.journal['next_sequence'] == 2
        with pytest.raises(WorkerPersistenceError):
            store.queue_token_counts('s', input_tokens=9)
        assert len(calls) == 1
    finally:
        store._outbox_owner.close()
