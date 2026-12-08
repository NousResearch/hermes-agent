"""Managed-worker lost-receipt and turn-lease authority tests.

1. An attempt-0 ``ConnectionClosed`` after the send (the owner dropped the link before replying)
   leaves the outcome unknown just like ``WorkerReceiptTimeout`` and is resent within
   ``RECEIPT_RECOVERY_S``, applying once.
2. Turn-lease renewals never outlive their authority: store-lock wait, RPC lock wait,
   redial, receipt wait and close are all bounded by one deadline (``WorkerRPC.call_by``), and an
   independent ``_ExpiryGuard`` plus post-return expiry-margin check stop the turn before a
   successor can reclaim the row.
"""
import json
import threading
import time
from types import SimpleNamespace

import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from agent import runtime_session_store as store_module
from agent.runtime_session_store import (
    RuntimeSessionStore,
    WorkerCallDeadline,
    WorkerPersistenceError,
    WorkerRPC,
    WorkerRPCRefused,
    WorkerReceiptTimeout,
)
from agent.turn_facade_lease import LEASE_TTL_SECONDS, DurableTurnLease
from persistence import PersistenceError
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session

HOLDER = 'pid=1:turn=t:platform=kanban'


@pytest.fixture
def fast_receipts(monkeypatch):
    """Scale the derived receipt patience and redial pause from seconds to tenths."""
    monkeypatch.setattr(store_module, '_worker_rpc_patience_s', lambda: 0.4)
    monkeypatch.setattr(store_module, '_RECOVERY_REDIAL_PAUSE_S', 0.05)


@pytest.fixture
def short_margin(monkeypatch):
    """Scale the lease's 2 s expiry margin and 75 s receipt wait to 0.5 s and 2 s: wide enough
    for the shared scheduler's wake-up slack, with less time left than one receipt wait."""
    from agent import turn_facade_lease
    monkeypatch.setattr(turn_facade_lease, '_REFRESH_EXPIRY_MARGIN_S', 0.5)
    monkeypatch.setattr(store_module, '_worker_rpc_patience_s', lambda: 2.0)
    monkeypatch.setattr(store_module, '_RECOVERY_REDIAL_PAUSE_S', 0.05)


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


def _lease(store, interrupts, *, expires_in):
    agent = SimpleNamespace(session_id='owned',
                            interrupt=lambda message, **kwargs: interrupts.append(message))
    lease = DurableTurnLease(agent, store, 'owned', HOLDER, expires_at=time.time() + expires_in)
    lease.turn_active = True
    return lease


def _expiring_lease(store, owner_db_, interrupts, seconds):
    """A held lease whose committed row expires ``seconds`` from now, as the lease believes."""
    expiry = time.time() + seconds
    raw_holder(owner_db_)._write_sql('UPDATE session_turn_leases SET expires_at=?', (expiry,))
    agent = SimpleNamespace(session_id='owned',
                            interrupt=lambda message, **kwargs: interrupts.append((time.time(), message)))
    lease = DurableTurnLease(agent, store, 'owned', HOLDER, expires_at=expiry)
    lease.turn_active = True
    return lease, expiry


@pytest.fixture
def owner(monkeypatch, owner_db):
    """A WebSocket owner that commits each ``worker.persist`` in the real receipt store. ``stall``
    holds the reply to the next ``turn.renew`` (``after_commit``) or the request itself
    (``before_commit``) past the worker's receipt wait, as a stalled owner does."""
    from websockets.sync.server import serve
    from hermes_cli import gateway_client, gateway_runtime
    import hermes_cli.gateway_runtime_discovery as discovery

    db, scope = owner_db
    state = SimpleNamespace(db=db, scope=scope, sent=[], connections=0, stall=None,
                            stall_s=1.0, stalled_done=threading.Event())

    def handler(ws):
        state.connections += 1
        for raw in ws:
            request = json.loads(raw)
            params = request['params']
            state.sent.append((params['sequence'], params['operation'], json.dumps(params['payload'])))
            stall, delayed = state.stall, params['operation'] == 'turn.renew' and state.stall
            if delayed:
                state.stall = None
                if stall == 'before_commit':
                    time.sleep(state.stall_s)  # health: allow HX013 -- the owner stall under test
            try:
                reply = {'result': db.worker_executions.persist_operation(**params)}
            except PersistenceError as exc:
                reply = {'error': {'code': -32000, 'message': str(exc)}}
            if delayed and stall == 'after_commit':
                time.sleep(state.stall_s)  # health: allow HX013 -- the owner stall under test
            try:
                ws.send(json.dumps({'jsonrpc': '2.0', 'id': request['id'], **reply}))
            except Exception:  # the worker hung up on this connection: the late reply is lost
                pass
            if delayed:
                state.stalled_done.set()

    with serve(handler, '127.0.0.1', 0, subprotocols=['hermes-gateway-v1']) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        endpoint = SimpleNamespace(api_origin=f'http://127.0.0.1:{server.socket.getsockname()[1]}',
                                   control_home=None)
        monkeypatch.setattr(gateway_runtime, 'discover_gateway_endpoint',
                            lambda home, timeout: SimpleNamespace(state='ready', endpoint=endpoint))
        monkeypatch.setattr(discovery, 'query_identify', lambda home, timeout: {'pid': -1})
        monkeypatch.setattr(gateway_client, '_session_ticket',
                            lambda home, endpoint, purpose, deadline=None: 'ticket')
        try:
            yield state
        finally:
            server.shutdown()


class _OwnerCalls:
    """In-process owner over the real receipt store; ``faults`` decides each call's outcome."""
    def __init__(self, db, faults, *, delay_s=0.0):
        self.db, self.faults, self.delay_s, self.sent = db, list(faults), delay_s, []

    def __call__(self, method, **params):
        self.sent.append((params['sequence'], params['operation']))
        if self.delay_s:
            time.sleep(self.delay_s)  # health: allow HX013 -- simulated wait per attempt
        fault = self.faults.pop(0) if self.faults else None
        if fault == 'lost_reply':
            self.db.worker_executions.persist_operation(**params)
            raise WorkerReceiptTimeout('worker_receipt_timeout')
        if isinstance(fault, BaseException):
            raise fault
        return self.db.worker_executions.persist_operation(**params)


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


def test_first_attempt_connection_closed_stops_at_recovery_window(tmp_path, monkeypatch):
    """Repeated attempt-0 ConnectionClosed failures stay bounded by RECEIPT_RECOVERY_S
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


@pytest.mark.parametrize('stall', ['after_commit', 'before_commit'])
def test_owner_stall_past_the_receipt_wait_keeps_the_lease_and_the_turn(
        owner, fast_receipts, tmp_path, stall):
    rpc = WorkerRPC(tmp_path)
    store = RuntimeSessionStore(rpc, owner.scope, tmp_path / 'outbox')
    interrupts = []
    try:
        assert store.try_acquire_session_turn_lease('owned', HOLDER) is True
        lease = _lease(store, interrupts, expires_in=LEASE_TTL_SECONDS)
        before = lease._authority_deadline
        owner.stall = stall
        assert lease.refresh_tick() is None
        assert interrupts == [] and lease.interrupt_message is None
        assert lease._authority_deadline > before
        assert store.failure is None and store.journal['pending'] == []
        renewals = [sent for sent in owner.sent if sent[1] == 'turn.renew']
        assert len(renewals) == 2 and renewals[0] == renewals[1] and renewals[0][0] == 2
        assert owner.connections == 2
        assert owner.db.coordination.turn_lease_expires_at(session_id='owned', holder=HOLDER) > time.time() + LEASE_TTL_SECONDS - 5
        assert store.append_messages_batch('owned', [{'role': 'assistant', 'content': 'done'}]) == 1
        store.release_session_turn_lease('owned', HOLDER)
        assert store.finish()['status'] == 'terminal'
        assert owner.stalled_done.wait(5)
        assert _contents(owner.db) == ['done']
        assert _receipts(owner.db) == [1, 2, 3, 4, 5]
    finally:
        store.close()
        rpc.close()


@pytest.mark.parametrize('refusal', ['stale_epoch', 'stale_generation', 'permission_denied'])
def test_a_definitive_refusal_still_ends_the_lease_without_a_resend(
        owner_db, fast_receipts, tmp_path, refusal):
    db, scope = owner_db
    owner_calls = _OwnerCalls(db, [None, WorkerPersistenceError(refusal)])
    store = RuntimeSessionStore(owner_calls, scope, tmp_path / 'outbox')
    interrupts = []
    try:
        assert store.try_acquire_session_turn_lease('owned', HOLDER) is True
        lease = _lease(store, interrupts, expires_in=LEASE_TTL_SECONDS)
        assert lease.refresh_tick() is False
        assert len(interrupts) == 1
        assert owner_calls.sent == [(1, 'turn.acquire'), (2, 'turn.renew')]
        assert store.failure == refusal
    finally:
        store.failure = None
        store.journal['pending'] = []
        store.close()


def test_a_stall_that_outlasts_the_lease_window_still_ends_the_lease(
        owner_db, fast_receipts, tmp_path):
    db, scope = owner_db
    owner_calls = _OwnerCalls(db, [None] + [WorkerReceiptTimeout('worker_receipt_timeout')] * 100, delay_s=0.2)
    store = RuntimeSessionStore(owner_calls, scope, tmp_path / 'outbox')
    interrupts = []
    try:
        assert store.try_acquire_session_turn_lease('owned', HOLDER) is True
        # 2 s of margin before expiry leaves the renewal ~1.5 s of resends.
        expires_in = 3.5
        lease = _lease(store, interrupts, expires_in=expires_in)
        expiry = time.time() + expires_in
        assert lease.refresh_tick() is False
        assert len(interrupts) == 1
        assert time.time() < expiry
        renewals = owner_calls.sent[1:]
        assert len(renewals) >= 3 and set(renewals) == {(2, 'turn.renew')}
        assert store.failure == 'worker_receipt_timeout'
    finally:
        store.failure = None
        store.journal['pending'] = []
        store.close()


def test_less_time_left_than_one_receipt_wait_stops_the_turn_before_a_successor_can_take_it(
        owner, short_margin, tmp_path):
    """Real WebSocket owner and real lease rows: 1 s of authority left, a 2 s receipt
    wait, and an owner that holds the renewal 3 s before committing. The renewal's first send gets
    only what is left, so the turn is interrupted before the row expires, and the successor that
    acquires after expiry finds the old renewal finished and its turn stopped. The renewal stays
    pending and later resolves to its one stored receipt, under its own sequence."""
    rpc = WorkerRPC(tmp_path)
    store = RuntimeSessionStore(rpc, owner.scope, tmp_path / 'outbox')
    interrupts = []
    try:
        assert store.try_acquire_session_turn_lease('owned', HOLDER) is True
        lease, expiry = _expiring_lease(store, owner.db, interrupts, 1.0)
        owner.stall, owner.stall_s = 'before_commit', 3.0
        result = []
        renewal = threading.Thread(target=lambda: result.append(lease.refresh_tick()))
        renewal.start()
        renewal.join(max(0.0, expiry - time.time()))
        assert not renewal.is_alive(), 'the renewal was still out when the lease expired'
        assert result == [False]
        assert len(interrupts) == 1 and interrupts[0][0] < expiry
        time.sleep(max(0.0, expiry - time.time()) + 0.03)  # health: allow HX013 -- past the real row expiry
        assert owner.db.coordination.try_acquire_turn_lease(
            session_id='owned', holder='pid=2:turn=successor:platform=kanban')
        assert store.failure == 'worker_receipt_timeout'
        assert [entry['sequence'] for entry in store.journal['pending']] == [2]
        assert store.journal['next_sequence'] == 3
        assert owner.stalled_done.wait(10)
        assert store.retry_pending()[0]['value'] is False
        renewals = [sent for sent in owner.sent if sent[1] == 'turn.renew']
        assert len(renewals) == 2 and renewals[0] == renewals[1] and renewals[0][0] == 2
        assert _receipts(owner.db) == [1, 2]
        assert store.journal['pending'] == [] and store.journal['next_sequence'] == 3
        assert owner.db.coordination.turn_lease_expires_at(session_id='owned', holder=HOLDER) is None
    finally:
        store.failure = None
        store.journal['pending'] = []
        store.close()
        rpc.close()


def test_a_store_lock_held_past_the_window_stops_the_turn_before_expiry_and_journals_nothing(
        owner, short_margin, tmp_path):
    """Another write holds the store's lock (as its own resends would): the renewal waits for it
    only until its window ends, sends and journals nothing, and the turn stops before expiry."""
    rpc = WorkerRPC(tmp_path)
    store = RuntimeSessionStore(rpc, owner.scope, tmp_path / 'outbox')
    interrupts = []
    held, release = threading.Event(), threading.Event()

    def hold():
        with store.lock:
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold)
    try:
        assert store.try_acquire_session_turn_lease('owned', HOLDER) is True
        lease, expiry = _expiring_lease(store, owner.db, interrupts, 1.0)
        holder.start()
        assert held.wait(5)
        assert lease.refresh_tick() is False
        assert time.time() < expiry
        assert len(interrupts) == 1 and interrupts[0][0] < expiry
        release.set()
        holder.join(5)
        assert [sent[1] for sent in owner.sent] == ['turn.acquire']
        assert store.failure is None and store.journal['pending'] == [] and store.journal['next_sequence'] == 2
        time.sleep(max(0.0, expiry - time.time()) + 0.03)  # health: allow HX013 -- past the real row expiry
        assert owner.db.coordination.try_acquire_turn_lease(
            session_id='owned', holder='pid=2:turn=successor:platform=kanban')
    finally:
        release.set()
        store.close()
        rpc.close()


def test_the_calls_own_lock_held_past_the_window_sends_nothing_and_keeps_the_entry(
        owner, short_margin, tmp_path):
    """The connection's lock (another call on it) is waited for only until the deadline. The entry
    was journaled, so it stays pending and latched, and its later exact resend applies it once."""
    rpc = WorkerRPC(tmp_path)
    store = RuntimeSessionStore(rpc, owner.scope, tmp_path / 'outbox')
    interrupts = []
    try:
        assert store.try_acquire_session_turn_lease('owned', HOLDER) is True
        lease, expiry = _expiring_lease(store, owner.db, interrupts, 1.0)
        with rpc.lock:
            assert lease.refresh_tick() is False
            assert time.time() < expiry
        assert len(interrupts) == 1 and interrupts[0][0] < expiry
        assert store.failure == 'worker_call_deadline'
        assert [entry['sequence'] for entry in store.journal['pending']] == [2]
        assert [sent[1] for sent in owner.sent] == ['turn.acquire']
        assert store.retry_pending()[0]['value'] is True
        assert _receipts(owner.db) == [1, 2] and store.journal['next_sequence'] == 3
    finally:
        store.failure = None
        store.journal['pending'] = []
        store.close()
        rpc.close()


def test_pre_send_deadline_contention_allows_later_release_in_order(owner, short_margin, tmp_path):
    """A definite pre-send deadline miss (rpc.lock held past the renewal window) must not
    poison later writes like release_session_turn_lease; the retained entry replays in order via
    exact-retry, then the release lands cleanly with no duplicate commit."""
    rpc = WorkerRPC(tmp_path)
    store = RuntimeSessionStore(rpc, owner.scope, tmp_path / 'outbox')
    interrupts = []
    try:
        assert store.try_acquire_session_turn_lease('owned', HOLDER) is True
        lease, expiry = _expiring_lease(store, owner.db, interrupts, 1.0)
        with rpc.lock:
            assert lease.refresh_tick() is False
            assert time.time() < expiry
        assert store.failure == 'worker_call_deadline'
        assert store._failure_retryable is True
        assert [sent[1] for sent in owner.sent] == ['turn.acquire']
        # Turn unwind releases the lease without manual retry_pending(): seq 2 replays, then seq 3 lands.
        store.release_session_turn_lease('owned', HOLDER)
        assert store.failure is None and store.journal['pending'] == []
        assert [(s[0], s[1]) for s in owner.sent] == [(1, 'turn.acquire'), (2, 'turn.renew'), (3, 'turn.cleanup')]
        assert _receipts(owner.db) == [1, 2, 3]
        assert owner.db.coordination.turn_lease_expires_at(session_id='owned', holder=HOLDER) is None
    finally:
        store.failure = None
        store._failure_retryable = False
        store.journal['pending'] = []
        store.close()
        rpc.close()


def test_identify_running_past_deadline_stays_retryable_and_allows_release_in_order(
        owner, short_margin, monkeypatch, tmp_path):
    """A bare TimeoutError() raised by query_identify when the caller's deadline
    expires during dial/redial must be classified as WorkerCallDeadline (retryable) rather than
    leaving failure=='' / pending_receipt or a sticky failure that blocks lease release."""
    import hermes_cli.gateway_runtime_discovery as discovery

    rpc = WorkerRPC(tmp_path)
    store = RuntimeSessionStore(rpc, owner.scope, tmp_path / 'outbox')
    interrupts = []
    try:
        assert store.try_acquire_session_turn_lease('owned', HOLDER) is True
        rpc.close()  # force the renewal to dial through discovery -> query_identify
        lease, expiry = _expiring_lease(store, owner.db, interrupts, 1.0)
        stalled = [True]

        def slow_identify(home, timeout):
            if stalled[0]:
                stalled[0] = False
                time.sleep(timeout + 0.05)  # health: allow HX013 -- identify running past deadline
                raise TimeoutError()
            return {'pid': -1}

        monkeypatch.setattr(discovery, 'query_identify', slow_identify)
        assert lease.refresh_tick() is False
        assert time.time() < expiry
        assert store.failure == 'worker_call_deadline'
        assert store._failure_retryable is True
        assert [sent[1] for sent in owner.sent] == ['turn.acquire']
        # Release replays the retained renewal in order, then lands turn.cleanup with no duplicate.
        store.release_session_turn_lease('owned', HOLDER)
        assert store.failure is None and store.journal['pending'] == []
        assert [(s[0], s[1]) for s in owner.sent] == [(1, 'turn.acquire'), (2, 'turn.renew'), (3, 'turn.cleanup')]
        assert _receipts(owner.db) == [1, 2, 3]
        assert owner.db.coordination.turn_lease_expires_at(session_id='owned', holder=HOLDER) is None
    finally:
        store.failure = None
        store._failure_retryable = False
        store.journal['pending'] = []
        store.close()
        rpc.close()


def test_unknown_outcome_followed_by_redial_deadline_stays_sticky(owner_db, tmp_path):
    """If attempt 0 was sent and lost its receipt (outcome unknown), a later resend hitting the
    call deadline must keep the failure sticky instead of marking it retryable."""
    db, scope = owner_db
    owner_calls = _OwnerCalls(
        db, ['lost_reply', WorkerCallDeadline('worker_call_deadline')], delay_s=0.05,
    )
    store = RuntimeSessionStore(owner_calls, scope, tmp_path / 'outbox')
    try:
        with pytest.raises(WorkerReceiptTimeout):
            store.refresh_session_turn_lease('owned', HOLDER, patience_s=0.08)
        assert len(owner_calls.sent) == 2
        assert store.failure == 'worker_receipt_timeout'
        assert store._failure_retryable is False
        with pytest.raises(WorkerPersistenceError, match='worker_receipt_timeout'):
            store.release_session_turn_lease('owned', HOLDER)
    finally:
        store.failure = None
        store.journal['pending'] = []
        store.close()


def test_a_call_past_its_deadline_never_dials_or_sends(owner, tmp_path):
    rpc = WorkerRPC(tmp_path)
    try:
        with pytest.raises(TimeoutError, match='worker_call_deadline'):
            rpc.call_by(time.monotonic(), 'worker.persist', **owner.scope, sequence=1,
                        operation='turn.renew', payload={'holder': HOLDER, 'ttl_seconds': 300.0})
        assert owner.connections == 0 and owner.sent == []
    finally:
        rpc.close()


def test_an_expired_call_never_sends_on_a_warm_connection(owner, tmp_path):
    """With a warm cached link and a free lock, an already-expired deadline must not
    arm or write a frame to the owner (neither through call_by nor through _OwnerLink.send)."""
    rpc = WorkerRPC(tmp_path)
    try:
        assert rpc('worker.persist', **owner.scope, sequence=1,
                   operation='turn.acquire', payload={'holder': HOLDER, 'ttl_seconds': 300.0})['value'] is True
        assert rpc.link is not None and rpc.link.reader.is_alive()
        assert len(owner.sent) == 1
        with pytest.raises(TimeoutError, match='worker_call_deadline'):
            rpc.call_by(time.monotonic() - 1.0, 'worker.persist', **owner.scope, sequence=2,
                        operation='turn.renew', payload={'holder': HOLDER, 'ttl_seconds': 300.0})
        assert len(owner.sent) == 1
        with pytest.raises(TimeoutError, match='worker_call_deadline'):
            rpc.link.send(99, json.dumps({'jsonrpc': '2.0', 'id': 99, 'method': 'worker.persist',
                                          'params': {**owner.scope, 'sequence': 2, 'operation': 'turn.renew',
                                                     'payload': {'holder': HOLDER, 'ttl_seconds': 300.0}}}),
                          time.monotonic() - 1.0)
        assert len(owner.sent) == 1
    finally:
        rpc.close()


class _BlockedStore:
    """A store whose renewal ignores its patience and blocks until released, then answers ``True``."""
    turn_lease_refresh_patience_cap_s = float('inf')

    def __init__(self, delay=None):
        self.release, self.delay, self.calls = threading.Event(), delay, []

    def refresh_session_turn_lease(self, session_id, holder, *, ttl_seconds, patience_s):
        self.calls.append(patience_s)
        if self.delay is not None:
            time.sleep(self.delay)  # health: allow HX013 -- a renewal that returns late
        else:
            self.release.wait(10)
        return True


def test_the_expiry_guard_stops_a_turn_whose_renewal_is_blocked_anywhere(short_margin):
    """Independent of the store: a renewal that never honours its patience is still cut off at the
    expiry margin, and its late success gives no fresh authority."""
    store = _BlockedStore()
    interrupts = []
    agent = SimpleNamespace(session_id='owned',
                            interrupt=lambda message, **kwargs: interrupts.append((time.time(), message)))
    expiry = time.time() + 1.0
    lease = DurableTurnLease(agent, store, 'owned', HOLDER, expires_at=expiry)
    lease.turn_active = True
    result = []
    renewal = threading.Thread(target=lambda: result.append(lease.refresh_tick()))
    renewal.start()
    deadline = time.time() + 5
    while not interrupts and time.time() < deadline:
        time.sleep(0.01)  # health: allow HX013 -- waiting for the guard
    assert len(interrupts) == 1 and interrupts[0][0] < expiry
    assert renewal.is_alive()
    store.release.set()
    renewal.join(5)
    assert result == [False]
    assert lease._authority_deadline == expiry


def test_a_renewal_that_returns_inside_the_margin_is_not_fresh_authority(short_margin, monkeypatch):
    """The guard's timer not yet run (it is a separate thread): the timing check alone refuses it."""
    from agent import periodic_scheduler
    monkeypatch.setattr(periodic_scheduler, 'schedule',
                        lambda fn, interval: SimpleNamespace(cancel=lambda wait=None: None))
    store = _BlockedStore(delay=0.7)
    interrupts = []
    agent = SimpleNamespace(session_id='owned', interrupt=lambda message, **kwargs: interrupts.append(message))
    expiry = time.time() + 1.0
    lease = DurableTurnLease(agent, store, 'owned', HOLDER, expires_at=expiry)
    lease.turn_active = True
    assert lease.refresh_tick() is False
    assert len(interrupts) == 1
    assert lease._authority_deadline == expiry


def test_a_closed_renewal_window_sends_nothing_and_latches_nothing(owner_db, tmp_path):
    db, scope = owner_db
    owner_calls = _OwnerCalls(db, [])
    store = RuntimeSessionStore(owner_calls, scope, tmp_path / 'outbox')
    try:
        with pytest.raises(WorkerPersistenceError, match='receipt_window_closed'):
            store.refresh_session_turn_lease('owned', HOLDER, patience_s=0)
        assert owner_calls.sent == [] and store.failure is None and store.journal['pending'] == []
    finally:
        store.close()


def test_retryable_refusal_self_heal_respects_renewal_deadline(owner_db, tmp_path):
    """If an earlier call hit WorkerRPCRefused (#139029), a turn-lease renewal whose window is
    already closed must not trigger an unbounded self-heal replay."""
    db, scope = owner_db
    owner_calls = _OwnerCalls(db, [WorkerRPCRefused('synchronous_rpc_on_event_loop')])
    store = RuntimeSessionStore(owner_calls, scope, tmp_path / 'outbox')
    try:
        with pytest.raises(WorkerRPCRefused):
            store.append_messages_batch('owned', [{'role': 'user', 'content': 'refused'}])
        assert store._failure_retryable is True
        with pytest.raises(WorkerPersistenceError, match='receipt_window_closed'):
            store.refresh_session_turn_lease('owned', HOLDER, patience_s=0)
        # Only the original refused attempt ran; the closed-window renewal did not replay.
        assert owner_calls.sent == [(1, 'transcript.append')]
    finally:
        store.failure = None
        store._failure_retryable = False
        store.journal['pending'] = []
        store.close()
