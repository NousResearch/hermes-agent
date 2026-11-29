import json
import os

import pytest

from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError


def test_outbox_freezes_failed_payload_and_reopens_exclusively(tmp_path):
    """A timed-out append freezes its payload, keeps the outbox exclusive, and does not latch.

    ``worker.persist`` resolves the same sequence to the same receipt, so a reply that outlived
    the receive budget is a lost ACK and stays durably pending for an exact retry — it is not a
    broken store. Latching ``failure`` here (the pre-#161587 behaviour) made one slow reply poison
    every later call in the process, including the close-time flush of a turn that had finished.
    """
    scope = {'session_id': 's', 'execution_id': 'w', 'epoch': 1}
    rows = [{'role': 'user', 'content': 'frozen'}]
    def unavailable(method, **params):
        rows[0]['content'] = 'caller changed'
        raise TimeoutError('offline')
    store = RuntimeSessionStore(unavailable, scope, tmp_path / 'private')
    try:
        with pytest.raises(TimeoutError):
            store.append_messages_batch('s', rows)
        disk = json.loads(store.path.read_text())
        assert disk['pending'][0]['payload']['messages'][0]['content'] == 'frozen'
        assert store.journal['pending'] == disk['pending']
        with pytest.raises(WorkerPersistenceError, match='outbox_in_use'):
            RuntimeSessionStore(unavailable, scope, tmp_path / 'private')
        # Transient, never latched: the store stays usable and re-sends the frozen entry as-is.
        with pytest.raises(TimeoutError):
            store.queue_token_counts('s', input_tokens=1)
        assert store.failure is None
        assert json.loads(store.path.read_text())['pending'][0]['payload']['messages'][0]['content'] == 'frozen'
    finally:
        # close() flushes the last time: the ACK is still lost, so the transient timeout surfaces
        # again (a definitive owner refusal would be the WorkerPersistenceError it latched).
        with pytest.raises(TimeoutError):
            store.close()
    seen = []
    def commit(method, **params):
        seen.append(params)
        return {'count': 1, 'annotations': [{'_row_id': 42}]}
    restored = RuntimeSessionStore(commit, scope, tmp_path / 'private')
    try:
        assert restored.retry_pending() == []  # reopening already reconciled the acknowledged journal
        assert seen[0]['payload']['messages'][0]['content'] == 'frozen'
        assert json.loads(restored.path.read_text())['pending'] == []
    finally:
        restored.close()


@pytest.mark.platforms('posix')
def test_outbox_has_private_posix_mode(tmp_path):
    store = RuntimeSessionStore(lambda *a, **k: {}, {'session_id': 's'}, tmp_path / 'private')
    try:
        assert store.path.stat().st_mode & 0o077 == 0
    finally:
        store.close()


def test_outbox_capacity_failure_does_not_advance_or_discard(tmp_path):
    def unavailable(*args, **kwargs):
        raise TimeoutError('offline')
    store = RuntimeSessionStore(unavailable, {'session_id': 's'}, tmp_path / 'private', max_bytes=500)
    try:
        before = store.path.read_bytes()
        with pytest.raises(WorkerPersistenceError, match='outbox_full'):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'x' * 1000}])
        assert store.path.read_bytes() == before
        assert store.failure == 'outbox_full'
    finally:
        with pytest.raises(WorkerPersistenceError, match='outbox_full'):
            store.close()


def test_late_receipt_is_resent_and_never_becomes_sticky(tmp_path, monkeypatch):
    """A ``worker_receipt_timeout`` means the owner was slow, not that the write was lost.

    The board's workers died mid-turn on this: the owner's event loop was held by a state.db
    writer-mutex handoff for 43.5 s, the 20 s receipt budget expired, and the store latched a
    sticky failure that killed a worker which had already produced its transcript. The owner's
    receipt transaction is idempotent per (execution, sequence, digest), so the same entry is
    re-sent, and only a receipt that never arrives is a failure.
    """
    from agent import runtime_session_store as module
    monkeypatch.setattr(module, 'RECEIPT_RETRY_DELAY_SECONDS', 0)
    calls = []
    def late_once(method, **params):
        calls.append((method, params['sequence']))
        if len(calls) == 1:
            raise TimeoutError('worker_receipt_timeout')
        return {'count': 1, 'annotations': [{}]}
    store = RuntimeSessionStore(late_once, {'session_id': 's'}, tmp_path / 'private')
    try:
        assert store.append_messages_batch('s', [{'role': 'user', 'content': 'kept'}]) == 1
        assert store.failure is None
        assert store.journal['pending'] == []
        assert calls == [('worker.persist', 1), ('worker.persist', 1)]  # same sequence, re-sent
    finally:
        store.close()


def test_a_refusal_is_not_retried(tmp_path, monkeypatch):
    """Only a late receipt is re-sent; a refused write must not be silently duplicated."""
    from agent import runtime_session_store as module
    monkeypatch.setattr(module, 'RECEIPT_RETRY_DELAY_SECONDS', 0)
    calls = []
    def refused(method, **params):
        calls.append(method)
        raise WorkerPersistenceError('permission_denied')
    store = RuntimeSessionStore(refused, {'session_id': 's'}, tmp_path / 'private')
    try:
        with pytest.raises(WorkerPersistenceError, match='permission_denied'):
            store.queue_token_counts('s', input_tokens=1)
        assert calls == ['worker.persist']
    finally:
        store._outbox_owner.close()


def test_worker_turn_wait_callbacks_remain_local(tmp_path):
    attempts, notices = [], []
    def rpc(method, **params):
        attempts.append(params)
        return {'value': len(attempts) > 1}
    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    try:
        assert store.acquire_session_turn_lease('s', 'holder', wait_seconds=3,
            poll_interval_seconds=.01, on_wait=notices.append)
        assert notices and len(attempts) == 2
        assert all(set(row['payload']) == {'holder', 'ttl_seconds'} for row in attempts)
        assert not store.acquire_session_turn_lease('s', 'holder', should_abort=lambda: True)
    finally:
        store.close()


def test_outbox_filesystem_failure_is_sticky(tmp_path, monkeypatch):
    store = RuntimeSessionStore(lambda *a, **k: {}, {'session_id': 's'}, tmp_path / 'private')
    def fail_replace(*args):
        raise OSError('disk unavailable')
    monkeypatch.setattr('agent.runtime_session_store.os.replace', fail_replace)
    try:
        with pytest.raises(OSError, match='disk unavailable'):
            store.queue_token_counts('s', input_tokens=1)
        assert store.failure == 'disk unavailable'
    finally:
        store._outbox_owner.close()


def test_outbox_journal_survives_a_cross_device_rename(tmp_path, monkeypatch):
    """The journal publishes through utils.atomic_replace: a bind-mounted outbox whose rename
    fails EXDEV falls back to copy+fsync instead of failing every worker write, and the
    journal stays owner-only (POSIX mode bits; Windows has none to check)."""
    import errno
    import stat
    real_replace = os.replace
    def exdev_replace(src, dst):
        if str(dst).endswith('pending.json'):
            raise OSError(errno.EXDEV, 'cross-device link')
        return real_replace(src, dst)
    monkeypatch.setattr(os, 'replace', exdev_replace)
    store = RuntimeSessionStore(lambda *a, **k: {}, {'session_id': 's'}, tmp_path / 'private')
    try:
        journal = store.path
        assert json.loads(journal.read_text())['scope'] == {'session_id': 's'}
        if os.name == 'posix':
            assert stat.S_IMODE(journal.stat().st_mode) == 0o600
        assert [p.name for p in journal.parent.iterdir() if p.name.startswith('.pending-')] == []
    finally:
        store._outbox_owner.close()


def test_worker_store_persists_and_restores_the_tools_prefix_pin(tmp_path):
    """persist_agent_tool_names writes the pin through the worker facade and a rebuilt worker
    agent reads it back from the same row (F26). Without the facade method the pin stays NULL
    and a config flip between turns silently forks the cached tools[] prefix."""
    from types import SimpleNamespace
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import session_row
    from tests.fixtures.storage_seed import seed_session
    from tools.mcp_tool_agent import persist_agent_tool_names
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, 'owned', 'cli', system_prompt='prefix')
        epoch = db.runtime.begin_epoch(instance_id='fixture')
        scope = dict(epoch=epoch, execution_id='worker', session_id='owned', generation=0)
        db.worker_executions.register(**scope, kind='compute', adoption_secret='test-secret')
        store = RuntimeSessionStore(lambda method, **p: db.worker_executions.persist_operation(**p), scope,
                                    tmp_path / 'outbox')
        try:
            tools = [{'type': 'function', 'function': {'name': n, 'parameters': {}}}
                     for n in ('terminal', 'tool_search', 'tool_describe', 'tool_call')]
            persist_agent_tool_names(SimpleNamespace(_session_db=store, session_id='owned', tools=tools))
            seed_session(db, 'direct', 'cli', system_prompt='prefix')
            with open_persistence(profile_scope(home=tmp_path)) as persistence:
                persist_agent_tool_names(SimpleNamespace(_session_db=db, persistence=persistence,
                                                         session_id='direct', tools=tools))
            # The same pin the direct store writes (the RPC canonicalizes key order for its receipt
            # digest): a worker-pinned session rebuilt in-process reads back version + tools intact.
            assert (json.loads(session_row(db, 'owned')['tool_names'])
                    == json.loads(session_row(db, 'direct')['tool_names']))
            assert json.loads(store.get_session('owned')['tool_names'])['tools'] == tools
            with pytest.raises(WorkerPersistenceError, match='permission_denied'):
                store.update_session_tool_names('foreign', ['terminal'])
            with pytest.raises(Exception, match='invalid_params'):
                store.update_session_tool_names('owned', [{'not': 'a name'}])
        finally:
            store._outbox_owner.close()
    finally:
        db.close()
