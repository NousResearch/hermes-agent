"""A guard-refused sidecar or compaction write must not end the worker (run 2014, t_aff21ae2).

Incident (llmops, 2026-12-23 10:33): a worker whose session store OWNER still ran the pre-merge-45ffb3536f9
vocabulary received a summary-model probe deadline write — ``session.sidecars`` with key
``_fallback_probe_at``, unknown to that owner — and its guard refused with a bare ``invalid_params``.
The refusal committed nothing, yet it LATCHED the store: the rotation publish that followed never left the
journal, every later append raised the stored failure, and the turn ended
``session_persistence_failed``. The worker died over a bookkeeping field.

These tests pin the corrected contract: an owner guard refusal (a definite answer, nothing committed, the
sequence unconsumed) of an operation whose loss the caller already survives — a sidecar patch, an in-place
archive, a rotation publish — drops that entry and keeps the store live; the refusal names the field it
refused (owner-side refusal, worker-side log line, and the exception a compaction attempt logs); and a
refused APPEND stays sticky, because a lost append is lost transcript.
"""
import errno
import logging
import time
from types import SimpleNamespace

import pytest

from agent.runtime_session_store import WorkerPersistenceError, WorkerReceiptTimeout, WorkerStoreContention
from agent.turn_facade_lease import LEASE_TTL_SECONDS, DurableTurnLease
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.workers import _compression, _context, _receipt
from tests.persistence_sqlite.workers._runtime_worker import worker as worker  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import

# Exactly the SIDECAR_KEYS of a gateway whose process started before merge 45ffb3536f9 (stable v1.0.8,
# 2026-12-22): ``git show 45ffb3536f9^1:persistence/workers/vocabulary.py``. A worker on the current
# checkout writes ``_fallback_probe_at``; this owner has never heard of it.
_STALE_SIDECAR_KEYS = frozenset({'_usage_anchor', '_context_route', '_proactive_prune_rearm_tokens',
                                 '_proactive_prune_cold_credit', '_anthropic_rejected_thinking'})


def test_a_sidecar_key_the_running_owner_does_not_know_is_refused_named_and_not_latched(worker, monkeypatch, caplog):
    """The exact run-2014 payload against a stale-vocabulary owner: refused, named, survivable."""
    _, store = worker
    monkeypatch.setattr(_context, 'SIDECAR_KEYS', _STALE_SIDECAR_KEYS)
    with caplog.at_level(logging.WARNING, logger='agent.runtime_session_store'):
        with pytest.raises(WorkerPersistenceError, match='_fallback_probe_at') as refusal:
            store.patch_session_model_config('owned', {'_fallback_probe_at': 1798040281.05})
    assert 'invalid_params' in str(refusal.value)
    assert getattr(refusal.value, 'field', None) and '_fallback_probe_at' in refusal.value.field
    # The worker-side refusal line names the field so a report can quote which key the owner refused.
    assert '_fallback_probe_at' in caplog.text
    assert store.failure is None
    assert store.journal['pending'] == [] and store.journal['next_sequence'] == 1  # nothing committed, sequence returned
    store.patch_session_model_config('owned', {'_context_route': 'lane-a'})  # later writes land
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'the next turn'}])
    assert store.get_messages_as_conversation('owned')[-1]['content'] == 'the next turn'
    with pytest.raises(WorkerPersistenceError, match='invalid_params'):
        store.patch_session_model_config('owned', {'_fallback_probe_at': 0.0})  # refused again by the stale owner...
    assert store.failure is None and store.journal['pending'] == []  # ...and latched no further write either


def test_a_guard_refused_rotation_publish_is_dropped_and_the_worker_keeps_saving(worker, monkeypatch):
    """The rotation branch of the incident: a publish the owner's guard refuses (nothing committed)
    leaves the parent transcript intact and every later save lands."""
    _, store = worker
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'history'}])

    def stale_owner(conn, sid, messages):
        raise AuthorityRefusal('invalid_params', field='messages[0].role', detail='this owner refuses the role')

    monkeypatch.setattr(_compression, '_handoff_messages', stale_owner)
    with pytest.raises(Exception, match='invalid_params') as refusal:
        store.publish_compression_child(parent_session_id='owned', child_session_id='child', source='cli',
                                        compression_lock_holder='lease-1',
                                        messages=[{'role': 'user', 'content': 'rotated head'}])
    # The exception a compaction attempt logs must itself name the refused field (the acceptance log line).
    assert 'field=messages[0].role' in str(refusal.value), str(refusal.value)
    assert store.failure is None
    assert store.journal['pending'] == []
    with pytest.raises(WorkerPersistenceError, match='invalid_params'):
        store.publish_compression_child(parent_session_id='owned', child_session_id='child2', source='cli',
                                        compression_lock_holder='lease-1',
                                        messages=[{'role': 'user', 'content': 'rotated again'}])
    assert store.failure is None  # refused again, still not latched: the caller keeps the parent live
    store.append_messages_batch('owned', [{'role': 'assistant', 'content': 'kept working'}])
    texts = [m['content'] for m in store.get_messages_as_conversation('owned')]
    assert texts == ['history', 'kept working']


def test_a_guard_refused_archive_patch_key_is_released_and_the_transcript_stays(worker, monkeypatch):
    """The in-place archive sibling: a model_config_patch key the running owner does not know is
    released like a refused prune; the kept transcript is untouched and later writes land."""
    _, store = worker
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'kept'}])
    monkeypatch.setattr(_compression, 'SIDECAR_KEYS', _STALE_SIDECAR_KEYS)
    with pytest.raises(WorkerPersistenceError, match='invalid_params') as refusal:
        store.archive_and_compact('owned', [{'role': 'user', 'content': 'kept'}],
                                  model_config_patch={'_worktrees': {'a': 'b'}})
    assert '_worktrees' in str(refusal.value)
    assert store.failure is None and store.journal['pending'] == []
    store.append_messages_batch('owned', [{'role': 'assistant', 'content': 'after'}])
    assert store.get_messages_as_conversation('owned')[-1]['content'] == 'after'


def test_a_guard_refused_append_stays_sticky(worker, monkeypatch, caplog):
    """The boundary: an append the owner refuses loses transcript, so it stays a loud sticky failure —
    but the recorded line names the field that fired."""

    def stale_owner(holder, conn, sid, payload):
        raise AuthorityRefusal('invalid_params', field='messages[0].content', detail='this owner refuses the shape')

    _, store = worker
    monkeypatch.setattr(_receipt, '_worker_append', stale_owner)
    with caplog.at_level(logging.WARNING, logger='agent.runtime_session_store'):
        with pytest.raises(AuthorityRefusal, match='invalid_params'):
            store.append_messages_batch('owned', [{'role': 'user', 'content': 'first'}])
        assert store.failure == 'invalid_params'
        assert 'messages[0].content' in caplog.text
        with pytest.raises(Exception, match='invalid_params'):  # the sticky failure poisons the next write...
            store.append_messages_batch('owned', [{'role': 'assistant', 'content': 'second'}])
    assert store.journal['pending'][0]['operation'] == 'transcript.append'  # ...and the append keeps its place


def test_the_payload_guard_names_the_unexpected_key(worker):
    """``_fields`` is the shared closed-payload guard; its refusal must name the key that fired."""
    _, store = worker
    with pytest.raises(AuthorityRefusal) as refusal:
        store._apply('compression.lock.acquire', {'holder': 'h', 'ttl_seconds': 300.0, 'bogus_key': 1})
    assert refusal.value.reason == 'invalid_params'
    assert 'bogus_key' in (refusal.value.field or '') + (refusal.value.detail or '')


def _busy_once(store, operation):
    """The owner answers *operation*'s next send with the wire's busy-writer refusal, then serves normally.
    Returns every ``(operation, sequence)`` sent from here on."""
    owner, sent, busy = store.rpc, [], [True]

    def rpc(method, **params):
        sent.append((params['operation'], params['sequence']))
        if busy and params['operation'] == operation:
            busy.clear()
            raise WorkerStoreContention('storage_unavailable')
        return owner(method, **params)

    store.rpc = rpc
    return sent


def _leave_a_stale_sidecar_pending(store, monkeypatch):
    """A best-effort sidecar write meets a busy writer (entry kept) at an owner that will refuse its key."""
    monkeypatch.setattr(_context, 'SIDECAR_KEYS', _STALE_SIDECAR_KEYS)
    sent = _busy_once(store, 'session.sidecars')
    with pytest.raises(WorkerStoreContention):
        store.patch_session_model_config('owned', {'_fallback_probe_at': 1798040281.05})
    assert [entry['operation'] for entry in store.journal['pending']] == ['session.sidecars']
    return sent


def test_a_released_sidecar_does_not_cost_the_next_lease_renewal(worker, monkeypatch):
    """Busy, then refused: the refusal belongs to the sidecar, so the lease tick that replays it still renews."""
    _, store = worker
    assert store.try_acquire_session_turn_lease('owned', 'holder')
    interrupts = []
    agent = SimpleNamespace(session_id='owned', interrupt=lambda message, **kwargs: interrupts.append(message))
    lease = DurableTurnLease(agent, store, 'owned', 'holder', expires_at=time.time() + LEASE_TTL_SECONDS)
    lease.turn_active = True
    sent = _leave_a_stale_sidecar_pending(store, monkeypatch)
    before = lease._authority_deadline
    assert lease.refresh_tick() is None
    assert sent == [('session.sidecars', 2), ('session.sidecars', 2), ('turn.renew', 2)]
    assert lease._authority_deadline > before and interrupts == []
    store.append_messages_batch('owned', [{'role': 'assistant', 'content': 'final'}])
    assert store.get_messages_as_conversation('owned')[-1]['content'] == 'final'


def test_a_released_sidecar_does_not_cost_the_next_append(worker, monkeypatch):
    """The required row reaches the owner at the sequence the refused sidecar gave back."""
    _, store = worker
    sent = _leave_a_stale_sidecar_pending(store, monkeypatch)
    assert store.append_messages_batch('owned', [{'role': 'user', 'content': 'required'}]) == 1
    assert sent == [('session.sidecars', 1), ('session.sidecars', 1), ('transcript.append', 1)]
    assert [m['content'] for m in store.get_messages_as_conversation('owned')] == ['required']


def test_a_released_sidecar_does_not_fail_the_end_of_turn_flush(worker, monkeypatch):
    _, store = worker
    _leave_a_stale_sidecar_pending(store, monkeypatch)
    assert store.flush_token_counts() is True
    assert store.failure is None and store.journal['pending'] == []


def test_a_successor_starts_past_a_pending_sidecar_its_owner_refuses(worker, monkeypatch):
    """Startup replay: the retired entry must not stop the store that inherits the outbox from opening."""
    from agent.runtime_session_store import RuntimeSessionStore

    _, store = worker
    _leave_a_stale_sidecar_pending(store, monkeypatch)
    store._outbox_owner.close()  # the first process died with the entry still journaled
    successor = RuntimeSessionStore(store.rpc, store.scope, store.path.parent, {'compaction_prompt': True})
    try:
        assert successor.failure is None and successor.journal['pending'] == []
        assert successor.append_messages_batch('owned', [{'role': 'user', 'content': 'resumed'}]) == 1
        assert [m['content'] for m in successor.get_messages_as_conversation('owned')] == ['resumed']
    finally:
        successor.close()


def test_a_replayed_append_the_owner_refuses_still_stops_the_next_write(worker, monkeypatch):
    """The negative: a required entry refused on replay is lost transcript, so nothing may overtake it."""
    _, store = worker
    sent = _busy_once(store, 'transcript.append')
    with pytest.raises(WorkerStoreContention):
        store.append_messages_batch('owned', [{'role': 'user', 'content': 'first'}])

    def refuse(holder, conn, sid, payload):
        raise AuthorityRefusal('invalid_params', field='messages[0].content', detail='this owner refuses the shape')

    monkeypatch.setattr(_receipt, '_worker_append', refuse)
    for _ in range(2):
        with pytest.raises(Exception, match='invalid_params'):
            store.refresh_session_turn_lease('owned', 'holder')
    assert sent == [('transcript.append', 1), ('transcript.append', 1)]  # the renewal was never sent
    assert [entry['operation'] for entry in store.journal['pending']] == ['transcript.append']


@pytest.mark.parametrize('failing_save', [1, 2], ids=['before-journaling', 'after-the-owner-committed'])
def test_a_local_journal_error_that_reads_like_contention_stays_sticky(worker, monkeypatch, failing_save):
    """An EIO whose pathname says ``busy`` is a local disk failure, not the owner's typed busy answer: the next
    append must not run past the first."""
    import utils

    _, store = worker
    real, saves = utils.atomic_write_bytes, []

    def write(path, *args, **kwargs):
        saves.append(path)
        if len(saves) == failing_save:
            raise OSError(errno.EIO, 'Input/output error', '/srv/busy-locked-host/pending.json')
        return real(path, *args, **kwargs)

    monkeypatch.setattr(utils, 'atomic_write_bytes', write)
    with pytest.raises(OSError, match='busy-locked-host'):
        store.append_messages_batch('owned', [{'role': 'user', 'content': 'first'}])
    with pytest.raises(WorkerPersistenceError, match='busy-locked-host'):
        store.append_messages_batch('owned', [{'role': 'assistant', 'content': 'second'}])
    assert len(saves) == failing_save  # the second append touched neither the journal nor the owner
    # An explicit recovery replays exactly what was journaled, and only then do later writes land.
    assert len(store.retry_pending()) == failing_save - 1
    store.append_messages_batch('owned', [{'role': 'assistant', 'content': 'third'}])
    assert [m['content'] for m in store.get_messages_as_conversation('owned')] == ['first', 'third'][2 - failing_save:]


def _compact(store, operation):
    if operation == 'compression.archive':
        return store.archive_and_compact('owned', [{'role': 'user', 'content': 'summary'}])
    return store.publish_compression_child(parent_session_id='owned', child_session_id='child', source='cli',
                                           compression_lock_holder='lease-1',
                                           messages=[{'role': 'user', 'content': 'summary'}])


@pytest.mark.parametrize('operation', ['compression.archive', 'compression.publish'])
def test_a_compaction_refused_by_a_busy_owner_never_commits_after_its_caller_rolled_back(worker, operation):
    """The caller restores the live transcript on this error. Replaying the entry later would replace that
    transcript, or move the worker to a child session the agent does not know it is in."""
    _, store = worker
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'history'}])
    assert store.try_acquire_compression_lock('owned', 'lease-1')
    sent = _busy_once(store, operation)
    with pytest.raises(WorkerStoreContention):
        _compact(store, operation)
    assert store.failure is None and store.journal['pending'] == []
    for text in ('kept', 'working'):
        store.append_messages_batch('owned', [{'role': 'assistant', 'content': text}])
    assert store.scope['session_id'] == 'owned'
    assert [m['content'] for m in store.get_messages_as_conversation('owned')] == ['history', 'kept', 'working']
    assert [op for op, _ in sent].count(operation) == 1


@pytest.mark.parametrize('operation', ['compression.archive', 'compression.publish'])
def test_a_busy_answer_after_an_unanswered_compaction_stays_sticky(worker, operation):
    """The unanswered attempt may still commit, so neither dropping the entry nor writing past it is safe."""
    _, store = worker
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'history'}])
    owner, answers = store.rpc, [WorkerReceiptTimeout('no answer'), WorkerStoreContention('storage_unavailable')]

    def rpc(method, **params):
        if params['operation'] == operation and answers:
            raise answers.pop(0)
        return owner(method, **params)

    store.rpc = rpc
    with pytest.raises(WorkerStoreContention):
        _compact(store, operation)
    assert answers == [] and [entry['operation'] for entry in store.journal['pending']] == [operation]
    with pytest.raises(WorkerPersistenceError, match='storage_unavailable'):
        store.append_messages_batch('owned', [{'role': 'assistant', 'content': 'later'}])
    assert [entry['operation'] for entry in store.journal['pending']] == [operation]


def test_a_release_that_cannot_be_journaled_stops_later_writes(worker, monkeypatch):
    """The sequence is only given back once the journal says so."""
    import utils

    _, store = worker
    _leave_a_stale_sidecar_pending(store, monkeypatch)

    def fail(path, *args, **kwargs):
        raise OSError(errno.EIO, 'Input/output error', '/srv/busy-locked-host/pending.json')

    with monkeypatch.context() as broken:
        broken.setattr(utils, 'atomic_write_bytes', fail)
        with pytest.raises(OSError, match='busy-locked-host'):
            store.append_messages_batch('owned', [{'role': 'user', 'content': 'required'}])
    with pytest.raises(WorkerPersistenceError, match='busy-locked-host'):
        store.append_messages_batch('owned', [{'role': 'user', 'content': 'required'}])
    assert [entry['operation'] for entry in store.journal['pending']] == ['session.sidecars']
