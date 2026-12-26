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
import logging

import pytest

from agent.runtime_session_store import WorkerPersistenceError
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
