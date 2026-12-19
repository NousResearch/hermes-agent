"""A worker prune of a long transcript lands instead of failing the card (#150588).

A prune hands the whole kept transcript to the owner in one ``compression.archive`` receipt. The owner
refused any list over 1,000 rows (``invalid_params``) and the worker journal refused any entry over
4 MiB (``outbox_full``), although the owner listener accepts frames up to 384 MiB: a long Kanban card
then failed every prune, on every retry.
"""
import json

import pytest

from tests.persistence_sqlite.workers._runtime_worker import worker as worker  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


def _long_flushed(store, rows=1200, size=9000):
    from agent.transcript_repair import sync_flushed_message_markers
    live = [{'role': 'user' if n % 2 == 0 else 'assistant', 'content': f'{n}:' + 'x' * size} for n in range(rows)]
    for start in range(0, len(live), 300):  # the turn's own flushes: ordinary small appends
        batch = [dict(m) for m in live[start:start + 300]]
        store.append_messages_batch('owned', batch)
        sync_flushed_message_markers(live[start:start + 300], batch)
    return live


def test_prune_of_a_transcript_over_1000_rows_and_4_mib_lands(worker):
    _, store = worker
    live = _long_flushed(store)
    sent, apply = [], store._apply

    def record(operation, payload=None, *args, **kwargs):
        if operation == 'compression.archive':
            sent.append(len(json.dumps(payload)))
        return apply(operation, payload, *args, **kwargs)
    store._apply = record
    pruned = [dict(m, content=m['content'][:8] + ' [pruned]') if n % 2 else dict(m) for n, m in enumerate(live)]
    store.archive_and_compact('owned', pruned, held_for_cas=live)
    assert sent and sent[0] > 4 * 1024 * 1024  # the receipt itself crosses the old byte cap
    kept = store.get_messages_as_conversation('owned')
    assert len(kept) == 1200 and kept[1]['content'].endswith('[pruned]') and kept[2]['content'] == live[2]['content']
    assert store.failure is None
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'a later message'}])
    assert store.get_messages_as_conversation('owned')[-1]['content'] == 'a later message'


@pytest.mark.parametrize('cap', ['request', 'reply'])
def test_a_prune_the_owner_would_refuse_is_released_before_it_is_journaled(worker, monkeypatch, cap):
    """Over the owner's receipt cap: refused before anything commits (journal untouched), never left
    pending to be resent and refused on every later write; the original transcript stays and the card
    goes on. ``reply``: the annotation reply (one per row, not bounded by the request) outgrows what the
    owner may commit, and a long append is split into receipts whose replies each fit."""
    from agent import runtime_session_store
    from agent.runtime_session_store import WorkerPersistenceError
    from persistence.sqlite.workers import _receipt
    from persistence.workers import vocabulary
    _, store = worker
    live = _long_flushed(store, rows=40, size=2000)
    before = json.loads(json.dumps(store.journal))
    later = [{'role': 'user', 'content': f'later {n}'} for n in range(45)]
    with monkeypatch.context() as caps:
        if cap == 'request':
            caps.setattr(runtime_session_store, 'RECEIPT_PAYLOAD_MAX_BYTES', 10_000)
        else:
            caps.setattr(_receipt, 'RECEIPT_RESULT_MAX_BYTES', 6_000, raising=False)  # absent before #150588's reply cap
            caps.setattr(vocabulary, 'TRANSCRIPT_APPEND_CHUNK_ROWS', 10, raising=False)
        with pytest.raises(WorkerPersistenceError, match='outbox_full|receipt_result_too_large'):
            store.archive_and_compact('owned', [dict(m, content='[pruned]') for m in live], held_for_cas=live)
        assert store.failure is None and store.journal == before
        assert store.append_messages_batch('owned', later) == 45 and all('_row_id' in m for m in later)
    assert store.failure is None
    kept = [m['content'] for m in store.get_messages_as_conversation('owned')]
    assert kept == [m['content'] for m in live] + [m['content'] for m in later]
