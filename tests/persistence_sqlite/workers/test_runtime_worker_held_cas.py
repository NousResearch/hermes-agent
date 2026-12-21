"""A worker prune's held-row fence sends each digest-stamped row as its identity and digest (#150588).

The owner compares a held row that carries its stored-row digest by that digest alone, so the row's
body (a long reasoning or tool result) must not travel again inside the ``compression.archive``
receipt: that copy doubled the prune and pushed it past the worker journal's cap (``outbox_full``).
"""
import pytest

from persistence.sqlite._state.errors import HeldRowRewrittenError
from persistence.sqlite.conversation._store.messages import get_messages_as_conversation
from tests.persistence_sqlite.workers._runtime_worker import worker as worker  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


def _flushed(store, big):
    """Live dicts after the transcript flush: the owner's row stamps (``_row_id``, digest) on each."""
    from agent.transcript_repair import sync_flushed_message_markers
    live = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': big},
            {'role': 'user', 'content': 'next'}]
    rows = [dict(m) for m in live]
    store.append_messages_batch('owned', rows)
    sync_flushed_message_markers(live, rows)
    return live


def test_prune_of_a_large_row_fits_the_journal_and_lands(worker):
    _, store = worker
    live = _flushed(store, 'r' * 300_000)
    # Room for the pruned replacement, not for a second copy of the large row's body.
    store.max_bytes = 200_000
    sent, apply = [], store._apply

    def recording(operation, payload=None, *args, **kwargs):
        if operation == 'compression.archive':
            sent.append(payload)
        return apply(operation, payload, *args, **kwargs)

    store._apply = recording
    pruned = [dict(live[0]), dict(live[1], content='[pruned]'), dict(live[2])]
    store.archive_and_compact('owned', pruned, held_for_cas=live)
    held = sent[0]['held_for_cas']
    assert len(held) == 3 and all('content' not in row and row['_db_row_snapshot'] for row in held)
    assert [m['content'] for m in store.get_messages_as_conversation('owned')] == ['question', '[pruned]', 'next']
    assert store.failure is None


def test_slim_held_rows_still_refuse_a_rewritten_row(worker):
    persistence, store = worker
    live = _flushed(store, 'answer')
    # Another writer rewrote the row since this worker read it: the digest no longer matches.
    live[1]['_db_row_snapshot'] = 'stale-digest'
    with pytest.raises(HeldRowRewrittenError):
        store.archive_and_compact('owned', [dict(m) for m in live], held_for_cas=live)
    rows = get_messages_as_conversation(persistence.holder(), 'owned')
    assert [m['content'] for m in rows] == ['question', 'answer', 'next']
