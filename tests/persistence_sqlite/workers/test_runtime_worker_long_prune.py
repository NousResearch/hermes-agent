"""A worker prune of a long transcript lands instead of failing the card (#150588).

A prune hands the whole kept transcript to the owner in one ``compression.archive`` receipt. The owner
refused any list over 1,000 rows (``invalid_params``) and the worker journal refused any entry over
4 MiB (``outbox_full``), although the owner listener accepts frames up to 384 MiB: a long Kanban card
then failed every prune, on every retry.
"""
from tests.persistence_sqlite.workers._runtime_worker import worker as worker  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


def test_prune_of_a_transcript_over_1000_rows_and_4_mib_lands(worker):
    from agent.transcript_repair import sync_flushed_message_markers
    _, store = worker
    live = [{'role': 'user' if n % 2 == 0 else 'assistant', 'content': f'{n}:' + 'x' * 4500} for n in range(1200)]
    for start in range(0, len(live), 300):  # the turn's own flushes: ordinary small appends
        rows = [dict(m) for m in live[start:start + 300]]
        store.append_messages_batch('owned', rows)
        sync_flushed_message_markers(live[start:start + 300], rows)
    pruned = [dict(m, content=m['content'][:8] + ' [pruned]') if n % 2 else dict(m) for n, m in enumerate(live)]
    store.archive_and_compact('owned', pruned, held_for_cas=live)
    kept = store.get_messages_as_conversation('owned')
    assert len(kept) == 1200 and kept[1]['content'].endswith('[pruned]') and kept[2]['content'] == live[2]['content']
    assert store.failure is None
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'a later message'}])
    assert store.get_messages_as_conversation('owned')[-1]['content'] == 'a later message'
