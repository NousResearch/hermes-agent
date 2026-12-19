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


def _call(n):
    return {'id': f'call_{n}', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}


def _page_keys(persistence):
    with persistence.holder()._read_ctx() as conn:
        return [k for (k,) in conn.execute("SELECT key FROM state_meta WHERE key LIKE 'worker-annotations:%'")]


@pytest.mark.parametrize('cap', ['request', 'reply', 'crash'])
def test_a_prune_the_owner_would_refuse_is_released_before_it_is_journaled(worker, monkeypatch, tmp_path, cap):
    """``request``: over the owner's receipt cap, refused before anything commits (journal untouched),
    never left pending to be resent and refused on every later write; the original transcript stays.
    ``reply``: through the repository boundary the gateway's ``worker.persist`` uses
    (``persist_operation``), the per-row annotations of a long append never travel inline. The batch
    still commits in ONE transaction (all rows or none, tool-call uids paired across it), the reply
    stays small, its annotations come back in pages, and the committed append replays exactly by
    sequence after another receipt and after the finish. ``crash``: epoch recovery and the orphan
    discard retire the execution and leave no annotation pages behind."""
    from agent import runtime_session_store
    from agent.runtime_session_store import WorkerPersistenceError
    from persistence.sqlite.workers import _receipt
    from persistence.workers import vocabulary
    persistence, store = worker
    live = _long_flushed(store, rows=40, size=2000)
    before = json.loads(json.dumps(store.journal))
    if cap == 'request':
        with monkeypatch.context() as caps:
            caps.setattr(runtime_session_store, 'RECEIPT_PAYLOAD_MAX_BYTES', 10_000)
            with pytest.raises(WorkerPersistenceError, match='outbox_full'):
                store.archive_and_compact('owned', [dict(m, content='[pruned]') for m in live], held_for_cas=live)
            assert store.failure is None and store.journal == before
        assert [m['content'] for m in store.get_messages_as_conversation('owned')] == [m['content'] for m in live]
        return
    monkeypatch.setattr(_receipt, 'RECEIPT_ANNOTATION_PAGE_BYTES', 2_000, raising=False)  # absent before paging
    monkeypatch.setattr(vocabulary, 'TRANSCRIPT_APPEND_CHUNK_ROWS', 10, raising=False)  # the removed chunking
    executions = persistence.worker_executions
    calls, replies = [], []

    def gateway(method, **params):  # gateway/session_worker.py's worker.persist
        calls.append(json.loads(json.dumps(params)))  # as sent (the worker annotates its dicts after)
        reply = executions.persist_operation(**params)
        replies.append(len(json.dumps(reply)))
        return reply
    store.rpc = gateway
    later = [{'role': 'user', 'content': f'later {n}'} for n in range(45)]
    later[19] = {'role': 'assistant', 'content': '', 'tool_calls': [_call(19)]}
    later[20] = {'role': 'tool', 'tool_call_id': 'call_19', 'content': 'out'}
    assert store.append_messages_batch('owned', later) == 45
    sent = [c['operation'] for c in calls]
    assert sent.count('transcript.append') == 1 and 'receipt.annotations' in sent, sent
    assert max(replies) < 3_000, replies  # never the 45 annotations inline
    assert all('_row_id' in m for m in later) and later[20]['_tool_call_uid'] is not None
    assert later[20]['_tool_call_uid'] in json.dumps(later[19]['_tool_call_uids'])
    assert [r.id for r in persistence.messages.read_transcript('owned')][-45:] == [m['_row_id'] for m in later]
    append = next(c for c in calls if c['operation'] == 'transcript.append')
    if cap == 'crash':
        # One transaction per append: a batch the owner refuses (row 30 is malformed) leaves none of its rows.
        bad = [{'role': 'user', 'content': f'bad {n}'} for n in range(45)]
        bad[30] = {'role': 'nobody', 'content': 'x'}
        with pytest.raises(Exception):
            store.append_messages_batch('owned', bad)
        assert not [r for r in persistence.messages.read_transcript('owned') if str(r.content).startswith('bad ')]
        page = dict(append, sequence=append['sequence'] + 1, operation='receipt.annotations',
                    payload={'sequence': append['sequence'], 'page': 0})
        assert executions.persist_operation(**page)['annotations']  # the page cache exists now
        from persistence.sqlite.authority._admission_store import recover_session_inputs
        from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
        from persistence.sqlite.workers._runtime_workers import discard_orphan_workers_on_reset
        holder = persistence.holder()
        recover_session_inputs(holder, epoch=begin_runtime_epoch(holder, instance_id='rebooted'))
        holder._execute_write(lambda conn: discard_orphan_workers_on_reset(conn, ['owned']))
        with holder._read_ctx() as conn:
            assert conn.execute("SELECT status FROM worker_executions WHERE execution_id='worker'").fetchone()[0] == 'terminal'
        assert _page_keys(persistence) == []
        return
    first = executions.persist_operation(**append)
    assert 'annotations' not in first and first['annotation_count'] == 45
    assert sent.count('receipt.annotations') == first['annotation_pages'] > 1, sent  # each page read once, never paged again
    nxt = store.journal['next_sequence']
    executions.persist_operation(**dict(append, sequence=nxt, operation='transcript.append',
                                        payload={'messages': [{'role': 'user', 'content': 'another receipt'}],
                                                 'turn_lease_holder': None}))
    assert _page_keys(persistence) == []  # the next receipt dropped the page cache
    assert executions.persist_operation(**append) == first  # exact replay by sequence after another receipt
    page = executions.persist_operation(**dict(append, sequence=nxt + 1, operation='receipt.annotations',
                                               payload={'sequence': append['sequence'], 'page': 0}))
    assert page['annotations'][0]['_row_id'] == later[0]['_row_id']  # rebuilt from the stored receipt
    executions.persist_operation(**dict(append, sequence=nxt + 2, operation='execution.finish', payload={}))
    assert _page_keys(persistence) == []
    assert executions.persist_operation(**append) == first  # and after the finish
