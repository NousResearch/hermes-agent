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
    page_read = dict(append, sequence=nxt + 1, operation='receipt.annotations',
                     payload={'sequence': append['sequence'], 'page': 0})
    page = executions.persist_operation(**page_read)
    assert page['annotations'][0]['_row_id'] == later[0]['_row_id']  # rebuilt from the stored receipt
    executions.persist_operation(**dict(append, sequence=nxt + 2, operation='execution.finish', payload={}))
    assert _page_keys(persistence) == []
    assert executions.persist_operation(**append) == first  # and after the finish
    assert executions.persist_operation(**page_read) == page  # a page read replays from the receipt...
    assert _page_keys(persistence) == []  # ...without repopulating a terminal execution's page cache


@pytest.mark.parametrize('shape', ['slow_commit', 'slow_replays', 'late_status'])
def test_a_write_still_committing_when_the_rpc_wait_runs_out_is_waited_for_not_sticky(worker, tmp_path, monkeypatch, shape):
    """``slow_commit``: a long write still committing outlasts the worker's RPC wait (the owner's write
    lock holds every resend too). Through the real WorkerRPC and a slow owner, the worker asks
    ``receipt.status`` (read-only) and keeps waiting while the owner reports the entry in flight, then
    takes the stored receipt by exact replay: the append lands once, nothing goes sticky, and the next
    append works. Before, the resend window ran out and the store went sticky.
    ``slow_replays``: every send of the entry is slower than the RPC wait. The entry has ONE absolute
    deadline (its initial flight plus a single fresh replay window), never renewed per replay, so the
    worker stops after a bounded number of sends instead of holding the store lock indefinitely.
    ``late_status``: the not-in-flight answer reaches the worker only after the entry's deadline (a
    delayed status reply, or a process resumed late): the remaining replay time is checked before
    the first replay, so none starts."""
    import threading
    import time
    from websockets.sync.client import connect
    from websockets.sync.server import serve
    import agent.runtime_session_store as rss
    from agent.runtime_session_store import RuntimeSessionStore, WorkerRPC, _OwnerLink
    try:
        from gateway.session_worker import persist_tracked, receipt_in_flight
    except ImportError:  # before receipt.status
        def persist_tracked(persistence, key, **kwargs):
            return persistence.worker_executions.persist_operation(**kwargs)

        def receipt_in_flight(key):
            raise RuntimeError('invalid_params')
    persistence, fixture_store = worker
    scope = {k: fixture_store.scope[k] for k in ('epoch', 'execution_id', 'session_id', 'generation')}
    monkeypatch.setattr(rss, '_worker_rpc_patience_s', lambda: 0.4)
    monkeypatch.setattr(rss, 'RECEIPT_RECOVERY_S', 1.0)
    monkeypatch.setattr(rss, '_IN_FLIGHT_POLL_S', 0.1, raising=False)
    monkeypatch.setattr(rss, '_IN_FLIGHT_COMMIT_BYTES_PER_S', 500, raising=False)  # this ~2 KB write: a ~5 s deadline
    write_lock = threading.Lock()
    slow = {'slow_commit': {'left': 1, 's': 2.5}, 'slow_replays': {'left': 8, 's': 0.6},
            'late_status': {'left': 1, 's': 0.6}}[shape]
    sends = []

    class SlowOwner:  # the owner's write lock: a resend waits behind the commit in flight
        class worker_executions:
            @staticmethod
            def persist_operation(**kwargs):
                with write_lock:
                    if kwargs['operation'] == 'transcript.append':
                        sends.append(time.monotonic())
                    if kwargs['operation'] == 'transcript.append' and slow['left']:
                        slow['left'] -= 1
                        time.sleep(slow['s'])  # health: allow HX013 -- the slow commit outlasting the RPC wait IS the behaviour under test
                    return persistence.worker_executions.persist_operation(**kwargs)

    def handle(ws):
        for raw in ws:
            request = json.loads(raw)
            params = request['params']
            fields = {k: params[k] for k in ('epoch', 'execution_id', 'session_id', 'generation', 'sequence',
                                             'operation', 'payload')}
            try:
                if params['operation'] == 'receipt.status':
                    result = {'in_flight': receipt_in_flight(
                        ('p', params['execution_id'], params['generation'], params['payload']['sequence']))}
                else:
                    result = persist_tracked(SlowOwner, ('p', params['execution_id'], params['generation'],
                                                         params['sequence']), **fields)
                reply = {'jsonrpc': '2.0', 'id': request['id'], 'result': result}
            except Exception as exc:
                reply = {'jsonrpc': '2.0', 'id': request['id'], 'error': {'message': str(exc)}}
            try:
                ws.send(json.dumps(reply))
            except Exception:
                return  # the worker gave up on this connection
    with serve(handle, '127.0.0.1', 0, ping_interval=None, compression=None) as server:
        port = server.socket.getsockname()[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()

        class Local(WorkerRPC):
            def _connection(self):
                if self.link is None:
                    self.link = _OwnerLink(connect(f'ws://127.0.0.1:{port}', proxy=None, ping_interval=None,
                                                   compression=None, close_timeout=1), None)
                return self.link
        rpc = Local(tmp_path)
        store = RuntimeSessionStore(rpc, scope, tmp_path / 'rpc-outbox')
        if shape == 'late_status':
            monkeypatch.setattr(rss, '_IN_FLIGHT_COMMIT_BYTES_PER_S', 10 ** 9, raising=False)  # flight: the 1 s window
            waited = store._wait_while_in_flight

            def late(entry, deadline):  # the "done" answer arrives 1.5 s late, past flight + replay window
                done = waited(entry, deadline)
                time.sleep(1.5)  # health: allow HX013 -- the late status reply IS the behaviour under test
                return done
            monkeypatch.setattr(store, '_wait_while_in_flight', late)
        try:
            if shape == 'late_status':
                from agent.runtime_session_store import WorkerPersistenceError, WorkerReceiptTimeout
                with pytest.raises((WorkerPersistenceError, WorkerReceiptTimeout)):
                    store.append_messages_batch('owned', [{'role': 'user', 'content': f'r{n}'} for n in range(50)])
                assert len(sends) == 1, sends  # no replay started past the deadline
                return
            if shape == 'slow_replays':
                from agent.runtime_session_store import WorkerPersistenceError, WorkerReceiptTimeout
                begun = time.monotonic()
                with pytest.raises((WorkerPersistenceError, WorkerReceiptTimeout)):
                    store.append_messages_batch('owned', [{'role': 'user', 'content': f'r{n}'} for n in range(50)])
                # 0.6 s flight + one 1 s replay window: bounded, never the eight slow sends it would renew to.
                assert len(sends) <= 4 and time.monotonic() - begun < 3.0, (len(sends), time.monotonic() - begun)
                return
            assert store.append_messages_batch('owned', [{'role': 'user', 'content': f'r{n}'} for n in range(50)]) == 50
            assert store.failure is None and not store.journal['pending']
            assert store.append_messages_batch('owned', [{'role': 'user', 'content': 'next'}]) == 1
        finally:
            rpc.close()
            server.shutdown()
    rows = [r.content for r in persistence.messages.read_transcript('owned')]
    assert rows.count('r0') == 1 and 'next' in rows, rows
