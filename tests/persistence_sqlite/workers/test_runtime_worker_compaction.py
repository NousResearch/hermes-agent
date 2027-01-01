"""Watermarked compaction and rotation share the worker receipt transaction."""
import pytest

from persistence.sqlite.conversation._store.messages import append_messages_batch, get_messages_as_conversation
from persistence.sqlite.conversation._store.sessions import create_session, get_session
from tests.persistence_sqlite.workers._runtime_worker import worker as worker  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


def test_watermarked_compaction_preserves_foreign_tail_and_rejects_stale_holder(worker):
    persistence, store = worker
    holder = persistence.holder()
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'old'}, {'role': 'assistant', 'content': 'carry'}])
    assert store.try_acquire_compression_lock('owned', 'holder')
    watermark = store.get_active_message_watermark('owned')
    append_messages_batch(holder, 'owned', [{'role': 'user', 'content': 'foreign tail', 'api_content': ' EXACT ',
                                            'display_metadata': {'_accepted_input_id': 'input-tail'}}])
    seq = store.journal['next_sequence']
    from persistence.sqlite.workers._receipt import mutate_worker_execution
    with pytest.raises(Exception, match='lease'):
        mutate_worker_execution(holder, **store.scope, sequence=seq, operation='compression.archive', payload={
            'messages': [{'role': 'assistant', 'content': 'bad'}], 'model_config_patch': None,
            'watermark': watermark, 'lock_holder': 'old', 'tail_count': 0})
    assert store.archive_and_compact('owned', [{'role': 'assistant', 'content': 'summary'},
        {'role': 'assistant', 'content': 'carry'}], watermark=watermark, lock_holder='holder', tail_count=1,
        model_config_patch={'_proactive_prune_rearm_tokens': 42}) == 3
    rows = store.get_messages_as_conversation('owned', include_row_ids=True)
    assert rows[-1]['content'] == 'foreign tail' and rows[-1]['api_content'] == ' EXACT '
    assert rows[-1]['display_metadata'] == {'_accepted_input_id': 'input-tail'}
    assert holder._read_one("SELECT COUNT(*) FROM messages WHERE session_id='owned' AND compacted=1")[0] == 1
    assert store.get_session_model_config_value('owned', '_proactive_prune_rearm_tokens') == 42


def test_publication_replay_advances_assignment_once_and_keeps_markers(worker):
    persistence, store = worker
    holder = persistence.holder()
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'before'}])
    assert store.try_acquire_compression_lock('owned', 'holder')
    watermark = store.get_active_message_watermark('owned')
    append_messages_batch(holder, 'owned', [{'role': 'user', 'content': 'foreign', 'api_content': ' exact tail ',
                                            'display_metadata': {'_accepted_input_id': 'delivery'}}])
    original = store.rpc
    def lost_ack(method, **params):
        original(method, **params)
        raise TimeoutError('lost-ack')
    store.rpc = lost_ack
    with pytest.raises(TimeoutError, match='lost-ack'):
        store.publish_compression_child(parent_session_id='owned', child_session_id='child', source='cli',
            messages=[{'role': 'assistant', 'content': 'summary'}], system_prompt='prefix',
            compression_lock_holder='holder', watermark=watermark)
    assert holder._read_one('SELECT session_id FROM worker_executions')[0] == 'child'
    assert get_session(holder, 'owned')['end_reason'] == 'compression'
    store.rpc = original
    store.retry_pending()
    assert store.scope['session_id'] == store.journal['scope']['session_id'] == 'child'
    store.append_messages_batch('child', [{'role': 'assistant', 'content': 'after'}])
    rows = store.get_messages_as_conversation('child')
    assert [r['content'] for r in rows] == ['summary', 'foreign', 'after']
    assert rows[1]['api_content'] == ' exact tail '
    assert rows[1]['display_metadata'] == {'_accepted_input_id': 'delivery'}
    assert store.get_compression_lineage('child') == ['owned', 'child']
    assert get_session(holder, 'child')['system_prompt'] == 'prefix'


def test_in_place_archive_without_a_lease_persists_from_a_worker(worker):
    """Proactive prune archives without a compression lease; the worker RPC
    must accept the same ``lock_holder=None`` the in-process store does, or the journal sticks in
    failure and every later persist of that turn raises."""
    persistence, store = worker
    holder = persistence.holder()
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'old'}, {'role': 'assistant', 'content': 'long'}])
    assert store.archive_and_compact('owned', [{'role': 'assistant', 'content': 'pruned'}],
                                     tail_count=0, model_config_patch=None) == 1
    assert store.failure is None and store.journal['pending'] == []
    rows = store.get_messages_as_conversation('owned')
    assert [r['content'] for r in rows] == ['pruned']
    assert holder._read_one("SELECT COUNT(*) FROM messages WHERE session_id='owned' AND compacted=1")[0] == 2
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'after'}])
    assert [r['content'] for r in store.get_messages_as_conversation('owned')] == ['pruned', 'after']


def test_in_place_live_dicts_persist_through_the_worker_like_direct(worker):
    """An in-place commit hands its LIVE list (``_db_persisted`` stamps, worker-local ``_`` bookkeeping) to
    archive_and_compact. The worker facade projects those dicts onto the closed handoff fields; otherwise the
    owner refuses the receipt and the sticky journal refuses every later persist of the session (helix4u #4)."""
    from agent.compaction.summary import stamp_db_persisted_markers
    from agent.compaction.persistence.store import commit_compaction
    from session_rules.turns import COMPRESSED_SUMMARY_METADATA_KEY
    persistence, store = worker
    holder = persistence.holder()
    create_session(holder, 'direct', 'cli')
    durable = {}
    # The direct writer commits through the storage interface; the worker through its owner's receipts.
    for sid, append, owner, interface in (
            ('direct', lambda sid, rows: append_messages_batch(holder, sid, rows), holder, persistence),
            ('owned', store.append_messages_batch, store, None)):
        live = [{'role': 'user', 'content': 'u1'}, {'role': 'assistant', 'content': 'a1'},
                {'role': 'user', 'content': 'u2'}]
        append(sid, live)
        for message in live:
            message['_db_persisted'] = True  # sync_flushed_message_markers' post-commit stamp
        marker = {'role': 'assistant', 'content': 'in-place summary', COMPRESSED_SUMMARY_METADATA_KEY: True,
                  '_worker_local_bookkeeping': True, '_compressed_summary_has_user_turn': False}
        compacted = [live[0], marker, live[2]]
        # Prefix + marker + suffix: the stamped originals are carried verbatim, not a positional tail.
        commit_compaction(owner, interface, sid, compacted,
                          carried_messages=[m for m in compacted if m.get('_db_persisted')])
        stamp_db_persisted_markers(compacted)
        assert marker['_worker_local_bookkeeping'] and marker['_db_persisted'] and isinstance(marker['_row_id'], int)
        append(sid, [{'role': 'assistant', 'content': 'after'}])
        durable[sid] = [r['content'] for r in get_messages_as_conversation(holder, sid)]
    assert store.failure is None and store.journal['pending'] == []
    assert durable['owned'] == durable['direct'] == ['u1', 'in-place summary', 'u2', 'after']

def test_a_held_row_refusal_releases_the_prune_and_the_worker_keeps_writing(worker):
    """The owner refuses the prune because a held row was rewritten before the commit: nothing was written
    and the sequence is not consumed, so the entry leaves the journal and the caller's own
    ``HeldRowRewritten`` skip keeps the turn running instead of latching the worker (#180228)."""
    from agent.runtime_session_store import WorkerPersistenceError
    from persistence.core.errors import HeldRowRewritten
    _, store = worker
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}])
    original = store.rpc

    def refused(method, **params):
        if params['operation'] == 'compression.archive':
            raise WorkerPersistenceError('held_row_rewritten')  # the owner's error frame for that refusal
        return original(method, **params)

    store.rpc = refused
    pruned = [{'role': 'assistant', 'content': 'pruned'}]
    with pytest.raises(HeldRowRewritten):
        store.archive_and_compact('owned', pruned, tail_count=0, model_config_patch=None)
    assert store.failure is None and store.journal['pending'] == []
    store.rpc = original
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'after'}])
    assert [m['content'] for m in store.get_messages_as_conversation('owned')] == ['q', 'a', 'after']
