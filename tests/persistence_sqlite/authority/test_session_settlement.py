"""Settle is a durable attention receipt, independent of archive (#88549)."""
import pytest

from persistence.authority.admissions import GateRefusal
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.authority._admission_store import admit_session_input, claim_session_input, recover_session_inputs
from persistence.sqlite.workers._executions import register_worker_execution
from persistence.sqlite.authority._mutation import mutate_runtime_session
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import append_message, append_messages_batch
from persistence.sqlite.conversation._store.settlement import wake_in_transaction
from persistence.sqlite.conversation._store.sessions import create_session, end_session, get_session, list_sessions_rich, set_session_read


def _settle(holder, epoch, sid='s', revision=0, value=True, request='settle'):
    return mutate_runtime_session(holder, epoch=epoch, principal_id='human', session_id=sid,
        request_id=request, expected_revision=revision, operation='sidebar', payload={'settled': value})


def test_receipt_survives_restart_reading_and_metadata_but_new_message_wakes(store):
    holder = store.holder()
    create_session(holder, 's', 'desktop')
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    holder._write_sql("UPDATE sessions SET pinned=1, project_id='project' WHERE id='s'")
    receipt = _settle(holder, epoch)[0]
    assert receipt['settled'] is True
    peer = StoreHolder(store.store_path)
    try:
        row = get_session(peer, 's')
        assert row['settled_at'] > 0 and not row['archived'] and row['pinned']
        assert row['project_id'] == 'project'
        set_session_read(peer, 's')
        assert get_session(peer, 's')['settled_at'] == row['settled_at']
        assert _settle(peer, epoch)[0] == receipt
        assert list_sessions_rich(peer)[0]['settled_at'] == row['settled_at']
        append_message(peer, 's', role='user', content='synthetic inbound message')
        assert get_session(peer, 's')['settled_at'] is None
        assert not get_session(peer, 's')['archived']
    finally:
        peer.close()


def test_settle_refuses_unread_and_stale_restore_cannot_overwrite_new_attention(store):
    holder = store.holder()
    create_session(holder, 's', 'desktop')
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    set_session_read(holder, 's', False)
    with pytest.raises(AuthorityRefusal, match='session_unread'):
        _settle(holder, epoch)
    set_session_read(holder, 's')
    _settle(holder, epoch)
    append_message(holder, 's', role='assistant', content='synthetic result')
    with pytest.raises(AuthorityRefusal, match='revision_conflict'):
        _settle(holder, epoch, revision=1, value=False, request='restore')
    assert get_session(holder, 's')['settled_at'] is None


@pytest.mark.parametrize('obligation', ['queued', 'started', 'unknown', 'worker'])
def test_settle_never_hides_durable_work(store, obligation):
    holder = store.holder()
    create_session(holder, 's', 'desktop')
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    if obligation == 'worker':
        register_worker_execution(holder, epoch=epoch, execution_id='worker', session_id='s',
            generation=0, kind='child', adoption_secret='synthetic')
    else:
        admit_session_input(holder, epoch=epoch, principal_id='human', session_id='s', request_id='input', payload={'text': 'synthetic work'})
        if obligation != 'queued':
            claim_session_input(holder, epoch=epoch, session_id='s')
        if obligation == 'unknown':
            epoch = begin_runtime_epoch(holder, instance_id='replacement')
            recover_session_inputs(holder, epoch=epoch)
    with pytest.raises(AuthorityRefusal, match='session_busy|unknown_execution'):
        _settle(holder, epoch)
    assert get_session(holder, 's')['settled_at'] is None


def test_settle_and_inbound_wake_cover_compression_lineage(store):
    holder = store.holder()
    create_session(holder, 's', 'desktop')
    create_session(holder, 'tip', 'desktop', parent_session_id='s')
    end_session(holder, 's', 'compression')
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    _settle(holder, epoch, sid='tip')
    assert get_session(holder, 's')['settled_at'] == get_session(holder, 'tip')['settled_at']
    append_message(holder, 'tip', role='assistant', content='synthetic remote completion')
    assert get_session(holder, 's')['settled_at'] is None
    assert get_session(holder, 'tip')['settled_at'] is None


def test_remote_queued_input_wakes_once_and_busy_child_blocks_parent_settlement(store):
    holder = store.holder()
    create_session(holder, 's', 'desktop')
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    _settle(holder, epoch)
    admit_session_input(holder, epoch=epoch, principal_id='remote', session_id='s', request_id='inbound', payload={'text': 'synthetic inbound'})
    woke = get_session(holder, 's')
    assert woke['settled_at'] is None
    admit_session_input(holder, epoch=epoch, principal_id='remote', session_id='s', request_id='inbound', payload={'text': 'synthetic inbound'})
    assert get_session(holder, 's')['runtime_revision'] == woke['runtime_revision']
    create_session(holder, 'parent', 'desktop')
    create_session(holder, 'child', 'desktop', parent_session_id='parent', model_config={'_delegate_from': 'parent'})
    register_worker_execution(holder, epoch=epoch, execution_id='child-worker', session_id='child', generation=0, kind='child', adoption_secret='synthetic')
    with pytest.raises(AuthorityRefusal, match='session_busy'):
        _settle(holder, epoch, sid='parent')
    assert get_session(holder, 'parent')['settled_at'] is None


def test_explicit_restore_and_undo_restart_inactivity_without_faking_conversation_activity(store, monkeypatch):
    holder = store.holder()
    now = 30 * 86400.0
    monkeypatch.setattr('time.time', lambda: now)
    create_session(holder, 's', 'desktop')
    append_message(holder, 's', role='assistant', content='synthetic old result', timestamp=now - 20 * 86400)
    holder._write_sql("UPDATE sessions SET started_at=? WHERE id='s'", (now - 20 * 86400,))
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    activity = list_sessions_rich(holder)[0]['last_active']
    assert activity == now - 20 * 86400
    _settle(holder, epoch)
    _settle(holder, epoch, revision=1, value=False, request='restore')
    peer = StoreHolder(store.store_path)
    try:
        restored = list_sessions_rich(peer)[0]
        assert restored['settled_at'] is None
        assert restored['settlement_active_at'] == now
        assert restored['last_active'] == activity
        _settle(peer, epoch, revision=2, request='settle-again')
        _settle(peer, epoch, revision=3, value=False, request='undo')
        peer.close()
        peer = StoreHolder(store.store_path)
        after_undo = list_sessions_rich(peer)[0]
        assert after_undo['settlement_active_at'] == now
        assert after_undo['settled_at'] is None
        assert after_undo['last_active'] == activity
    finally:
        peer.close()


def test_failed_send_title_and_metadata_never_wake_settled_session(store):
    holder = store.holder()
    create_session(holder, 's', 'desktop')
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    _settle(holder, epoch)
    original = get_session(holder, 's')
    with pytest.raises(AuthorityRefusal, match='permission_denied'):
        admit_session_input(holder, epoch=epoch, principal_id='human', session_id='s', request_id='refused-send',
                            payload={'text': 'synthetic refused send'}, gate=GateRefusal('permission_denied'))
    assert get_session(holder, 's') == original
    mutate_runtime_session(holder, epoch=epoch, principal_id='human', session_id='s', request_id='metadata',
        expected_revision=1, operation='sidebar', payload={'title': 'Synthetic renamed chat', 'pinned': True})
    changed = get_session(holder, 's')
    assert changed['settled_at'] == original['settled_at']
    assert changed.get('settlement_active_at') == original.get('settlement_active_at')


def test_unsettled_ordinary_message_wake_is_an_indexed_point_probe(store):
    holder = store.holder()
    create_session(holder, 'ordinary', 'desktop')
    create_session(holder, 'unrelated-settled', 'desktop')
    holder._write_sql("UPDATE sessions SET settled_at=100 WHERE id='unrelated-settled'")
    holder._execute_write(lambda conn: conn.executemany(
        'INSERT INTO sessions(id,source,started_at) VALUES(?,?,?)',
        [(f'synthetic-{i}', 'desktop', 1.0) for i in range(2048)]))
    instructions = [0]
    def count():
        instructions[0] += 1
        return 0
    def wake(conn):
        conn.set_progress_handler(count, 1)
        try:
            wake_in_transaction(holder, conn, 'ordinary')
        finally:
            conn.set_progress_handler(None, 0)
    holder._execute_write(wake)
    assert instructions[0] < 64, 'an unrelated ordinary message must not traverse the compression lineage'
    assert get_session(holder, 'unrelated-settled')['settled_at'] == 100


def test_fresh_compression_tip_without_receipt_still_wakes_settled_ancestor(store):
    holder = store.holder()
    create_session(holder, 'root', 'desktop')
    create_session(holder, 'fresh-tip', 'desktop', parent_session_id='root')
    end_session(holder, 'root', 'compression')
    holder._write_sql("UPDATE sessions SET settled_at=100 WHERE id='root'")
    append_message(holder, 'fresh-tip', role='assistant', content='Synthetic completion')
    assert get_session(holder, 'root')['settled_at'] is None
    assert get_session(holder, 'fresh-tip')['settled_at'] is None


def test_bulk_replay_and_compression_preserve_receipt_but_fresh_bulk_messages_wake(store):
    holder = store.holder()
    create_session(holder, 's', 'desktop')
    messages = [{'role': 'user', 'content': 'Synthetic prompt', 'timestamp': 100.0},
                {'role': 'assistant', 'content': 'Synthetic reply', 'timestamp': 101.0}]
    assert append_messages_batch(holder, 's', messages) == 2
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    _settle(holder, epoch)
    receipt = get_session(holder, 's')['settled_at']
    assert append_messages_batch(holder, 's', messages) == 0
    kept = [dict(message) for message in messages]
    assert get_session(holder, 's')['settled_at'] == receipt
    publish_compression_child(holder, parent_session_id='s', child_session_id='child', source='desktop',
                              messages=kept, require_compression_lease=False)
    assert get_session(holder, 's')['settled_at'] == receipt
    assert get_session(holder, 'child')['settled_at'] == receipt
    assert append_messages_batch(holder, 'child', kept) == 0
    assert get_session(holder, 'child')['settled_at'] == receipt
    assert append_messages_batch(holder, 'child', [{'role': 'assistant', 'content': 'Synthetic new result'}]) == 1
    assert all(get_session(holder, sid)['settled_at'] is None for sid in ('s', 'child'))


def test_compression_preserves_explicit_active_cooldown(store):
    holder = store.holder()
    create_session(holder, 's', 'desktop')
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    _settle(holder, epoch, value=False, request='return')
    active_at = get_session(holder, 's')['settlement_active_at']
    publish_compression_child(holder, parent_session_id='s', child_session_id='child', source='desktop',
                              messages=[{'role': 'system', 'content': 'Synthetic compressed history'}],
                              require_compression_lease=False)
    assert get_session(holder, 'child')['settlement_active_at'] == active_at
    assert get_session(holder, 'child')['settled_at'] is None


def test_settlement_refuses_persisted_error_even_on_an_idle_read_session(store):
    holder = store.holder()
    create_session(holder, 's', 'desktop')
    holder._write_sql("UPDATE sessions SET handoff_error='Synthetic handoff failure' WHERE id='s'")
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    with pytest.raises(AuthorityRefusal, match='session_busy'):
        _settle(holder, epoch)
    assert get_session(holder, 's')['settled_at'] is None
