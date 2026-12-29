"""A ``compression.publish`` the owner answers with a refusal, or never acknowledges, latches the worker's store.

Only a refusal raised before the send is released; an owner answer or silence is not one.
"""
import copy

import pytest

from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError


@pytest.mark.parametrize('answer', ['receipt_result_too_large', 'outbox_full', 'dropped_ack', 'earlier_pending'])
def test_a_sent_or_blocked_rotation_stays_sticky(tmp_path, answer):
    """Only a refusal raised here before the send is released: an owner answer or silence is not one."""
    sent = []

    def owner(method, **params):
        sent.append(params['operation'])
        raise ConnectionError('ack lost') if answer in ('dropped_ack', 'earlier_pending') else RuntimeError(answer)

    store = RuntimeSessionStore(owner, {'session_id': 'owned'}, tmp_path / 'outbox', max_bytes=4096)
    size = 10
    try:
        if answer == 'earlier_pending':
            with pytest.raises(ConnectionError):
                store.append_messages_batch('owned', [{'role': 'user', 'content': 'first'}])
            size = 8000
        before = copy.deepcopy(store.journal)
        with pytest.raises(Exception, match='ack lost|' + answer):
            store.publish_compression_child(parent_session_id='owned', child_session_id='child', source='cli',
                                            messages=[{'role': 'user', 'content': 'x' * size}])
        assert store.failure
        assert sent == (['transcript.append'] if answer == 'earlier_pending' else ['compression.publish'])
        if answer == 'earlier_pending':
            assert store.journal == before
        with pytest.raises(WorkerPersistenceError):
            store.append_messages_batch('owned', [{'role': 'user', 'content': 'later'}])
        assert len(sent) == 1
    finally:
        store.failure = None
        store.journal['pending'] = []
        store.close()
