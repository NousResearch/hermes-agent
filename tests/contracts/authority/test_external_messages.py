"""Speech receipts fence the owner and commit atomically with the transcript."""
import pytest

from persistence.authority.external_messages import ExternalMessage
from persistence.conversation.messages import TranscriptRead
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_seed import seed_session


def test_replay_and_rollback_preserve_receipts_and_transcript(backend, scope_a):
    store = backend.open(scope_a)
    seed_session(store, 'speech', source='gui')
    epoch = store.runtime.begin_epoch(instance_id='owner')

    def record(*messages):
        return store.runtime.append_external_messages(epoch=epoch, session_id='speech',
                                                       messages=messages)

    first = ExternalMessage('user', 'First', 'first')
    second = ExternalMessage('user', 'Second', 'second')
    first_receipt = record(first)
    second_receipt = record(second)
    retry = record(first, second)
    assert retry.messages == first_receipt.messages + second_receipt.messages
    assert not retry.inserted_ids
    with pytest.raises(AuthorityRefusal, match='client_id_conflict'):
        record(ExternalMessage('user', 'Rolled back', 'third'), ExternalMessage('user', 'Changed', 'first'))
    third = record(ExternalMessage('assistant', 'Third', 'third'))
    assert third.inserted_ids == (third.messages[0].id,)
    assert [row.content for row in store.messages.read_transcript('speech', TranscriptRead())] == [
        'First', 'Second', 'Third']


def test_stale_owner_cannot_append_or_replay_and_profiles_are_isolated(backend, scope_a, scope_b):
    first, second = backend.open(scope_a), backend.open(scope_b)
    for store in (first, second):
        seed_session(store, 'speech', source='gui')
    epoch = first.runtime.begin_epoch(instance_id='old-owner')
    messages = (ExternalMessage('user', 'Private speech', 'one'),)
    receipt = first.runtime.append_external_messages(epoch=epoch, session_id='speech', messages=messages)
    current = first.runtime.begin_epoch(instance_id='new-owner')
    with pytest.raises(AuthorityRefusal, match='stale_epoch'):
        first.runtime.append_external_messages(epoch=epoch, session_id='speech', messages=messages)
    replay = first.runtime.append_external_messages(epoch=current, session_id='speech', messages=messages)
    assert replay.messages == receipt.messages and not replay.inserted_ids
    assert not second.messages.read_transcript('speech', TranscriptRead())
