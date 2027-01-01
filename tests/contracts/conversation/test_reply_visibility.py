"""Silence settlement owns a turn's rows, not somebody else's hidden presentation."""
import pytest

from persistence.core.identity import SessionId
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession


@pytest.mark.parametrize('hidden', [True, False])
@pytest.mark.parametrize('archived', [True, False])
def test_turn_reply_visibility_is_fenced_and_idempotent(backend, scope_a, scope_b, hidden, archived):
    sid = SessionId('reply-hold')
    for scope in (scope_a, scope_b):
        backend.open(scope).sessions.create(NewSession(session_id=sid, source='cli'))
    repo = backend.open(scope_a).messages
    ids = [repo.append(sid, NewMessage(role='assistant', content=text, display_kind='hidden',
            display_metadata={'pending_silence_turn': turn, 'silence_admission_id': 'admission', 'keep': 'yes'}))
           for text, turn in [('Commentary.', 'one'), ('Answer.', 'one'), ('Other turn.', 'two')]]
    protected = repo.append(sid, NewMessage(role='assistant', content='Redactor answer.', display_kind='hidden'))
    if archived:
        repo.compact(sid, [NewMessage(role='user', content='Summary.')])
    before = repo.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))
    assert set(repo.pending_reply_holds(sid)) == {('one', 'admission'), ('two', 'admission')}
    assert not backend.open(scope_b).messages.settle_reply_visibility(sid, None, turn_id='one', hidden=hidden)
    assert not repo.settle_reply_visibility(sid, ids[0], turn_id='two', hidden=hidden)
    assert repo.settle_reply_visibility(sid, None, turn_id='one', hidden=hidden)
    assert repo.settle_reply_visibility(sid, None, turn_id='one', hidden=hidden)
    assert not repo.settle_reply_visibility(sid, None, turn_id='one', hidden=not hidden)
    after = repo.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))
    assert [(row.id, row.content) for row in after] == [(row.id, row.content) for row in before]
    by_id = {row.id: row for row in after}
    assert [by_id[i].display_kind for i in ids] == ['hidden' if hidden else None, 'hidden' if hidden else None, 'hidden']
    assert by_id[protected].display_kind == 'hidden' and not by_id[protected].display_metadata
    assert all(by_id[i].display_metadata['keep'] == 'yes' for i in ids)
    assert repo.pending_reply_holds(sid) == (('two', 'admission'),)
