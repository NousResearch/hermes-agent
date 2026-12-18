"""Reply visibility settles only the exact pending turn; model rows remain intact."""
import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope


@pytest.mark.parametrize('hidden', [True, False])
def test_exact_turn_visibility_preserves_content_and_other_metadata(tmp_path, hidden):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.sessions.create(NewSession(session_id='one', source='cli'))
        store.sessions.create(NewSession(session_id='other', source='cli'))
        repo = store.messages
        first, second = [repo.append('one', NewMessage(
            role='assistant', content='[SILENT]', display_kind='hidden',
            display_metadata={'pending_silence_turn': turn, 'fixture': 'keep'},
        )) for turn in ('first', 'second')]
        repo.set_reaction('one', first, '👍', author='user')
        assert not repo.settle_reply_visibility('other', first, turn_id='first', hidden=hidden)
        assert not repo.settle_reply_visibility('one', first, turn_id='second', hidden=hidden)
        assert repo.settle_reply_visibility('one', first, turn_id='first', hidden=hidden)
        assert repo.settle_reply_visibility('one', first, turn_id='first', hidden=hidden)
        assert not repo.settle_reply_visibility('one', first, turn_id='first', hidden=not hidden)
        rows = repo.read_transcript('one')
        assert [r.id for r in rows] == [first, second]
        assert [r.content for r in rows] == ['[SILENT]', '[SILENT]']
        assert rows[0].display_kind == ('hidden' if hidden else None)
        assert rows[1].display_kind == 'hidden'
        assert rows[0].display_metadata['fixture'] == 'keep'
        assert rows[0].display_metadata['reactions'][0]['emoji'] == '👍'
        assert 'pending_silence_turn' not in rows[0].display_metadata


def test_settled_reply_keeps_its_display_slot(tmp_path):
    # Un-hiding a held reply must not drop it off the display index: a read-only transcript
    # reader cannot re-fold the session and falls to the whole-transcript legacy scan.
    import sqlite3
    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.sessions.create(NewSession(session_id='one', source='local'))
        store.messages.append('one', NewMessage(role='user', content='hi'))
        reply = store.messages.append('one', NewMessage(
            role='assistant', content='hello', display_kind='hidden',
            display_metadata={'pending_silence_turn': 'turn'}))
        assert store.messages.settle_reply_visibility('one', None, turn_id='turn', hidden=False)
    conn = sqlite3.connect(tmp_path / 'state.db')
    row = conn.execute('SELECT display_kind, display_order, display_identity IS NOT NULL FROM messages '
                       'WHERE id = ?', (reply,)).fetchone()
    conn.close()
    assert row == (None, reply, 1)
