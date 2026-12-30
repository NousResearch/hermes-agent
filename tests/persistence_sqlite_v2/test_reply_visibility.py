"""Reply visibility settles only the exact pending turn; model rows remain intact.

Ported from legacy's ``tests/persistence_sqlite/conversation/test_reply_visibility.py`` (main 8c2ffb769bf). Its
second case reads legacy's display index columns; here a settled reply keeps its place in the display read.
"""

from __future__ import annotations

from typing import Any

import pytest

from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # noqa: F401 -- the sqlite-v2 store fixture


@pytest.mark.parametrize('hidden', [True, False])
def test_exact_turn_visibility_preserves_content_and_other_metadata(store: Any, hidden: bool):
    store.sessions.create(NewSession(session_id='one', source='cli'))
    store.sessions.create(NewSession(session_id='other', source='cli'))
    repo = store.messages
    first, second = [repo.append('one', NewMessage(
        role='assistant', content='[SILENT]', display_kind='hidden',
        display_metadata={'pending_silence_turn': turn, 'fixture': 'keep'},
    )) for turn in ('first', 'second')]
    repo.set_reaction('one', first, '\U0001f44d', author='user')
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
    assert rows[0].display_metadata['reactions'][0]['emoji'] == '\U0001f44d'
    assert 'pending_silence_turn' not in rows[0].display_metadata


def test_settled_reply_keeps_its_display_slot(store: Any):
    store.sessions.create(NewSession(session_id='one', source='local'))
    store.messages.append('one', NewMessage(role='user', content='hi'))
    reply = store.messages.append('one', NewMessage(
        role='assistant', content='hello', display_kind='hidden',
        display_metadata={'pending_silence_turn': 'turn'}))
    assert store.messages.settle_reply_visibility('one', None, turn_id='turn', hidden=False)
    shown = store.messages.read_transcript('one', TranscriptRead(view=TranscriptView.DISPLAY))
    assert [(r.id, r.content, r.display_kind) for r in shown][-1] == (reply, 'hello', None)
