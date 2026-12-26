"""Compacted rows are display-only, not live context or rewind targets (#147638)."""
import threading

import pytest

from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import server


@pytest.fixture
def compacted(tmp_path, monkeypatch):
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        key = 'compact-demo'
        seed_session(db, key, 'desktop')
        question, answer, removed = seed_messages(
            db, key, {'role': 'user', 'content': 'original question'},
            {'role': 'assistant', 'content': 'archived answer'},
            {'role': 'user', 'content': 'rewound message'})
        db.messages.deactivate_message(key, removed)
        db.messages.compact(key, [NewMessage.from_live({'role': 'user', 'content': 'live tail'})])
        session = {'session_key': key, 'agent': None, 'history_lock': threading.RLock(),
                   'history': [], 'running': False}
        monkeypatch.setattr(server, '_hermes_home', tmp_path)
        monkeypatch.setattr(server, '_db', db)
        monkeypatch.setitem(server._sessions, 'compact-ui', session)
        yield session, question, answer
    finally:
        db.close()


def _rpc():
    response = server.handle_request({'id': 'h', 'method': 'session.history',
                                      'params': {'session_id': 'compact-ui'}})
    assert 'result' in response, response
    return response['result']


def test_rpc_marks_only_archived_turns(compacted):
    session, question, answer = compacted
    reply = _rpc()
    rows = reply['messages']
    assert [m['text'] for m in rows] == ['original question', 'archived answer', 'live tail']
    assert [m['row_id'] for m in rows[:2]] == [question, answer]
    assert [m.get('archived', False) for m in rows] == [True, True, False]
    assert reply['count'] == len(rows)
    assert session['history'] == []


def test_slash_renders_archived_rows_without_restoring_rewound_turns(compacted):
    session, *_ = compacted
    text = server._format_live_history_output('compact-ui', session, '')
    assert 'archived answer' in text and 'original question' in text
    assert 'live tail' in text and 'rewound message' not in text
    assert session['history'] == []


def test_context_keeps_the_live_read(compacted):
    session, *_ = compacted
    output = server._format_live_context_output('compact-ui', session, '')
    assert output.splitlines()[0] == 'Conversation: 1 messages'
    assert 'archived answer' not in output


def test_history_budget_drops_only_the_archive(compacted, monkeypatch):
    from gateway import session_local_recovery
    session, *_ = compacted
    monkeypatch.setattr(session_local_recovery, 'RESUME_HISTORY_BYTES', 1)
    rows = _rpc()['messages']
    assert [m['text'] for m in rows] == ['live tail']
    assert rows[0].get('archived_truncated') is True
    assert not rows[0].get('archived')
    text = server._format_live_history_output('compact-ui', session, '')
    assert 'live tail' in text and 'archived answer' not in text


def test_history_over_resume_limit_keeps_the_previous_active_read(compacted, monkeypatch):
    import storage_limits
    session, *_ = compacted
    monkeypatch.setattr(storage_limits, 'resolved_max_resume_messages', lambda: 1)
    assert [m['text'] for m in _rpc()['messages']] == ['live tail']
    text = server._format_live_history_output('compact-ui', session, '')
    assert 'live tail' in text and 'archived answer' not in text


def test_volatile_history_without_db_key_keeps_the_in_memory_turn(compacted):
    session, *_ = compacted
    session['session_key'] = ''
    session['history'] = [{'role': 'assistant', 'content': 'not yet saved'}]
    assert [m['text'] for m in _rpc()['messages']] == ['not yet saved']
    assert 'not yet saved' in server._format_live_history_output('compact-ui', session, '')
