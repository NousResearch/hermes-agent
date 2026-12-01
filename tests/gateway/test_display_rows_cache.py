"""``display_rows`` reuses a transcript's display projection until its revision moves."""
from __future__ import annotations

import pytest

from gateway import session_local_recovery
from gateway.session_local_recovery import display_rows
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture(autouse=True)
def _clear_display_cache():
    session_local_recovery._DISPLAY_ROWS_CACHE.clear()
    yield
    session_local_recovery._DISPLAY_ROWS_CACHE.clear()


def _rows(history):
    return [(row['role'], row['content'], row.get('archived', False)) for row in history]


def test_unchanged_history_reads_the_conversation_once(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'root', 'cli')
        seed_messages(store, 'root', {'role': 'user', 'content': 'one'},
                      {'role': 'assistant', 'content': 'two'})
        calls = []

        original = store.messages.read_conversation

        def counted(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(store.messages, 'read_conversation', counted)
        first = display_rows(store, 'root')
        first_calls = len(calls)
        second = display_rows(store, 'root')

        assert first_calls
        assert len(calls) == first_calls  # cache hit: no live or display conversation re-read
        assert second == first


def test_new_message_invalidates_the_cached_history(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'root', 'cli')
        seed_messages(store, 'root', {'role': 'user', 'content': 'one'})
        first = display_rows(store, 'root')
        seed_messages(store, 'root', {'role': 'assistant', 'content': 'two'})
        second = display_rows(store, 'root')

        assert _rows(first[1]) == [('user', 'one', False)]
        assert _rows(second[1]) == [('user', 'one', False), ('assistant', 'two', False)]


def test_cached_rows_are_private_copies(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'root', 'cli')
        seed_messages(store, 'root', {'role': 'user', 'content': 'one'})
        first = display_rows(store, 'root')
        first[1][0]['content'] = 'MUTATED'
        second = display_rows(store, 'root')

        assert second[1][0]['content'] == 'one'
