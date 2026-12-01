"""``display_rows`` reuses a transcript's display projection until its revision moves."""
from __future__ import annotations

import threading

import pytest

from gateway import session_local_recovery
from gateway.session_local_recovery import display_rows
from persistence.conversation.messages import NewMessage, ReplaceMode
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture(autouse=True)
def _clear_display_cache():
    session_local_recovery._DISPLAY_ROWS_CACHE.clear()
    yield
    session_local_recovery._DISPLAY_ROWS_CACHE.clear()


def _rows(history):
    return [(row['role'], row['content'], row.get('archived', False)) for row in history]


def _count_reads(store, monkeypatch):
    calls = []
    original = store.messages.read_conversation

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(store.messages, 'read_conversation', counted)
    return calls


def test_unchanged_history_reads_the_conversation_once(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'root', 'cli')
        seed_messages(store, 'root', {'role': 'user', 'content': 'one'},
                      {'role': 'assistant', 'content': 'two'})
        calls = _count_reads(store, monkeypatch)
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


def test_nested_tool_call_rows_are_private_copies_on_cold_and_hit(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'root', 'cli')
        seed_messages(store, 'root', {'role': 'user', 'content': 'q'},
                      {'role': 'assistant', 'content': '',
                       'tool_calls': [{'id': 'call_1', 'type': 'function',
                                       'function': {'name': 'f', 'arguments': '{"a":1}'}}]})
        original = '{"a":1}'
        cold = display_rows(store, 'root')
        cold_call = next(row for row in cold[1] if row.get('tool_calls'))['tool_calls'][0]
        assert cold_call['function']['arguments'] == original
        cold_call['function']['arguments'] = '{"a":"COLD"}'

        hit = display_rows(store, 'root')
        hit_call = next(row for row in hit[1] if row.get('tool_calls'))['tool_calls'][0]
        assert hit_call['function']['arguments'] == original
        hit_call['function']['arguments'] = '{"a":"HIT"}'

        again = display_rows(store, 'root')
        again_call = next(row for row in again[1] if row.get('tool_calls'))['tool_calls'][0]
        assert again_call['function']['arguments'] == original


def test_in_place_rewrites_invalidate_the_cache(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'root', 'cli')
        ids = seed_messages(store, 'root', {'role': 'user', 'content': 'one'},
                            {'role': 'assistant', 'content': 'two'})
        calls = _count_reads(store, monkeypatch)
        display_rows(store, 'root')

        before = len(calls)
        store.messages.set_user_message_content('root', ids[0], 'edited')
        rewritten = display_rows(store, 'root')
        assert len(calls) > before
        assert rewritten[1][0]['content'] == 'edited'

        before = len(calls)
        store.messages.set_message_api_content('root', ids[0], 'edited', 'API-BLOB')
        display_rows(store, 'root')
        assert len(calls) > before

        before = len(calls)
        store.messages.set_reaction('root', ids[1], 'thumbsup', author='me')
        display_rows(store, 'root')
        assert len(calls) > before


def test_deactivate_and_replace_transcript_invalidate_the_cache(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'root', 'cli')
        ids = seed_messages(store, 'root', {'role': 'user', 'content': 'q1'},
                            {'role': 'assistant', 'content': 'a1'})
        display_rows(store, 'root')
        store.messages.deactivate_message('root', ids[1])
        deactivated = display_rows(store, 'root')
        assert _rows(deactivated[1]) == [('user', 'q1', False)]

        store.messages.replace_transcript('root', [NewMessage.from_live(m) for m in [
            {'role': 'user', 'content': 'q1'}, {'role': 'assistant', 'content': 'a2'}]],
            ReplaceMode.PRESERVE_EXISTING_ARCHIVE)
        replaced = display_rows(store, 'root')
        assert ('assistant', 'a2', False) in _rows(replaced[1])


def test_rewind_and_compaction_invalidate_the_cache(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'root', 'cli')
        seed_messages(store, 'root', {'role': 'user', 'content': 'q1'},
                      {'role': 'assistant', 'content': 'a1'})
        display_rows(store, 'root')
        store.messages.rewind_user_turn('root', 0)
        rewound = display_rows(store, 'root')
        assert ('assistant', 'a1', False) not in _rows(rewound[1])

        seed_messages(store, 'root', {'role': 'user', 'content': 'TQ'},
                      {'role': 'assistant', 'content': 'TA'})
        display_rows(store, 'root')
        store.messages.compact('root', [NewMessage.from_live(m) for m in [
            {'role': 'user', 'content': 'SUMMARY: everything before'},
            {'role': 'user', 'content': 'TQ'}, {'role': 'assistant', 'content': 'TA'}]],
            carried_tail_count=2)
        compacted = display_rows(store, 'root')
        assert any('SUMMARY' in str(row.get('content')) for row in compacted[1])


def test_resume_too_large_is_cached_and_keyed_by_the_limit(tmp_path, monkeypatch):
    import storage_limits

    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'root', 'cli')
        seed_messages(store, 'root', {'role': 'user', 'content': 'one'},
                      {'role': 'assistant', 'content': 'two'})
        calls = _count_reads(store, monkeypatch)
        monkeypatch.setattr(storage_limits, 'resolved_max_resume_messages', lambda: 1)
        limited = display_rows(store, 'root')
        assert limited[1] == [] and limited[2] is False and limited[0]
        before = len(calls)
        assert display_rows(store, 'root') == limited
        assert len(calls) == before

        monkeypatch.setattr(storage_limits, 'resolved_max_resume_messages', lambda: 500)
        assert display_rows(store, 'root')[1]


def test_profiles_with_the_same_session_id_do_not_share_entries(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path)) as first:
        seed_session(first, 'root', 'cli')
        seed_messages(first, 'root', {'role': 'user', 'content': 'first'})
        display_rows(first, 'root')
        with open_persistence(profile_scope(home=tmp_path / 'other')) as second:
            seed_session(second, 'root', 'cli')
            seed_messages(second, 'root', {'role': 'user', 'content': 'second'})
            calls = _count_reads(second, monkeypatch)
            other = display_rows(second, 'root')
            assert calls
            assert _rows(other[1]) == [('user', 'second', False)]


def test_cache_is_lru_bounded(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        for i in range(session_local_recovery._DISPLAY_ROWS_CACHE_MAX + 4):
            sid = f's{i}'
            seed_session(store, sid, 'cli')
            seed_messages(store, sid, {'role': 'user', 'content': f'x{i}'})
            display_rows(store, sid)
        assert len(session_local_recovery._DISPLAY_ROWS_CACHE) <= session_local_recovery._DISPLAY_ROWS_CACHE_MAX


def test_concurrent_history_calls_are_safe(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'root', 'cli')
        seed_messages(store, 'root', {'role': 'user', 'content': 'one'})
        errors = []

        def hammer():
            try:
                for _ in range(5):
                    display_rows(store, 'root')
            except Exception as exc:  # health: allow BLE001 -- collect every worker failure
                errors.append(exc)

        threads = [threading.Thread(target=hammer) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors
