"""``/retry`` after a compaction shows the re-asked question once: the archived copy (in place) or the parent's
copy (rotation) of the exchange it replaced stays hidden in the full read and in every page. Real store, the
admission's own rewrite; copies are told apart by ``message_uid``, so an equal message elsewhere stays."""
import sys

import pytest

from persistence.authority.admissions import ActiveReplace
from persistence.conversation.messages import TranscriptView
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.authority._admission_owner import _retry_rewrite
from persistence.sqlite.conversation._store import removed_copies
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import (
    _display_rows_from_conn, append_message, append_messages_batch, archive_and_compact, get_active_message_ids,
    get_messages,
    get_messages_as_conversation, replace_messages,
)
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page
from persistence.sqlite.conversation._store.uid_projection import UID_INDEX

CALL = [{'id': 'c1', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}]
OLD = [('user', 'continue'), ('assistant', 'first'), ('user', 'look'), ('assistant', 'looking'), ('tool', 'output'),
       ('assistant', 'done')]
LAST = [('user', 'continue'), ('assistant', 'old answer')]  # the same words as the first question


def _message(role, content):
    return {'role': role, 'content': content, **({'tool_calls': CALL} if content == 'looking' else {}),
            **({'tool_call_id': 'c1', 'tool_name': 'terminal'} if role == 'tool' else {})}


def _shown(rows):
    return [(row['role'], row['content']) for row in rows if 'SUMMARY' not in str(row['content'])]


def _pages(db, sid):
    rows, cursor = [], None
    while True:
        page, more, cursor = get_messages_page(db, sid, view=TranscriptView.DISPLAY, limit=2, latest=True,
                                               include_ancestors=True, before_cursor=cursor)
        rows[:0] = page
        if not more:
            return _shown(rows)


def _full(db, sid):
    return _shown(get_messages_as_conversation(db, sid, include_ancestors=True, include_compacted=True))


@pytest.mark.parametrize('uid_index', [True, False])
@pytest.mark.parametrize('compaction', ['in_place', 'rotated', None])
def test_retry_does_not_revive_the_replaced_exchange(tmp_path, compaction, uid_index):
    with StoreHolder(tmp_path / 'state.db') as db:
        sid = 's'
        create_session(db, sid, source='test')
        append_messages_batch(db, sid, [_message(*row) for row in OLD + LAST])
        carried = get_messages_as_conversation(db, sid, include_row_ids=True)
        summary = {'role': 'user', 'content': '[CONTEXT SUMMARY] earlier work'}
        if compaction == 'in_place':
            archive_and_compact(db, sid, [summary, *carried[2:]], tail_count=len(carried) - 2)
        elif compaction == 'rotated':
            sid = 'child'
            publish_compression_child(db, parent_session_id='s', child_session_id=sid, source='test',
                                      messages=[summary, *carried[2:]], require_compression_lease=False)
        if not uid_index:
            db._execute_write(lambda conn: conn.execute(f'DROP INDEX {UID_INDEX}'))
        assert _full(db, sid) == _pages(db, sid) == OLD + LAST
        stored = {row['id'] for part in {'s', sid} for row in get_messages(db, part, include_inactive=True)}

        live = get_messages_as_conversation(db, sid, include_row_ids=True)
        rewrite = ActiveReplace(sid, tuple(live[:-2]), tuple(get_active_message_ids(db, sid)))
        db._execute_write(lambda conn: _retry_rewrite(db, conn, rewrite))
        assert _full(db, sid) == _pages(db, sid) == OLD
        append_message(db, sid, 'user', 'continue')
        append_message(db, sid, 'assistant', 'new answer')

        assert _full(db, sid) == _pages(db, sid) == [*OLD, ('user', 'continue'), ('assistant', 'new answer')]
        model = _shown(get_messages_as_conversation(db, sid))
        assert model == [*(OLD[2:] if compaction else OLD), ('user', 'continue'), ('assistant', 'new answer')]
        # Nothing stored is deleted: the replaced exchange is only marked removed, as /undo marks it.
        assert stored <= {row['id'] for part in {'s', sid} for row in get_messages(db, part, include_inactive=True)}


@pytest.mark.parametrize('uid_index', [True, False])
def test_removing_a_merged_question_takes_its_archived_parts_back(tmp_path, uid_index):
    """Two unanswered questions restored as one merged row: retrying it hides both archived originals, in the
    pages as in the full read, and an equal question with its own uid stays."""
    with StoreHolder(tmp_path / 'state.db') as db:
        create_session(db, 's', source='test')
        append_messages_batch(db, 's', [_message(*row) for row in [
            ('user', 'part two'), ('assistant', 'first'), ('user', 'part one'), ('user', 'part two'), ('assistant', 'old')]])
        merged = get_messages_as_conversation(db, 's', include_row_ids=True, repair_alternation=True)[2:]
        assert merged[0]['_absorbed_message_uids']
        archive_and_compact(db, 's', [{'role': 'user', 'content': '[CONTEXT SUMMARY] earlier work'}, *merged], tail_count=0)
        if not uid_index:
            db._execute_write(lambda conn: conn.execute(f'DROP INDEX {UID_INDEX}'))
        live = get_messages_as_conversation(db, 's', include_row_ids=True)
        rewrite = ActiveReplace('s', tuple(live[:-2]), tuple(get_active_message_ids(db, 's')))
        db._execute_write(lambda conn: _retry_rewrite(db, conn, rewrite))
        assert _full(db, 's') == _pages(db, 's') == [('user', 'part two'), ('assistant', 'first')]


def test_a_page_after_a_bulk_undo_does_not_rescan_the_session_per_hidden_row(tmp_path):
    """Four times the undone history costs about four times the work, not sixteen (SQLite steps, not a clock)."""
    def steps(turns):
        with StoreHolder(tmp_path / f'{turns}.db') as db:
            create_session(db, 's', source='test')
            append_messages_batch(db, 's', [_message(('user', 'assistant')[i % 2], f'm{i}') for i in range(turns * 2)])
            carried = get_messages_as_conversation(db, 's', include_row_ids=True)
            archive_and_compact(db, 's', [{'role': 'user', 'content': '[CONTEXT SUMMARY] earlier work'}, *carried], tail_count=0)
            rewrite = ActiveReplace('s', (), tuple(get_active_message_ids(db, 's')))
            db._execute_write(lambda conn: _retry_rewrite(db, conn, rewrite))
            count = [0]

            def tick():
                count[0] += 1

            with db._read_ctx() as conn:
                conn.set_progress_handler(tick, 100)
                try:
                    assert _shown(_display_rows_from_conn(conn, 's', limit=20, latest=True)) == []
                finally:
                    conn.set_progress_handler(None, 0)
            return count[0]
    assert steps(400) < 8 * steps(100)


@pytest.mark.parametrize('path', ['admission', 'rewrite'])
@pytest.mark.parametrize('copied', [False, True])
def test_retry_keeps_an_equal_question_asked_in_the_same_second(tmp_path, copied, path):
    """Two equal questions of one segment on one clock tick (coarse imported history) are two messages: taking the
    second back keeps the first. *copied*: the child holds the parent's rows under new uids, as rotations stored
    them before the uid was carried; the parent's copy of only the replaced exchange goes too."""
    with StoreHolder(tmp_path / 'state.db') as db:
        turns = [{'role': role, 'content': content, 'timestamp': 1780000000}
                 for role, content in [*OLD[:2], ('user', 'middle'), ('assistant', 'second'), *LAST]]
        before = [{'role': 'user', 'content': 'origin', 'timestamp': 1779999990}]
        create_session(db, 'parent', source='test')
        append_messages_batch(db, 'parent', [dict(row) for row in (before + turns if copied else before)])
        publish_compression_child(db, parent_session_id='parent', child_session_id='child', source='test',
                                  messages=[{'role': 'user', 'content': '[CONTEXT SUMMARY] earlier work'},
                                            {'role': 'assistant', 'content': '[CONTEXT SUMMARY] noted'}],
                                  require_compression_lease=False)
        append_messages_batch(db, 'child', [dict(row) for row in turns])
        kept = _shown(before + turns[:-2])
        assert _pages(db, 'child') == kept + LAST

        live, ids = get_messages_as_conversation(db, 'child', include_row_ids=True), get_active_message_ids(db, 'child')
        if path == 'admission':
            rewrite = ActiveReplace('child', tuple(live[:-2]), tuple(ids))
            db._execute_write(lambda conn: _retry_rewrite(db, conn, rewrite))
        else:
            replace_messages(db, 'child', live[:-2], archive_dropped=True)
        assert _full(db, 'child') == _pages(db, 'child') == kept
        append_messages_batch(db, 'child', [_message('user', 'continue'), _message('assistant', 'new answer')])
        assert _full(db, 'child') == _pages(db, 'child') == [*kept, ('user', 'continue'), ('assistant', 'new answer')]


def test_retry_keeps_a_new_equal_exchange_stored_before_the_carried_one(tmp_path):
    """The child's own exchange precedes the parent's carried one, equal and on the same clock tick: the carried
    uid keeps the parent's number, so taking it back hides both of its copies and never the child's own."""
    with StoreHolder(tmp_path / 'state.db') as db:
        exchange = [{'role': role, 'content': content, 'timestamp': 1780000000} for role, content in LAST]
        create_session(db, 'parent', source='test')
        append_messages_batch(db, 'parent', [{'role': 'user', 'content': 'origin', 'timestamp': 1779999990},
                                             *(dict(row) for row in exchange)])
        carried = get_messages_as_conversation(db, 'parent', include_row_ids=True)[1:]
        publish_compression_child(db, parent_session_id='parent', child_session_id='child', source='test',
                                  messages=[{'role': 'user', 'content': '[CONTEXT SUMMARY] earlier work'},
                                            {'role': 'assistant', 'content': '[CONTEXT SUMMARY] noted'},
                                            *(dict(row) for row in exchange), *carried],
                                  require_compression_lease=False)
        parent, child = ([row['message_uid'] for row in get_messages(db, sid)] for sid in ('parent', 'child'))
        assert child[-2:] == parent[-2:] and not set(child[-4:-2]) & set(parent)  # child-only first, then carried

        live = get_messages_as_conversation(db, 'child', include_row_ids=True)
        rewrite = ActiveReplace('child', tuple(live[:-2]), tuple(get_active_message_ids(db, 'child')))
        db._execute_write(lambda conn: _retry_rewrite(db, conn, rewrite))
        assert _full(db, 'child') == _pages(db, 'child') == [('user', 'origin'), *LAST]
        append_messages_batch(db, 'child', [_message('user', 'continue'), _message('assistant', 'new answer')])
        assert _full(db, 'child') == _pages(db, 'child') == [
            ('user', 'origin'), *LAST, ('user', 'continue'), ('assistant', 'new answer')]


def test_numbering_equal_messages_does_not_restart_for_each_one(tmp_path):
    """Four times the equal messages on one clock tick cost about four times the work, not sixteen (bytecode steps
    of the numbering, not a clock), whether one segment holds them or a child carries them."""
    def steps(count):
        with StoreHolder(tmp_path / f'{count}.db') as db:
            create_session(db, 'parent', source='test')
            append_messages_batch(db, 'parent', [
                {'role': role, 'content': content, 'timestamp': 1780000000} for _ in range(count) for role, content in LAST])
            carried = get_messages_as_conversation(db, 'parent', include_row_ids=True)
            publish_compression_child(db, parent_session_id='parent', child_session_id='child', source='test',
                                      messages=[{'role': 'user', 'content': '[CONTEXT SUMMARY] earlier work'},
                                                *carried[count:]], require_compression_lease=False)
            live = get_messages_as_conversation(db, 'child', include_row_ids=True)
            rewrite = ActiveReplace('child', tuple(live[:-2]), tuple(get_active_message_ids(db, 'child')))
            db._execute_write(lambda conn: _retry_rewrite(db, conn, rewrite))
            total = [0]

            def trace(frame, event, arg):
                if frame.f_code.co_filename != removed_copies.__file__:
                    return None
                frame.f_trace_opcodes = True
                total[0] += event == 'opcode'
                return trace

            previous = sys.gettrace()
            sys.settrace(trace)
            try:
                rows, *_ = get_messages_page(db, 'child', view=TranscriptView.DISPLAY, limit=4 * count, latest=True,
                                             include_ancestors=True)
            finally:
                sys.settrace(previous)
            assert _shown(rows) == LAST * (count - 1)
            return total[0]
    small = steps(40)
    assert 0 < steps(160) < 8 * small
