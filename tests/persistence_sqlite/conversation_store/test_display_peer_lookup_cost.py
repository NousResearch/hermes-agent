"""Hiding or deleting the first shown copy of a repeated message finds its successor through the identity index.

The ``messages`` triggers give every shown copy of a message the id of the first one. Left to itself SQLite
answers ``SELECT MIN(peer.id)`` through the session's own index and reads every row of the session, so the work
grew with the session, not with the copies. The guard counts SQLite VM steps, not seconds: a session 16 times
as long costs about the same. Real StoreHolder, real triggers.
"""
import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_message, append_messages_batch
from persistence.sqlite.conversation._store.sessions import create_session

COPY = {'role': 'assistant', 'content': 'same', 'timestamp': 100.0}


def _first_copy_removed(tmp_path, op, unrelated):
    """VM steps of removing the first shown copy beside *unrelated* rows; checks who takes its slot."""
    with StoreHolder(tmp_path / f'{op}-{unrelated}.db') as db:
        create_session(db, 'other', source='test')
        create_session(db, 'chat', source='test')
        # Lower ids than the copies, same identity: another session's copy, and a removed copy of this one.
        other = append_message(db, 'other', **COPY)
        removed = append_message(db, 'chat', **COPY)
        db._execute_write(lambda conn: conn.execute('UPDATE messages SET active = 0 WHERE id = ?', (removed,)))
        append_messages_batch(db, 'chat', [{'role': 'assistant', 'content': f'unrelated {i}', 'timestamp': 200.0 + i}
                                           for i in range(unrelated)])
        first, second, third = (append_message(db, 'chat', **COPY) for _ in range(3))
        assert max(other, removed) < first

        sql = {'hide': 'UPDATE messages SET active = 0 WHERE id = ?', 'delete': 'DELETE FROM messages WHERE id = ?'}[op]
        steps = [0]

        def tick():
            steps[0] += 1
            return 0

        def write(conn):
            conn.set_progress_handler(tick, 10)
            try:
                conn.execute(sql, (first,))
            finally:
                conn.set_progress_handler(None, 0)
        db._execute_write(write)
        orders = dict(db._conn.execute('SELECT id, display_order FROM messages WHERE id IN (?, ?, ?, ?)',
                                       (other, removed, second, third)))
        # The next copy takes the slot; a copy of another session and a removed copy of this one never do.
        assert orders == {other: other, removed: removed, second: second, third: second}
        return steps[0]


@pytest.mark.parametrize('op', ['hide', 'delete'])
def test_removing_the_first_shown_copy_does_not_walk_the_rows_before_it(tmp_path, op):
    small, large = _first_copy_removed(tmp_path, op, 100), _first_copy_removed(tmp_path, op, 1600)
    assert large < 2 * small, (small, large)
