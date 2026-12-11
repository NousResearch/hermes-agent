"""Writable-open contract: fts-reconcile-search-schema."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State


def test_fts_reconcile_search_schema(
    db: Connection, state: State, exercise: Callable[[], None], search
) -> None:
    db.execute("insert into state_meta values('fts_stale','1')")
    db.execute("insert into messages(session_id,role,content,timestamp) values('s','user','example',0)")
    exercise()
    for table in ("messages_fts", "messages_fts_trigram"):
        assert db.execute(f"select rowid from {table} where {table} match 'example'").fetchall() == [(1,)]
