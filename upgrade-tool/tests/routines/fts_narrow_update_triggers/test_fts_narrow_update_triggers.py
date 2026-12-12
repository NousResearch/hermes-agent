"""Writable-open contract: fts-narrow-update-triggers."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State


def test_fts_narrow_update_triggers(
    db: Connection, state: State, exercise: Callable[[], None], search
) -> None:
    db.executescript(
        "drop trigger messages_fts_update;"
        "create trigger messages_fts_update after update on messages begin select 1;end;"
        "drop trigger messages_fts_trigram_update;"
        "create trigger messages_fts_trigram_update after update on messages begin select 1;end;"
    )
    db.execute("INSERT INTO messages(session_id,role,content,timestamp) VALUES('s','user','original',0)")
    exercise()
    db.execute("UPDATE messages SET content='replacement' WHERE id=1")
    for table in ("messages_fts", "messages_fts_trigram"):
        assert db.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH 'original'").fetchall() == []
        assert db.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH 'replacement'").fetchall() == [(1,)]
    assert (
        "AFTER UPDATE OF"
        in db.execute("select sql from sqlite_master where name='messages_fts_update'").fetchone()[0].upper()
    )
