"""Writable-open contract: fts-align-word-source."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State


def test_fts_align_word_source(db: Connection, state: State, exercise: Callable[[], None], search) -> None:
    db.executescript("""
        DROP VIEW messages_fts_src;
        CREATE VIEW messages_fts_src AS SELECT * FROM messages;
        """)
    db.execute(
        "INSERT INTO messages(session_id,role,content,timestamp) VALUES('s','tool',?,0)",
        ("first " + "x" * 8192 + " tailtoken",),
    )
    db.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
    assert db.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'tailtoken'").fetchall() == [
        (1,)
    ]
    exercise()
    assert db.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'tailtoken'").fetchall() == []
    assert db.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'first'").fetchall() == [(1,)]
    assert db.execute("SELECT length(content) FROM messages_fts_src").fetchone() == (8192,)
