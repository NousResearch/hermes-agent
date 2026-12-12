"""Writable-open contract: state-declared-schema."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.state_declared_schema.since_0_23_1 import cache_miss


def test_state_declared_schema(db: Connection, state: State, exercise: Callable[[], None]) -> None:
    db.execute("create table messages(id integer primary key,session_id,role,tool_calls,timestamp)")
    exercise()
    db.execute("INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0)")
    db.execute("""INSERT INTO messages(id,session_id,role,timestamp,display_identity)
                  VALUES(1,'s','user',0,'initial')""")
    db.execute("UPDATE messages SET display_kind='content_refused' WHERE id=1")
    assert db.execute("SELECT active,display_identity,length(message_uid) FROM messages").fetchall() == [
        (1, None, 32),
    ]
    assert cache_miss(b"bad") and cache_miss(b"{}")
