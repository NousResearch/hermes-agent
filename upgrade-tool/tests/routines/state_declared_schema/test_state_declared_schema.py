"""Writable-open contract: state-declared-schema."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.state_declared_schema.since_0_23_1 import cache_miss


def test_state_declared_schema(db: Connection, state: State, exercise: Callable[[], None]) -> None:
    db.execute("create table messages(id integer primary key,session_id,role,tool_calls,timestamp)")
    exercise()
    assert db.execute("select message_uid,active from messages").fetchall() == []
    assert db.execute(
        "select count(*) from sqlite_master where name='messages_display_revision_update'"
    ).fetchone() == (1,)
    assert cache_miss(b"bad") and cache_miss(b"{}")
