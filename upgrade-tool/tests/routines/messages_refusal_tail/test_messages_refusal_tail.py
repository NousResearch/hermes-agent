"""Writable-open contract: messages-refusal-tail."""

from collections.abc import Callable
from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State


def test_messages_refusal_tail(db: Connection, state: State, exercise: Callable[[], None], search) -> None:
    db.executemany(
        "insert into sessions(id,source,started_at) values(?,'cli',0)", [(str(i),) for i in range(260)]
    )
    db.executescript("""
    insert into messages(session_id,role,content,timestamp,display_kind,display_metadata) values
    ('s','user','hello',0,null,null),
    ('s','assistant','error',1,'failed_turn','{"error_surface":{"code":"content_policy_blocked"}}'),
    ('0','user','hello',0,null,null),
    ('0','assistant','error',1,'failed_turn','{"error_surface":{"code":"timeout"}}');""")
    exercise()
    assert list(db.execute("select active,compacted,display_kind from messages order by id")) == [
        (0, 1, "content_refused"),
        (0, 0, "failed_turn"),
        (1, 0, None),
        (1, 0, "failed_turn"),
    ]
    assert dict(db.execute("select * from state_meta")) == {"legacy_refusal_repair": "1"}
