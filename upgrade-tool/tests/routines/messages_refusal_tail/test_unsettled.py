"""Resume real queues, and leave unreadable ones available for a later retry."""

import sqlite3

import pytest

from hermes_upgrade.passes.state_open_memory import State, put
from hermes_upgrade.routines.messages_refusal_tail import since_0_23_1 as repair


@pytest.mark.parametrize("bad_queue", ["not-json", "[null]", "{}"])
def test_invalid_queue(db: sqlite3.Connection, state: State, search, bad_queue: str) -> None:
    put(db, repair.QUEUE, bad_queue)
    put(db, repair.CURSOR, "previous")
    repair.run(db, state)
    state.ctx.owe.assert_called_once()
    assert dict(db.execute("select * from state_meta")) == {
        repair.QUEUE: bad_queue,
        repair.CURSOR: "previous",
    }


@pytest.mark.parametrize(
    ("head", "visible"), [("text", True), ("  ", False), ("[IMPORTANT: Background process abc", False)]
)
def test_queued_tail(db: sqlite3.Connection, state: State, search, head: str, visible: bool) -> None:
    put(db, repair.QUEUE, '["s","s"]')
    put(db, repair.SCANNED, "1")
    db.executemany(
        """insert into messages(session_id,role,content,timestamp,display_kind,display_metadata)
                      values('s',?,?,0,?,?)""",
        [
            ("user", head, None, '{"foo":1}'),
            ("assistant", "error", "failed_turn", '{"error_surface":{"code":"content_policy_blocked"}}'),
            ("user", "in flight", None, None),
        ],
    )
    repair.run(db, state)
    assert db.execute("select message_count,rewind_count from sessions").fetchall() == [(1, 1)]
    assert list(db.execute("select active,compacted from messages order by id")) == [
        (0, int(visible)),
        (0, 0),
        (1, 0),
    ]
    assert db.execute(
        "select json_extract(display_metadata,'$.foo') from messages where id=1"
    ).fetchone() == (1,)
    assert dict(db.execute("select * from state_meta")) == {repair.DONE: "1"}
