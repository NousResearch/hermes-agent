"""Legacy display links survive a rewind without walking the removed transcript (#173523)."""

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    append_message, append_messages_batch, archive_and_compact, rewind_to_message,
)
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.uid_carry import snapshot_display_links


def _snapshot_steps(db, expected):
    steps = 0

    def tick():
        nonlocal steps
        steps += 1
        return 0

    with db._read_ctx() as conn:
        snapshot_display_links(conn, "chat")  # Exclude cold reader and schema setup.
        conn.set_progress_handler(tick, 1)
        try:
            assert snapshot_display_links(conn, "chat") == expected
        finally:
            conn.set_progress_handler(None, 0)
    return steps


def test_snapshot_skips_rewound_rows_but_keeps_a_pre_uid_link(tmp_path):
    with StoreHolder(tmp_path / "state.db") as db:
        create_session(db, "chat", source="desktop")
        origin = append_message(db, "chat", "user", "keep me", timestamp=100.0)
        carry = {"role": "user", "content": "keep me", "timestamp": 100.0}
        archive_and_compact(db, "chat", [carry])
        expected = {carry["_row_id"]: (carry["message_uid"], [origin])}
        before = _snapshot_steps(db, expected)

        cut = append_message(db, "chat", "user", "undo this turn")
        append_messages_batch(db, "chat", [{"role": "assistant", "content": str(i)} for i in range(256)])
        rewind_to_message(db, "chat", cut)
        assert _snapshot_steps(db, expected) < 2 * before


def test_first_snapshot_does_not_walk_an_all_live_session(tmp_path):
    with StoreHolder(tmp_path / "state.db") as db:
        create_session(db, "chat", source="desktop")
        append_message(db, "chat", "user", "start")
        before = _snapshot_steps(db, {})
        append_messages_batch(db, "chat", [{"role": "assistant", "content": str(i)} for i in range(256)])
        assert _snapshot_steps(db, {}) < 2 * before
