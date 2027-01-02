"""Tests for the SQLite backend's get_messages_around (anchored-window primitive).

Used by session_search both for the discovery shape (FTS5 match as anchor)
and the scroll shape (user-supplied anchor). Returns a window of messages
around the anchor plus before/after counts so callers can detect session
boundaries.
"""
import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_message, get_messages_around
from persistence.sqlite.conversation._store.sessions import create_session


@pytest.fixture
def db(tmp_path):
    return StoreHolder(tmp_path / "state.db")


def _seed(db, sid="s1", n=10):
    """Create session with n alternating user/assistant messages, return ids ascending."""
    create_session(db, sid, source="cli")
    ids = []
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        # append_message returns the new id
        mid = append_message(db, sid, role=role, content=f"msg {i}")
        ids.append(mid)
    return ids


class TestBasicWindow:
    def test_returns_window_around_anchor(self, db):
        ids = _seed(db, n=10)
        anchor = ids[5]
        view = get_messages_around(db, "s1", anchor, window=2)
        # Expected: 2 before + anchor + 2 after = 5 messages
        msgs = view["window"]
        assert len(msgs) == 5
        assert [m["id"] for m in msgs] == [ids[3], ids[4], ids[5], ids[6], ids[7]]
        assert view["messages_before"] == 2
        assert view["messages_after"] == 2

    def test_window_zero_returns_only_anchor(self, db):
        ids = _seed(db, n=5)
        view = get_messages_around(db, "s1", ids[2], window=0)
        assert len(view["window"]) == 1
        assert view["window"][0]["id"] == ids[2]
        assert view["messages_before"] == 0
        assert view["messages_after"] == 0


class TestBoundaryDetection:
    """messages_before / messages_after tell the agent it's at start/end."""

    def test_at_session_start_messages_before_is_short(self, db):
        ids = _seed(db, n=10)
        # Anchor on first message; ask for window=5
        view = get_messages_around(db, "s1", ids[0], window=5)
        assert view["messages_before"] == 0  # nothing before the first msg
        assert view["messages_after"] == 5
        # window contains anchor + 5 after = 6 messages
        assert len(view["window"]) == 6


class TestContentHydration:
    def test_tool_calls_deserialized(self, db):
        create_session(db, "s1", source="cli")
        # Message with tool_calls (pass list — append_message JSON-encodes it)
        tc_payload = [{"id": "t1", "function": {"name": "x", "arguments": "{}"}}]
        append_message(db, "s1", role="assistant", content="", tool_calls=tc_payload)
        mid = append_message(db, "s1", role="tool", content="result", tool_name="x")

        view = get_messages_around(db, "s1", mid, window=2)
        # Find the assistant message with tool_calls
        asst = [m for m in view["window"] if m.get("role") == "assistant"]
        assert asst, "expected an assistant message"
        # tool_calls should be a list after hydration, not a string
        assert isinstance(asst[0].get("tool_calls"), list)


def test_hiding_undone_rows_on_an_older_store_reads_the_session_once(db):
    """A store opened read-only may lack the uid index, or the uid column itself. The per-row copy lookup then
    rescanned the session for every undone row (2,000 rows: half a second); without the column it could not run."""
    ids = _seed(db, n=800)
    db._execute_write(lambda conn: conn.execute("UPDATE messages SET active = 0 WHERE id > ?", (ids[2],)))
    db._execute_write(lambda conn: conn.execute("DROP INDEX idx_messages_session_any_uid"))
    steps = [0]
    db._conn.set_progress_handler(lambda: steps.__setitem__(0, steps[0] + 1), 100)
    try:
        view = get_messages_around(db, "s1", ids[1], window=5, exclude_rewound=True)
    finally:
        db._conn.set_progress_handler(None, 0)
    assert [m["id"] for m in view["window"]] == ids[:3]
    assert steps[0] < 2000  # one grouped pass is about 300; a rescan per undone row is over 20,000

    def drop_uids(conn):
        for kind, name in conn.execute("SELECT type, name FROM sqlite_master WHERE type IN ('trigger', 'index') "
                                       "AND tbl_name = 'messages' AND sql LIKE '%message_uid%'").fetchall():
            conn.execute(f'DROP {kind} "{name}"')
        conn.execute("ALTER TABLE messages DROP COLUMN message_uid")
    db._execute_write(drop_uids)
    assert [m["id"] for m in get_messages_around(db, "s1", ids[1], exclude_rewound=True)["window"]] == ids[:3]
