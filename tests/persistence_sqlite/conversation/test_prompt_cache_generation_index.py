"""The prompt-cache generation count is served by a covering index, also on a state.db created before the index.

Regression for #163987: ``prompt_cache_generation`` counts archived rows with
``SELECT COUNT(*) FROM messages WHERE session_id = ? AND active = 0 AND compacted = 1``;
without an index covering ``compacted`` SQLite seeks through
``idx_messages_session_active`` and fetches every inactive row from the table.
"""

import sqlite3
from contextlib import closing

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.usage import (
    _ARCHIVED_ROWS_SQL,
    prompt_cache_generation,
)


def test_archived_rows_count_is_covered_on_new_and_upgraded_stores(tmp_path):
    path = tmp_path / "state.db"
    with closing(StoreHolder(path)) as holder:
        create_session(holder, "s1", "cli")
    raw = sqlite3.connect(path)
    raw.execute("DROP INDEX IF EXISTS idx_messages_session_archived")  # an older store
    raw.commit()
    raw.close()
    with closing(
        StoreHolder(path)
    ):  # reopening migrates it; doing it twice must be a no-op
        pass
    with closing(StoreHolder(path)) as holder:

        def _insert(conn, role, active, compacted):
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, active, compacted)"
                " VALUES (?, ?, ?, 1700000000, ?, ?)",
                ("s1", role, "x" * 100, active, compacted),
            )

        holder._execute_write(
            lambda conn: (
                _insert(conn, "tool", 0, 1),
                _insert(conn, "assistant", 0, 1),
                _insert(conn, "user", 0, 1),
                _insert(conn, "user", 1, 0),  # live row: not archived
                _insert(
                    conn, "tool", 0, 0
                ),  # inactive but never compacted: not archived
            )
        )
        assert prompt_cache_generation(holder, "s1") == 3
        with holder._read_ctx() as conn:
            plan = " ".join(
                str(r[-1])
                for r in conn.execute(
                    "EXPLAIN QUERY PLAN " + _ARCHIVED_ROWS_SQL, ("s1",)
                )
            )
        assert "USING COVERING INDEX idx_messages_session_archived" in plan, plan


def test_upgrading_an_analyzed_store_keeps_live_row_lookups_on_their_index(tmp_path):
    path = tmp_path / "state.db"
    with closing(StoreHolder(path)) as holder:
        create_session(holder, "s1", "cli")
    with closing(sqlite3.connect(path)) as raw:
        raw.executemany(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES ('s1', 'assistant', 'x', ?)",
            [(n,) for n in range(200)],
        )
        raw.execute(
            "DROP INDEX IF EXISTS idx_messages_session_archived"
        )  # an older store
        raw.execute("ANALYZE")  # planner stats that predate the new index
        raw.commit()
    with closing(StoreHolder(path)) as holder, holder._read_ctx() as conn:
        plan = " ".join(
            str(r[-1])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT MAX(timestamp) FROM messages"
                " WHERE session_id = ? AND role = 'assistant' AND active = 1",
                ("s1",),
            )
        )
    assert "idx_messages_session_active " in plan, plan
