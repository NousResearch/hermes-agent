"""rewind_to_message must not bind one placeholder per rewound row (#126759).

The old UPDATE ... WHERE id IN (<one placeholder per id>) exceeded SQLite's
SQLITE_MAX_VARIABLE_NUMBER ceiling on long transcripts, so /undo failed with
OperationalError before the rewind could persist. The fix deactivates via the
same range predicate the SELECT already uses.
"""

from __future__ import annotations

import sqlite3

import pytest

from persistence.sqlite.conversation._store.messages import append_message, rewind_to_message
from persistence.sqlite.conversation._store.sessions import create_session


@pytest.fixture()
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture()
def db(store):
    return store.holder()


def test_rewind_survives_transcript_longer_than_variable_ceiling(db):
    sid = "rewind-ceiling"
    create_session(db, sid, "test")
    # Rewind target is the FIRST user row: everything after it gets deactivated,
    # so the old per-id IN (...) bind needed one placeholder per row and raised
    # "too many SQL variables" once the suffix outgrew the ceiling.
    target_id = append_message(db, sid, "user", "rewind to me")
    bulk = 1_500
    rows = [(sid, "assistant", f"m{i}", 1_700_000_000.0 + i) for i in range(bulk)]
    db._execute_write(lambda conn: conn.executemany(
        "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)", rows))
    append_message(db, sid, "assistant", "tail")
    # Pin the legacy ceiling after seeding so the test cannot pass against the
    # old UPDATE on a SQLite build with a higher limit (same seam as
    # test_corrupt_row_robustness), which also keeps the fixture small.
    db._conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)

    result = rewind_to_message(db, sid, target_id)

    assert result["rewound_count"] == bulk + 2
    active = db._conn.execute(
        "SELECT COUNT(*) FROM messages WHERE session_id = ? AND active = 1",
        (sid,),
    ).fetchone()[0]
    assert active == 0
    assert result["new_head_id"] is None
