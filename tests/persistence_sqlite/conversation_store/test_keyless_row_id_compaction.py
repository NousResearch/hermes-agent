"""The transcript read and the compaction commit on a store whose ``messages`` table had no key (#143402).

On a keyless table every appended row is stored with a NULL id, because ``_INSERT_MESSAGE_SQL`` binds none and only
the declared key's rowid alias assigns one. The read that runs before every in-place compaction named each row with
``MessageId(int(row["id"]))``, and the commit matched held rows by id, so one NULL id raised ``TypeError``: the
commit rolled back, the summary the provider had already paid for was discarded, the session stayed oversized and
the next turn re-ran the same failing commit.

The store now rebuilds such a table into its declared key on open, so these paths need no row-skipping guard: they
must do on a rebuilt store exactly what they do on a store this code created.
"""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    append_message,
    archive_and_compact,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session
from session_rules.turns import _DB_PERSISTED_MARKER
from tests.persistence_sqlite.conftest import profile_home, store_for
from tests.persistence_sqlite.core import _keyless_messages as keyless

SESSION = keyless.SESSION
SUMMARY = {"role": "user", "content": "summary of prior turns"}
MESSAGES = (("user", "msg 0"), ("assistant", "msg 1"), ("user", "msg 2"), ("assistant", "msg 3"))
# A store that carried a few real ids (an import) beside the rows appended without one.
KEYLESS_ROWS = tuple(
    (index + 1 if index < 2 else None, role, content, 10.0 + index)
    for index, (role, content) in enumerate(MESSAGES))

# The lanes the failure was reported on: a held row matched by content, a carried tail, named rows.
LANES = {
    "covered_commit": lambda db: archive_and_compact(
        db, SESSION, [SUMMARY], covered_ids=[],
        unresolved_held=[{"role": "user", "content": "msg 2", _DB_PERSISTED_MARKER: True}]),
    "carried_tail_commit": lambda db: archive_and_compact(
        db, SESSION, [SUMMARY], carried_messages=[{"role": "assistant", "content": "msg 3"}]),
    "named_rows_commit": lambda db: archive_and_compact(db, SESSION, [SUMMARY], covered_ids=[1, 2]),
}


def _store_this_code_created(path: Path) -> Path:
    db = StoreHolder(path)
    try:
        create_session(db, SESSION, "cli")
        for index, (role, content) in enumerate(MESSAGES):
            append_message(db, session_id=SESSION, role=role, content=content, timestamp=10.0 + index)
    finally:
        db.close()
    return path


def _transcript(db) -> list[tuple]:
    """``(id, role, content, active, compacted)`` of the session's rows, in id order."""
    return [tuple(row) for row in db._conn.execute(
        "SELECT id, role, content, active, compacted FROM messages WHERE session_id = ? ORDER BY id", (SESSION,))]


def _read_and_commit_outcomes(build, workdir: Path) -> dict:
    """On stores *build* makes: the transcript read, then each commit lane on a store of its own."""
    outcomes = {}
    db = StoreHolder(build(workdir / "read.db"))
    try:
        outcomes["read"] = [(m["role"], m["content"], m["_row_id"]) for m in
                            get_messages_as_conversation(db, SESSION, include_row_ids=True)]
    finally:
        db.close()
    for name, lane in LANES.items():
        db = StoreHolder(build(workdir / f"{name}.db"))
        try:
            outcomes[name] = (lane(db), _transcript(db))
        finally:
            db.close()
    return outcomes


class TestKeylessRowIdsOnTheCompactionPath:
    def test_the_fixture_appends_rows_without_an_id(self, tmp_path):
        """The shape under test exists only until the store opens on the table."""
        with contextlib.closing(sqlite3.connect(keyless.keyless_store(tmp_path / "state.db", rows=KEYLESS_ROWS))) as raw:
            assert keyless.id_column(raw)[1] == 0
            assert [(row[0], row[1]) for row in keyless.table_rows(raw)] == [(1, 1), (2, 2), (3, None), (4, None)]

    def test_the_repository_read_names_every_row(self, backend, scope_a):
        """The frame v0.23.6 reported: ``read_transcript`` names each row before every in-place compaction."""
        profile_home(scope_a.name)
        keyless.keyless_store(store_for(scope_a), rows=KEYLESS_ROWS)
        store = backend.open(scope_a)
        assert [(row.id, row.content) for row in store.messages.read_transcript(SESSION)] == [
            (index + 1, content) for index, (_role, content) in enumerate(MESSAGES)]

    def test_the_rebuilt_store_reads_and_compacts_like_a_store_this_code_created(self, tmp_path):
        """Every lane commits instead of raising, and lands what a healthy store lands."""
        rebuilt = _read_and_commit_outcomes(
            lambda path: keyless.keyless_store(path, rows=KEYLESS_ROWS), tmp_path)
        created = _read_and_commit_outcomes(_store_this_code_created, tmp_path / "control")

        assert rebuilt == created
        assert rebuilt["read"] == [(role, content, index + 1) for index, (role, content) in enumerate(MESSAGES)]
        for name in LANES:
            transcript = rebuilt[name][1]
            # The commit landed instead of rolling back: what was summarized is marked so, the summary it
            # wrote is the head of the live transcript, and no message left the store.
            assert any(row[4] for row in transcript)
            assert next(row[2] for row in transcript if row[3]) == SUMMARY["content"]
            assert {content for _role, content in MESSAGES} <= {row[2] for row in transcript}
