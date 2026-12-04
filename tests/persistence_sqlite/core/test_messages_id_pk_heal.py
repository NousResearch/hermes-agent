"""The rebuild that gives a keyless ``messages`` table its declared ``id`` key (#143402).

``SCHEMA_SQL`` declares ``id INTEGER PRIMARY KEY AUTOINCREMENT``, so the rowid alias assigns an id and
``_INSERT_MESSAGE_SQL`` leaves the column out. A table created before that declaration, or left by conversion
tooling, keeps a keyless ``id``: ``CREATE TABLE IF NOT EXISTS`` and ``ALTER TABLE ADD COLUMN`` never re-declare a
column, and SQLite cannot ALTER a primary key. Every row appended on such a store was therefore stored with a NULL
id, and every reader that names rows by id (``MessageId(int(row["id"]))`` on the transcript read, the coverage
matcher in a compaction commit) raised ``TypeError``. The search triggers index by ``new.id``: NULL is an
auto-assigned rowid on the inline layout (an orphan no delete matches, which a later id collides with) and no
index entry at all on the external-content layout.

``heal_messages_id_pk`` runs on every writable open like the other table-shape repairs, and rebuilds the table once.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3

import pytest

from persistence.sqlite import _schema
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema import messages_pk
from persistence.sqlite._schema.messages_pk import heal_messages_id_pk
from persistence.sqlite._schema_ddl import SCHEMA_SQL, SCHEMA_VERSION
from persistence.sqlite.conversation._store.messages import append_message, get_messages_as_conversation
from persistence.sqlite.conversation._store.search import search_messages
from storage_errors import is_sqlite_lock_error
from tests.persistence_sqlite.core import _keyless_messages as keyless

LOGGER = "hermes_state"
ID_LINES = {name: keyless.KEYLESS_ID_LINES[name] for name in ("bare", "integer", "text")}

# (id, role, content, timestamp): two rows an import wrote with an id that is the row's number, two appended the
# way every message is appended.
ROWS = (
    (1, "user", "named one", 1.0),
    (None, "assistant", "keyless one", 2.0),
    (3, "user", "named two", 3.0),
    (None, "assistant", "keyless two needle", 4.0),
)
# Every row keeps its number: a NULL id takes it, and the two an import named already carry theirs.
REBUILT = [(1, 1, "named one"), (2, 2, "keyless one"), (3, 3, "named two"), (4, 4, "keyless two needle")]
# Named ids far above the rows' numbers, as on a long-lived store. An inline index then gives each NULL id the
# next number after the highest one it holds, and keeps it when the row is deleted (the delete looks for old.id).
SPARSE_ROWS = ((1000, "user", "named one", 1.0), (None, "assistant", "keyless one", 2.0),
               (1002, "user", "named two", 3.0), (None, "assistant", "keyless two", 4.0))

# The table as the first session store declared it: nine columns, no key; the reconciler adds the rest on open.
OLD_TABLE = ("CREATE TABLE messages (id, session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT, "
             "tool_call_id TEXT, tool_calls TEXT, tool_name TEXT, timestamp REAL NOT NULL, token_count INTEGER)")
OLD_ROWS = ((None, "user", "early question", 1.0), (None, "assistant", "early answer", 2.0))


def _open(db_path, caplog) -> StoreHolder:
    with caplog.at_level(logging.INFO, logger=LOGGER):
        return StoreHolder(db_path)


def _rebuilt_warnings(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records
            if record.levelno == logging.WARNING and "PRIMARY KEY" in record.getMessage()]


def _table_identity(db_path):
    """The rebuilt table's identity as stored: its root page and DDL."""
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        return tuple(conn.execute(
            "SELECT rootpage, sql FROM sqlite_master WHERE type = 'table' AND name = 'messages'").fetchone())


class TestMessagesIdPkHeal:
    @pytest.mark.parametrize("layout", sorted(keyless.FTS_LAYOUTS))
    @pytest.mark.parametrize("id_line", ID_LINES.values(), ids=ID_LINES)
    def test_keyless_table_is_rebuilt_with_the_declared_key(self, tmp_path, caplog, id_line, layout):
        """``id`` becomes the rowid alias, every row keeps its number, and the table then has exactly the shape,
        indexes and triggers of one this code created."""
        db = _open(keyless.keyless_store(tmp_path / "rebuilt.db", id_line=id_line, layout=layout, rows=ROWS), caplog)
        created = StoreHolder(keyless.keyless_store(tmp_path / "created.db", id_line=keyless.KEYED_ID_LINE,
                                                   layout=layout))
        try:
            assert keyless.id_column(db._conn) == ("INTEGER", 1)
            assert keyless.table_shape(db._conn) == keyless.table_shape(created._conn)
            assert keyless.table_rows(db._conn) == REBUILT
            assert db._conn.execute("SELECT COUNT(*) FROM messages WHERE id IS NULL").fetchone()[0] == 0
            assert db._conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            # The copy runs in an FK-off window (the pragma is a no-op inside a transaction); the window is closed.
            assert db._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        finally:
            db.close()
            created.close()
        assert len(_rebuilt_warnings(caplog)) == 1
        assert "4 rows" in _rebuilt_warnings(caplog)[0]

    @pytest.mark.parametrize("layout, indexed", [
        ("legacy-inline", {1000, 1001, 1002, 1003, 1004}),  # each NULL id became the next rowid: three orphans
        ("external-content", {1000, 1002}),                 # a NULL id indexed nothing: two rows are missing
    ])
    def test_search_indexes_hold_exactly_the_rebuilt_rows(self, tmp_path, caplog, layout, indexed):
        """The sync triggers index by ``new.id``. On the inline layout a NULL id was an auto-assigned rowid that no
        delete ever matched (a later real id collides with it); on the external-content one the row was never
        indexed. Both indexes are regenerated from the rebuilt table and hold each row exactly once."""
        db_path = keyless.keyless_store(tmp_path / "state.db", layout=layout, rows=SPARSE_ROWS)
        with contextlib.closing(sqlite3.connect(db_path, isolation_level=None)) as raw:
            keyless.append_idless(raw, "user", "gone", 5.0)  # a keyless row the store has since deleted
            raw.execute("DELETE FROM messages WHERE rowid = 5")
            assert keyless.fts_rowids(raw, "messages_fts") == keyless.fts_rowids(raw, "messages_fts_trigram") == indexed

        db = _open(db_path, caplog)
        try:
            assert keyless.fts_rowids(db._conn, "messages_fts") == keyless.fts_rowids(
                db._conn, "messages_fts_trigram") == {2, 4, 1000, 1002}
        finally:
            db.close()

    @pytest.mark.parametrize("layout", sorted(keyless.FTS_LAYOUTS))
    def test_a_row_appended_afterwards_gets_an_id_and_is_searchable(self, tmp_path, caplog, layout):
        """The write the store makes on every turn: the row is named by its id and lands in both indexes, and the
        rows the keyless era left out of the index are found again."""
        db_path = keyless.keyless_store(tmp_path / "state.db", layout=layout, rows=ROWS)
        db = _open(db_path, caplog)
        try:
            row_id = append_message(db, session_id=keyless.SESSION, role="user", content="a later needle")
            assert tuple(db._conn.execute("SELECT id, rowid FROM messages WHERE rowid = ?", (row_id,)).fetchone()) \
                == (row_id, row_id)
            ids = {row[1] for row in REBUILT} | {row_id}
            assert keyless.fts_rowids(db._conn, "messages_fts") == ids
            assert keyless.fts_rowids(db._conn, "messages_fts_trigram") == ids
            assert {match["id"] for match in search_messages(db, "needle")} == {4, row_id}
            # The table itself now refuses what the keyless declaration minted on every append.
            with pytest.raises(sqlite3.IntegrityError):
                db._conn.execute("UPDATE messages SET id = NULL WHERE id = ?", (row_id,))
        finally:
            db.close()

    def test_a_stored_text_id_keeps_its_value(self, tmp_path, caplog):
        """What a JSONL-to-SQLite conversion left: text ids that are not the rows' numbers. The id is the identity
        the store addresses rows by, so it survives (as the integer it spells) and the rowid follows it."""
        db_path = keyless.keyless_store(
            tmp_path / "state.db", id_line=ID_LINES["text"],
            rows=((11022, "user", "hi", 2.0), (11023, "assistant", "hello", 3.0), (5078, "user", "older", 1.0),
                  (None, "user", "appended keyless", 4.0)))
        db = _open(db_path, caplog)
        try:
            assert keyless.table_rows(db._conn) == [
                (4, 4, "appended keyless"), (5078, 5078, "older"), (11022, 11022, "hi"), (11023, 11023, "hello")]
            assert keyless.fts_rowids(db._conn, "messages_fts") == keyless.fts_rowids(
                db._conn, "messages_fts_trigram") == {4, 5078, 11022, 11023}
            # AUTOINCREMENT continues above every stored id, so no later row takes a converted row's identity.
            assert append_message(db, session_id=keyless.SESSION, role="user", content="new") > 11023
        finally:
            db.close()

    def test_an_early_table_gains_the_declared_columns_and_the_key(self, tmp_path, caplog):
        """A table that predates most columns: the reconciler adds them and the rebuild keeps the stored DDL
        byte for byte apart from the ``id`` declaration."""
        db_path = keyless.keyless_store(tmp_path / "state.db", layout="legacy-inline", table_sql=OLD_TABLE,
                                        rows=OLD_ROWS)
        db = _open(db_path, caplog)
        try:
            assert keyless.id_column(db._conn) == ("INTEGER", 1)
            declared = _schema._parse_schema_columns(SCHEMA_SQL, db.db_path.parent)["messages"]
            live = {row[1]: row for row in db._conn.execute('PRAGMA table_info("messages")')}
            assert set(declared) <= set(live)
            assert keyless.table_rows(db._conn) == [(1, 1, "early question"), (2, 2, "early answer")]
            assert [m["content"] for m in get_messages_as_conversation(db, keyless.SESSION)] == [
                "early question", "early answer"]
            assert keyless.fts_rowids(db._conn, "messages_fts") == keyless.fts_rowids(
                db._conn, "messages_fts_trigram") == {1, 2}
        finally:
            db.close()

    def test_a_second_open_rebuilds_nothing(self, tmp_path, caplog):
        db_path = keyless.keyless_store(tmp_path / "state.db", rows=ROWS)
        _open(db_path, caplog).close()
        first = _table_identity(db_path)
        db = _open(db_path, caplog)
        try:
            assert _table_identity(db_path) == first
            assert heal_messages_id_pk(db, db._conn.cursor()) is False
        finally:
            db.close()
        assert len(_rebuilt_warnings(caplog)) == 1  # the first open's

    def test_the_open_that_lost_the_race_rebuilds_nothing(self, tmp_path, monkeypatch):
        """Two openers see the keyless table; the key is decided again under the write lock, where the second
        finds the first's table and leaves it alone."""
        db_path = keyless.keyless_store(tmp_path / "state.db", rows=ROWS)
        with monkeypatch.context() as first_opener:  # it has checked, and not yet taken the lock
            first_opener.setattr(_schema, "heal_messages_id_pk", lambda holder, cursor: False)
            db = StoreHolder(db_path)
        raced = {}

        class PeerTookTheLockFirst(sqlite3.Cursor):
            def execute(self, sql, *args):
                if sql == "BEGIN IMMEDIATE" and "peer" not in raced:
                    peer = StoreHolder(db_path)
                    try:
                        raced["peer"] = keyless.table_rows(peer._conn)
                    finally:
                        peer.close()
                return super().execute(sql, *args)

        try:
            assert heal_messages_id_pk(db, db._conn.cursor(PeerTookTheLockFirst)) is False
            assert raced["peer"] == keyless.table_rows(db._conn) == REBUILT
        finally:
            db.close()

    def test_a_store_another_writer_holds_raises_its_lock_error_and_keeps_the_table(self, tmp_path, monkeypatch):
        """The open's lock patience retries a busy store: the lock error must reach it, with the table and the
        connection's foreign-key enforcement as they were."""
        db_path = keyless.keyless_store(tmp_path / "state.db", rows=ROWS)
        with monkeypatch.context() as opener:
            opener.setattr(_schema, "heal_messages_id_pk", lambda holder, cursor: False)
            db = StoreHolder(db_path)
        try:
            writer = sqlite3.connect(db_path, isolation_level=None, timeout=0.05)
            writer.execute("BEGIN IMMEDIATE")
            try:
                with pytest.raises(sqlite3.OperationalError) as raised:
                    heal_messages_id_pk(db, db._conn.cursor())
                assert is_sqlite_lock_error(raised.value)
                assert keyless.id_column(db._conn)[1] == 0
                assert db._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
                assert not db._conn.in_transaction
            finally:
                writer.execute("ROLLBACK")
                writer.close()
            assert heal_messages_id_pk(db, db._conn.cursor()) is True
            assert keyless.table_rows(db._conn) == REBUILT
        finally:
            db.close()

    def test_an_index_this_runtime_cannot_serve_is_left_alone(self, tmp_path, monkeypatch):
        """A trigram table whose tokenizer this build lacks: the rebuild lands, that index is not regenerated and
        no trigger the runtime cannot run is re-created, so the open does not fail."""
        db_path = keyless.keyless_store(tmp_path / "state.db", rows=ROWS)
        with monkeypatch.context() as opener:
            opener.setattr(_schema, "heal_messages_id_pk", lambda holder, cursor: False)
            db = StoreHolder(db_path)
        monkeypatch.setattr(messages_pk, "_fts_table_probe",
                            lambda holder, cursor, table: None if table.endswith("_trigram") else True)

        class WithoutTrigramTokenizer(sqlite3.Cursor):
            def execute(self, sql, *args):
                if sql.startswith("CREATE TRIGGER messages_fts_trigram"):
                    raise sqlite3.OperationalError("no such tokenizer: trigram")
                return super().execute(sql, *args)

        try:
            assert heal_messages_id_pk(db, db._conn.cursor(WithoutTrigramTokenizer)) is True
            assert keyless.table_rows(db._conn) == REBUILT
            triggers = keyless.attached_objects(db._conn)
            assert "messages_fts_insert" in triggers and "messages_fts_trigram_insert" not in triggers
            assert keyless.fts_rowids(db._conn, "messages_fts") == {row[1] for row in REBUILT}
            assert db._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        finally:
            db.close()

    def test_the_rebuild_keeps_the_startup_watchdog_lease_alive_while_it_runs(self, tmp_path, monkeypatch):
        """A large store's rebuild outlasts any single lease, and a startup whose lease lapses is respawned (which
        would begin the rebuild again): the lease is renewed from inside the statements, and only while it runs."""
        leases = []
        monkeypatch.setattr(messages_pk, "_LEASE_EVERY_VM_STEPS", 1)
        monkeypatch.setattr(messages_pk, "report_startup_progress",
                            lambda seconds, phase="": leases.append((seconds, phase)))
        db = StoreHolder(keyless.keyless_store(tmp_path / "state.db", rows=ROWS))
        try:
            assert len(leases) > 1
            assert set(leases) == {(messages_pk._STARTUP_LEASE_S, "state_db_messages_id_pk")}
            renewed = len(leases)
            db._conn.execute("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 200000) "
                             "SELECT sum(x) FROM n").fetchone()
            assert len(leases) == renewed
        finally:
            db.close()

    def test_an_unfinished_uid_backfill_reaches_the_rows_the_rebuild_renumbered(self, tmp_path, caplog):
        """The ``message_uid`` backfill walks by rowid. Rows whose rowid follows a stored text id would fall
        behind a walk already past their old rowid, so the walk starts over."""
        db_path = keyless.keyless_store(tmp_path / "state.db", id_line=ID_LINES["text"], version=SCHEMA_VERSION)
        raw = sqlite3.connect(db_path)
        raw.executemany(
            "INSERT INTO messages (rowid, id, session_id, role, content, timestamp) VALUES (?, ?, ?, 'user', ?, ?)",
            [(1, "1", keyless.SESSION, "already minted", 1.0), (10, "3", keyless.SESSION, "never reached", 2.0)])
        raw.execute("UPDATE messages SET message_uid = ? WHERE rowid = 1", ("a" * 32,))
        raw.execute("INSERT INTO state_meta (key, value) VALUES ('message_uid_backfill_id', '5')")
        raw.commit()
        raw.close()

        db = _open(db_path, caplog)
        try:
            uids = [row[0] for row in db._conn.execute("SELECT message_uid FROM messages ORDER BY rowid")]
            assert uids[0] == "a" * 32 and uids[1] and uids[1] != uids[0]
            assert db.get_meta("message_uid_backfill") == "1"
        finally:
            db.close()

    def test_ids_that_are_not_numbers_leave_the_store_as_it_was(self, tmp_path, caplog):
        """A row the key cannot hold must not fail the open: the store opens on its keyless table, and says why."""
        db_path = keyless.keyless_store(
            tmp_path / "state.db", id_line=ID_LINES["text"],
            rows=(("not-a-number", "user", "unconvertible", 1.0), (None, "assistant", "keyless", 2.0)))
        db = _open(db_path, caplog)
        try:
            assert keyless.id_column(db._conn) == ("TEXT", 0)
            assert [(row[0], row[2]) for row in keyless.table_rows(db._conn)] == [(1, "unconvertible"), (2, "keyless")]
            assert db._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert db._conn.execute("SELECT name FROM sqlite_master WHERE name LIKE 'messages_new%'").fetchall() == []
        finally:
            db.close()
        warnings = [record.getMessage() for record in caplog.records
                    if record.levelno == logging.WARNING and "datatype mismatch" in record.getMessage()]
        assert len(warnings) == 1
