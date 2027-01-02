"""``integrity_findings`` lists every problem the check finds, and ``rebuild_fts_indexes`` rebuilds damaged search
indexes from the messages through the storage optimizer, a short transaction at a time, on both layouts: the older
one, where each index keeps its own copy of the text (moved to the current layout on the way), and the current
external-content one. Each store is built here and damaged on purpose."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import persistence.sqlite._holder as holder_module
import persistence.sqlite._registry as registry
import persistence.sqlite._schema as schema
import persistence.sqlite.admin._maintenance as maintenance
from persistence import StoreContention, StoreReplaced
from persistence.core.errors import PersistenceError
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema import _FTS_TRIGGERS, _FTS_TRIGRAM_TRIGGERS
from persistence.sqlite._schema_ddl import FTS_TRIGRAM_SQL, LEGACY_FTS_SQL, LEGACY_FTS_TRIGRAM_SQL, SCHEMA_VERSION
from persistence.sqlite.admin import SQLiteStoreAdmin
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session

LEGACY_FINDING = "malformed inverted index for FTS5 table main.messages_fts_trigram"

# PRAGMA integrity_check reports FTS5 index damage from SQLite 3.44.
pytestmark = pytest.mark.skipif(sqlite3.sqlite_version_info < (3, 44), reason="SQLite before 3.44 skips FTS5 checks")


@contextmanager
def connect(path: Path):
    """A raw connection that commits on success and is always closed."""
    conn = sqlite3.connect(path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _store(path: Path, rows: int = 30) -> Path:
    holder = StoreHolder(db_path=path)
    if not holder._trigram_available:
        holder.close()
        pytest.skip("SQLite FTS5 trigram tokenizer unavailable")
    try:
        create_session(holder, session_id="s1", source="cli")
        for i in range(rows):
            append_message(holder, "s1", role="user", content=f"note {i} about the zebra deploy")
    finally:
        holder.close()
    return path


def legacy_store(path: Path, rows: int = 30) -> Path:
    """The older layout the July stores still carry: each index keeps its own copy of the text."""
    _store(path, rows)
    with connect(path) as conn:
        conn.executescript("".join(f"DROP TRIGGER IF EXISTS {name};" for name in _FTS_TRIGGERS)
                           + "DROP TABLE messages_fts; DROP TABLE messages_fts_trigram;"
                           + "DROP VIEW IF EXISTS messages_fts_src; DROP VIEW IF EXISTS messages_fts_trigram_src;")
        conn.executescript(LEGACY_FTS_SQL + LEGACY_FTS_TRIGRAM_SQL)
        for table in ("messages_fts", "messages_fts_trigram"):
            conn.execute(f"INSERT INTO {table}(rowid, content) SELECT id, content FROM messages")
    return path


def damage_legacy_trigram(path: Path) -> None:
    """Change one message and the trigram index's own copy of it, but not the index: the copy still agrees with
    the message, and the index no longer matches either, as on the July stores."""
    with connect(path) as conn:
        conn.executescript("".join(f"DROP TRIGGER IF EXISTS {name};" for name in _FTS_TRIGGERS))
        conn.execute("UPDATE messages SET content = 'text the index never saw' WHERE id = (SELECT min(id) FROM messages)")
        conn.execute("UPDATE messages_fts_trigram_content SET c0 = 'text the index never saw' "
                     "WHERE id = (SELECT min(id) FROM messages_fts_trigram_content)")
        conn.executescript(LEGACY_FTS_SQL + LEGACY_FTS_TRIGRAM_SQL)


def damage_index_blob(path: Path, table: str = "messages_fts_trigram") -> None:
    """Zero one leaf blob of the index itself."""
    with connect(path) as conn:
        conn.execute(f"UPDATE {table}_data SET block = zeroblob(length(block)) "
                     f"WHERE id = (SELECT min(id) FROM {table}_data WHERE id > 10)")


def quick_check(path: Path) -> list[str]:
    with connect(path) as conn:
        return [row[0] for row in conn.execute("PRAGMA quick_check")]


def table_sql(path: Path, name: str) -> str:
    with connect(path) as conn:
        return conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (name,)).fetchone()[0]


@pytest.fixture(autouse=True)
def _no_other_holders(monkeypatch):
    """Nothing else holds these temporary stores; the real scan would walk this host's processes."""
    monkeypatch.setattr(holder_module, "_foreign_state_db_holders", lambda path: [])
    # The rebuild always paces its chunks inside a gateway; the pauses only slow these small stores down.
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_FTS_REBUILD_MIN_PAUSE", 0.0)
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_FTS_REBUILD_DUTY_FACTOR", 0.0)


def hits(path: Path, word: str) -> tuple[int, int]:
    """Messages the trigram index finds for *word*, and messages that contain it."""
    with connect(path) as conn:
        return (conn.execute("SELECT count(*) FROM messages_fts_trigram WHERE messages_fts_trigram MATCH ?",
                             (word,)).fetchone()[0],
                conn.execute("SELECT count(*) FROM messages WHERE content LIKE ?", (f"%{word}%",)).fetchone()[0])


def leftovers(path: Path) -> list[str]:
    """Trash tables and backfill markers a finished rebuild must not leave behind."""
    with connect(path) as conn:
        trash = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE name LIKE 'fts_v22_trash_%'")]
        marks = [r[0] for r in conn.execute("SELECT key FROM state_meta WHERE key IN "
                                            "('fts_rebuild_high_water', 'fts_rebuild_progress', 'fts_self_repair')")]
    return trash + marks


def test_findings_list_every_damaged_index_and_the_check_still_answers_with_the_first(tmp_path):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    damage_index_blob(path, "messages_fts")
    admin = SQLiteStoreAdmin(path)

    findings = admin.integrity_findings()

    assert len(findings) == 2 and LEGACY_FINDING in findings
    assert admin.integrity_check() == findings[0]
    assert SQLiteStoreAdmin(tmp_path / "missing.db").integrity_findings() == ("absent",)


def test_an_older_layout_index_is_rebuilt_from_the_messages_in_the_current_layout(tmp_path):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    assert quick_check(path) == [LEGACY_FINDING]

    result = SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes()

    assert result["ok"] is True
    assert quick_check(path) == ["ok"]
    assert "content='messages_fts_trigram_src'" in table_sql(path, "messages_fts_trigram")
    assert hits(path, "zebra") == (29, 29)
    assert leftovers(path) == []
    assert SQLiteStoreAdmin(path).fts_rebuild_interrupted() is False


def test_a_current_layout_index_is_emptied_and_refilled(tmp_path):
    path = _store(tmp_path / "state.db")
    damage_index_blob(path)
    assert quick_check(path)[0].startswith("fts5: corruption found reading blob")

    assert SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes()["ok"] is True

    assert quick_check(path) == ["ok"]
    assert hits(path, "zebra") == (30, 30)
    assert leftovers(path) == []


def test_writes_during_the_rebuild_are_indexed(tmp_path, monkeypatch):
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_FTS_REBUILD_CHUNK_ROWS", 5)
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_next_chunk_rows", lambda self, rows, cost, target: 5)
    path = legacy_store(tmp_path / "state.db", rows=60)
    damage_legacy_trigram(path)
    step = maintenance._FtsStorageOptimizer.fts_rebuild_step
    writes = iter([
        "INSERT INTO messages (session_id, role, content, timestamp) VALUES ('s1', 'user', 'late zebra note', 100)",
        "UPDATE messages SET content = 'quokka instead' WHERE id = (SELECT max(id) - 3 FROM messages WHERE id < 60)",
        "DELETE FROM messages WHERE id = (SELECT max(id) - 1 FROM messages WHERE id < 60)",
    ])

    def step_then_write(self, progress=None):
        more = step(self, progress)
        if (sql := next(writes, None)) is not None:
            with connect(path) as conn:  # another connection, as the dashboard would write
                conn.execute(sql)
        return more

    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "fts_rebuild_step", step_then_write)

    assert SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes()["ok"] is True

    assert quick_check(path) == ["ok"]
    assert hits(path, "zebra") == (58, 58)
    assert hits(path, "quokka") == (1, 1)
    assert leftovers(path) == []


def test_a_rebuild_cut_off_halfway_leaves_a_usable_store_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_FTS_REBUILD_CHUNK_ROWS", 5)
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_next_chunk_rows", lambda self, rows, cost, target: 5)
    path = legacy_store(tmp_path / "state.db", rows=60)
    damage_legacy_trigram(path)
    step = maintenance._FtsStorageOptimizer.fts_rebuild_step
    calls = iter(range(10**6))

    def dies_after_two_chunks(self, progress=None):
        if next(calls) == 2:
            raise RuntimeError("process killed")
        return step(self, progress)

    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "fts_rebuild_step", dies_after_two_chunks)
    with pytest.raises(RuntimeError):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes()

    assert quick_check(path) == ["ok"]
    assert SQLiteStoreAdmin(path).fts_rebuild_interrupted() is True
    holder = StoreHolder(db_path=path)
    try:
        append_message(holder, "s1", role="user", content="written mid rebuild, zebra")
    finally:
        holder.close()

    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "fts_rebuild_step", step)
    assert SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes(restart=False)["ok"] is True

    assert quick_check(path) == ["ok"]
    assert hits(path, "zebra") == (60, 60)
    assert leftovers(path) == []
    assert SQLiteStoreAdmin(path).fts_rebuild_interrupted() is False


def test_fresh_damage_in_the_part_an_interrupted_rebuild_filled_starts_it_over(tmp_path, monkeypatch):
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_FTS_REBUILD_CHUNK_ROWS", 20)
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_next_chunk_rows", lambda self, rows, cost, target: 20)
    path = legacy_store(tmp_path / "state.db", rows=60)
    damage_legacy_trigram(path)
    step = maintenance._FtsStorageOptimizer.fts_rebuild_step
    calls = iter(range(10**6))

    def dies_after_two_chunks(self, progress=None):
        if next(calls) == 2:
            raise RuntimeError("process killed")
        return step(self, progress)

    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "fts_rebuild_step", dies_after_two_chunks)
    with pytest.raises(RuntimeError):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes()
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "fts_rebuild_step", step)
    damage_index_blob(path)  # the part already filled
    assert quick_check(path)[0].startswith("fts5: corruption found reading blob")

    assert SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes(restart=True)["ok"] is True

    assert quick_check(path) == ["ok"]
    assert hits(path, "zebra") == (59, 59)
    assert leftovers(path) == []


def test_a_file_that_is_not_a_store_raises_the_store_error(tmp_path):
    path = tmp_path / "state.db"
    path.write_bytes(b"not a database" * 512)

    with pytest.raises(PersistenceError) as raised:
        SQLiteStoreAdmin(path).fts_rebuild_interrupted()
    assert not isinstance(raised.value, sqlite3.Error)


def test_a_connection_open_across_the_rebuild_searches_and_writes_after_it(tmp_path):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    other = sqlite3.connect(path, isolation_level=None)
    match = "SELECT count(*) FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'zebra'"
    try:
        assert other.execute(match).fetchone()[0] == 30  # the damaged index still has the changed row

        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes()

        assert other.execute(match).fetchone()[0] == 29  # the rebuilt index agrees with the messages again
        other.execute("INSERT INTO messages (session_id, role, content, timestamp) "
                      "VALUES ('s1', 'user', 'one more zebra', 99)")
        assert other.execute(match).fetchone()[0] == 30
    finally:
        other.close()
    assert quick_check(path) == ["ok"]


@pytest.mark.parametrize("repair", [True, False])
def test_only_the_search_indexes_own_tables_are_moved_aside(tmp_path, repair):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    with connect(path) as conn:
        conn.execute("CREATE TABLE messages_fts_backup (note TEXT)")
        conn.execute("INSERT INTO messages_fts_backup VALUES ('kept')")
        conn.execute("CREATE TABLE fts_v22_trash_notes (note TEXT)")
        conn.execute("INSERT INTO fts_v22_trash_notes VALUES ('kept')")

    admin = SQLiteStoreAdmin(path, read_only=False)
    result = admin.rebuild_fts_indexes() if repair else admin.optimize_fts_storage(vacuum=False)
    assert result["ok"] is True

    with connect(path) as conn:
        assert conn.execute("SELECT note FROM messages_fts_backup").fetchall() == [("kept",)]
        assert conn.execute("SELECT note FROM fts_v22_trash_notes").fetchall() == [("kept",)]
        assert not maintenance._has_fts_trash(None, conn)
    assert quick_check(path) == ["ok"]


def test_repair_rolls_back_the_demotion_if_the_new_index_cannot_be_created(tmp_path, monkeypatch):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    original = table_sql(path, "messages_fts")
    monkeypatch.setattr(maintenance, "FTS_TRIGRAM_SQL", "CREATE TABLE broken(;")

    with pytest.raises(PersistenceError):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes()

    assert table_sql(path, "messages_fts") == original
    assert hits(path, "zebra") == (30, 29)
    assert leftovers(path) == []


def _stale_store(path):
    legacy_store(path)
    damage_legacy_trigram(path)
    with connect(path) as conn:
        conn.execute("INSERT INTO state_meta (key, value) VALUES ('fts_stale', '1')")
    return path


@pytest.mark.parametrize("replaced", [False, True])
def test_cold_repair_refuses_a_pending_recovery_or_a_replacement_before_init(tmp_path, replaced):
    path = _stale_store(tmp_path / "state.db")
    checked = path.stat()
    if replaced:
        _stale_store(tmp_path / "replacement.db").replace(path)
    before = path.read_bytes()

    with pytest.raises(StoreReplaced if replaced else StoreContention):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes(expected_identity=(checked.st_dev, checked.st_ino))

    assert path.read_bytes() == before
    assert hits(path, "zebra") == (30, 29)
    assert quick_check(path) == [LEGACY_FINDING]
    with connect(path) as conn:
        assert conn.execute("SELECT value FROM state_meta WHERE key = 'fts_stale'").fetchone() == ("1",)


def test_a_missing_store_is_never_created_by_a_repair(tmp_path):
    path = tmp_path / "state.db"
    with pytest.raises(StoreReplaced):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes(expected_identity=(1, 1))
    assert not path.exists()


def test_replacement_during_cold_open_is_untouched(tmp_path, monkeypatch):
    path = legacy_store(tmp_path / "state.db")
    checked = path.stat()
    replacement = _stale_store(tmp_path / "new.db")
    before = replacement.read_bytes()
    open_db = holder_module._connect_tracked_db

    def swap_and_open(*args, **kwargs):
        replacement.replace(path)
        return open_db(*args, **kwargs)

    monkeypatch.setattr(holder_module, "_connect_tracked_db", swap_and_open)
    with pytest.raises(StoreReplaced):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes(expected_identity=(checked.st_dev, checked.st_ino))
    assert path.read_bytes() == before


def test_late_replacement_is_never_published_under_the_new_identity(tmp_path, monkeypatch):
    path = legacy_store(tmp_path / "state.db")
    other = legacy_store(tmp_path / "other.db", rows=60)
    checked = path.stat()
    original = StoreHolder._record_db_file_identity

    def replace_before_stamp(holder):
        other.replace(path)
        original(holder)

    with monkeypatch.context() as scoped:
        scoped.setattr(StoreHolder, "_record_db_file_identity", replace_before_stamp)
        with pytest.raises(StoreReplaced):
            stale = registry.acquire(path, fts_repair_identity=(checked.st_dev, checked.st_ino))
            registry.release_or_close(stale)
    fresh = registry.acquire(path)
    try:
        assert fresh._conn.execute("SELECT count(*) FROM messages").fetchone()[0] == 60
    finally:
        registry.release_or_close(fresh)


def test_pending_recovery_after_cold_admission_is_not_consumed(tmp_path, monkeypatch):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    init = holder_module._init_schema

    def detach_and_init(holder, **kwargs):
        with connect(path) as conn:
            conn.execute("INSERT INTO state_meta (key, value) VALUES ('fts_stale', '1')")
        return init(holder, **kwargs)

    monkeypatch.setattr(holder_module, "_init_schema", detach_and_init)
    with pytest.raises(StoreContention):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes()
    assert quick_check(path) == [LEGACY_FINDING]
    assert hits(path, "zebra") == (30, 29)


def test_peer_detach_during_v29_upgrade_leaves_trigram_and_version_untouched(tmp_path, monkeypatch):
    path = _store(tmp_path / "state.db")
    damage_index_blob(path)
    before = quick_check(path)
    assert before != ["ok"]
    with connect(path) as conn:
        conn.execute("UPDATE schema_version SET version = 29")
    advance = schema._advance_message_uid_backfill

    def detach_after_backfill(holder, cursor):
        advance(holder, cursor)
        with connect(path) as peer:
            peer.execute("INSERT INTO state_meta (key, value) VALUES ('fts_stale', '1')")
            schema._drop_fts_triggers(peer.cursor())

    monkeypatch.setattr(schema, "_advance_message_uid_backfill", detach_after_backfill)
    with pytest.raises(StoreContention):
        SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes()
    with connect(path) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (29,)
        assert not conn.execute("SELECT 1 FROM sqlite_master WHERE type='trigger' AND name GLOB 'messages_fts*'").fetchone()
    assert quick_check(path) == before


def _v35_store_with_kanban_in_trigram(path: Path) -> Path:
    """A v35 store: a Kanban worker message is still trigram-indexed under the pre-fix view and
    triggers (source filter without ``kanban``), the state a store repaired before its first normal
    open carries."""
    _store(path)
    holder = StoreHolder(db_path=path)
    try:
        create_session(holder, session_id="kanban", source="kanban")
        append_message(holder, "kanban", role="assistant", content="note about the zebra worker report")
    finally:
        holder.close()
    with connect(path) as conn:
        for name in _FTS_TRIGRAM_TRIGGERS:
            conn.execute(f"DROP TRIGGER IF EXISTS {name}")
        conn.execute("DROP VIEW IF EXISTS messages_fts_trigram_src")
        conn.executescript(FTS_TRIGRAM_SQL.replace(", 'kanban'", ""))
        conn.execute("INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('rebuild')")
        conn.execute("UPDATE schema_version SET version = 35")
    return path


def test_v35_cold_repair_advances_the_version_and_the_next_open_does_not_rebuild_again(tmp_path, monkeypatch):
    path = _v35_store_with_kanban_in_trigram(tmp_path / "state.db")
    assert hits(path, "zebra") == (31, 31)  # pre-fix: the worker row is in the trigram index
    damage_index_blob(path)
    assert quick_check(path) != ["ok"]
    versions_during_backfill = []

    def during_repair(info):
        if not versions_during_backfill and info["phase"] == "backfill":
            with connect(path) as conn:
                versions_during_backfill.append(conn.execute("SELECT version FROM schema_version").fetchone()[0])

    assert SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes(progress_cb=during_repair)["ok"]
    # The version moves in the same transaction as the current view and its backfill claim, so no
    # normal open can find the upgraded view behind an older version and rebuild a second time.
    assert versions_during_backfill == [SCHEMA_VERSION]

    with connect(path) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (SCHEMA_VERSION,)
        assert conn.execute("SELECT count(*) FROM messages_fts WHERE messages_fts MATCH 'zebra'").fetchone() == (31,)
        conn.execute("INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('integrity-check')")
    assert hits(path, "zebra") == (30, 31)  # the worker row left the trigram index; the word index kept it
    assert leftovers(path) == []

    rebuilds = []
    migrate = schema._migrate_trigram_cron_exclusion

    def record_rebuild(holder, cursor):
        rebuilds.append(holder.db_path)
        return migrate(holder, cursor)

    monkeypatch.setattr(schema, "_migrate_trigram_cron_exclusion", record_rebuild)
    reopened = StoreHolder(db_path=path)
    try:
        assert rebuilds == []
        with connect(path) as conn:
            assert conn.execute("SELECT version FROM schema_version").fetchone() == (SCHEMA_VERSION,)
        assert hits(path, "zebra") == (30, 31)
    finally:
        reopened.close()


def test_an_old_optimizer_cannot_finish_a_new_rebuild(tmp_path, monkeypatch):
    path = legacy_store(tmp_path / "state.db", rows=1800)
    admin = SQLiteStoreAdmin(path, read_only=False)
    optimizer = maintenance._FtsStorageOptimizer
    finish = optimizer._fts_rebuild_finish
    attempted = []

    def before_finish(self):
        # A stale finish would clear the new markers after indexing only the last 1000 messages.
        monkeypatch.setattr(optimizer, "_fts_rebuild_finish", finish)
        damage_index_blob(path)
        with pytest.raises(StoreContention):
            worker.submit(admin.rebuild_fts_indexes).result(timeout=10)
        attempted.append("repair")
        finish(self)

    def during_repair(info):
        if info["phase"] == "backfill" and info["indexed"] == 0:
            result = worker.submit(admin.optimize_fts_storage, vacuum=False).result(timeout=10)
            assert not result["ok"]
            attempted.append("optimize")

    with ThreadPoolExecutor(max_workers=1) as worker:
        monkeypatch.setattr(optimizer, "_fts_rebuild_finish", before_finish)
        assert admin.optimize_fts_storage(vacuum=False)["ok"]
        assert admin.rebuild_fts_indexes(progress_cb=during_repair)["ok"]

    assert attempted == ["repair", "optimize"]
    with connect(path) as conn:
        expected = conn.execute("SELECT id FROM messages WHERE content LIKE '%zebra%' ORDER BY id").fetchall()
        assert len(expected) == 1800
        for table in ("messages_fts", "messages_fts_trigram"):
            found = conn.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH 'zebra' ORDER BY rowid").fetchall()
            assert found == expected
    assert leftovers(path) == []


def test_a_resume_with_nothing_left_only_clears_the_mark(tmp_path):
    path = _store(tmp_path / "state.db")
    with connect(path) as conn:
        conn.execute("INSERT INTO state_meta (key, value) VALUES ('fts_self_repair', '1')")
        data_before = conn.execute("SELECT count(*) FROM messages_fts_trigram_data").fetchone()[0]

    assert SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes(restart=False)["ok"] is True

    assert leftovers(path) == []
    with connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM messages_fts_trigram_data").fetchone()[0] == data_before
    assert hits(path, "zebra") == (30, 30)


def test_a_pending_recovery_of_the_store_is_left_to_it(tmp_path):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    live = registry.acquire(path)  # the store's writer is already open, as in a running gateway
    try:
        with connect(path) as conn:  # another process detached the index
            conn.execute("INSERT INTO state_meta (key, value) VALUES ('fts_stale', '1')")

        with pytest.raises(StoreContention):
            SQLiteStoreAdmin(path, read_only=False).rebuild_fts_indexes()
    finally:
        registry.release_or_close(live)

    assert quick_check(path) == [LEGACY_FINDING]


def test_a_chunk_after_the_store_closed_is_refused():
    optimizer = maintenance._SelfRepairOptimizer(SimpleNamespace(_conn=None))

    with pytest.raises(StoreContention):
        optimizer.fts_rebuild_step()
    with pytest.raises(StoreContention):
        optimizer._fts_teardown_trash_step()
