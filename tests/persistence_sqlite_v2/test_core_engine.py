"""The sqlite-v2 core engine (spec 036 task w1-core): the three-file bootstrap and its schema, the holder's write
strategy and fences, the statement observers and registry, the shared seams, the package wiring and the assembly."""

from __future__ import annotations

import contextlib
import inspect
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import persistence_assembly
import persistence.sqlite_v2 as v2
from persistence import (
    DeclarativeDrift, DeletedWalGeneration, PermanentStoreError, ProfileScope, StoreContention, StoreReplaced,
    StoreUnavailable,
)
from persistence.core import io_guard
from persistence.core.admin import AdminUnsupported
from persistence.core.health import StorageState
from persistence.sqlite_v2 import _ddl, _holder, _lineage, _registry, long_read, sql_registry
from persistence.sqlite_v2 import _backend
from persistence.sqlite_v2._backend import CAPABILITY_ATTRIBUTES, SQLiteV2Backend, translated
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2._usage_buffer import UsageBuffer
from persistence.sqlite_v2.housekeeping import delete_engine, projections_maint
from persistence.sqlite_v2.projections import rollup
from tests.persistence_sqlite_v2 import statement_counting


# ------------------------------------------------------------------ fixtures and seeding

@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path


@pytest.fixture
def holder(home: Path):
    h = StoreHolder(home / "state.db")
    try:
        yield h
    finally:
        h.close()


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture(params=["observers-on", "observers-off", "seam-unset"])
def observer_mode(request, monkeypatch) -> str:
    """Run a case with statement observers attached (the session-wide registration audit of ``conftest.py``: reads
    lend a ``TrackedConnection``), with none (reads lend the raw pooled connection), and with the holder's
    ``_lend_factory`` seam unset (production lending: reads lend the raw pooled connection, writes the writer itself)."""
    if request.param == "observers-off":
        monkeypatch.setattr(statement_counting, "_statement_observers", [])
    elif request.param == "seam-unset":
        monkeypatch.setattr(_holder, "_lend_factory", None)
    else:
        assert statement_counting._statement_observers
    return request.param


def _raw(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _seed_session(conn, sid: str, *, created_at: float = 1.0, title=None) -> None:
    conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
    conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at, title) VALUES (?, 'uid:1', 'cli', ?, ?)",
                 (sid, created_at, title))


def _seed_message(conn, sid: str, seq: int, *, role="user", kind="message", body="hello", tool_calls=0,
                  from_seq=None, to_seq=None) -> int:
    cur = conn.execute(
        "INSERT INTO messages(session_id, seq, kind, role, created_at, from_seq, to_seq) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (sid, seq, kind, role if kind in ("message", "observation", "compaction") else None, float(seq), from_seq,
         to_seq))
    mid = cur.lastrowid
    if body is not None:
        conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, body) VALUES (?, 0, 'text', 'plain', ?)",
                     (mid, body))
    for i in range(tool_calls):
        conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, call_id, call_seq, tool_name, body) "
                     "VALUES (?, ?, 'tool_call', 'json', ?, ?, 'terminal', '{}')", (mid, i + 1, f"c{seq}-{i}", seq))
    return mid


# ------------------------------------------------------------------ files, stamps, pragmas (DDL-01)

def test_bootstrap_runs_on_the_configured_writer(home: Path, monkeypatch):
    seen = {}
    real = _ddl.initialize

    def recording(conn, file, **kw):
        begin = kw["begin"]

        def begin_and_record():
            begin()
            seen[file] = (conn.execute("PRAGMA journal_size_limit").fetchone()[0],
                          conn.execute("PRAGMA busy_timeout").fetchone()[0], conn.in_transaction)
        return real(conn, file, **{**kw, "begin": begin_and_record})

    monkeypatch.setattr(_ddl, "initialize", recording)
    StoreHolder(home / "state.db").close()
    assert set(seen) == {"state.db", "projections.db", "payloads.db"}
    for limit, busy, in_txn in seen.values():
        assert limit == 67108864 and busy <= _holder.BUSY_CAP_MS and in_txn


def test_bootstrap_creates_three_stamped_files_with_their_pragmas(holder: StoreHolder, home: Path):
    for name, stamp in _ddl.STAMPS.items():
        conn = sqlite3.connect(str(home / name))
        try:
            assert conn.execute("PRAGMA application_id").fetchone()[0] == stamp.application_id
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 102
            assert conn.execute("PRAGMA page_size").fetchone()[0] == 4096
            assert conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2          # INCREMENTAL
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        finally:
            conn.close()
    sync = {"state": 2, "projections": 1, "payloads": 2}                           # FULL, NORMAL, FULL
    for key, conn in holder._writers.items():
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == sync[key]
        assert conn.execute("PRAGMA cache_size").fetchone()[0] == -65536
        assert conn.execute("PRAGMA temp_store").fetchone()[0] == 2               # MEMORY
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA journal_size_limit").fetchone()[0] == 67108864
        assert conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 16384
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] <= _holder.BUSY_CAP_MS
    with holder.read() as conn:
        raw = conn._conn
        caches = {schema: -raw.execute(f"PRAGMA {schema}.cache_size").fetchone()[0] for schema in ("main", "pj", "pl")}
        assert caches == {"main": 28672, "pj": 32768, "pl": 4096}            # no schema on the 2 MiB default
        assert sum(caches.values()) <= _holder.READER_CACHE_CEILING_KIB == 65536   # pool ceiling: READ_POOL_MAX x 64 MiB
        assert raw.execute("PRAGMA temp_store").fetchone()[0] == 0                # search readers keep the default
        assert raw.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert {row[1] for row in raw.execute("PRAGMA database_list")} >= {"main", "pj", "pl"}
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.snip USING fts5(content, tool_name, tool_calls)")
        conn.execute("INSERT INTO temp.snip(content, tool_name, tool_calls) VALUES ('alpha beta', '', '')")
        assert conn.execute("SELECT snippet(snip, -1, '>>>', '<<<', '...', 40) FROM temp.snip WHERE snip MATCH 'beta'"
                            ).fetchone() == ("alpha >>>beta<<<",)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO migrations(name, applied_at) VALUES ('x', 1)")


def test_bootstrap_writes_matching_store_ids_and_reopens_without_recreating(home: Path):
    first = StoreHolder(home / "state.db")
    first.close()
    st = _raw(home / "state.db")
    store_id, generation = st.execute("SELECT store_id, file_generation FROM store").fetchone()
    st.close()
    pj = _raw(home / "projections.db")
    assert pj.execute("SELECT store_id FROM projection_state").fetchone()[0] == store_id
    assert pj.execute("SELECT indexed_through_msg, avg_debt FROM search_state").fetchone() == (0, "{}")
    assert pj.execute("SELECT COUNT(*) FROM rollup_state").fetchone()[0] == 1
    pj.close()
    (home / "projections.db").unlink()
    for suffix in ("-wal", "-shm"):
        (home / f"projections.db{suffix}").unlink(missing_ok=True)
    StoreHolder(home / "state.db").close()                 # a lost projections.db is recreated for the same store
    st = _raw(home / "state.db")
    assert st.execute("SELECT store_id, file_generation FROM store").fetchone() == (store_id, generation)
    st.close()
    pj = _raw(home / "projections.db")
    assert pj.execute("SELECT store_id FROM projection_state").fetchone()[0] == store_id
    pj.close()


def test_a_bootstrap_interrupted_before_state_keeps_one_store_identity(home: Path):
    for name in ("payloads.db", "projections.db"):              # the crash came before state.db was created
        conn = sqlite3.connect(str(home / name), isolation_level=None)
        _ddl.initialize(conn, name, store_id="before-crash", now=1.0, file_generation="g",
                        begin=lambda conn=conn: conn.execute("BEGIN IMMEDIATE"))
        conn.close()
    StoreHolder(home / "state.db").close()
    st, pj = _raw(home / "state.db"), _raw(home / "projections.db")
    try:
        assert st.execute("SELECT store_id FROM store").fetchone() == ("before-crash",)
        assert pj.execute("SELECT store_id FROM projection_state").fetchone() == ("before-crash",)
    finally:
        st.close()
        pj.close()


def test_concurrent_first_opens_agree_on_one_store_identity(tmp_path: Path):
    for round_ in range(5):
        home = tmp_path / f"race{round_}"
        home.mkdir()
        barrier, holders, errors = threading.Barrier(3), [], []

        def open_store():
            barrier.wait()
            try:
                holders.append(StoreHolder(home / "state.db"))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=open_store) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for h in holders:
            h.close()
        assert errors == []
        st, pj = _raw(home / "state.db"), _raw(home / "projections.db")
        try:
            assert st.execute("SELECT store_id FROM store").fetchone() == pj.execute(
                "SELECT store_id FROM projection_state").fetchone()
        finally:
            st.close()
            pj.close()


def test_an_existing_store_without_its_payloads_refuses_to_open(home: Path):
    StoreHolder(home / "state.db").close()
    for suffix in ("", "-wal", "-shm"):
        (home / f"payloads.db{suffix}").unlink(missing_ok=True)
    with pytest.raises(_ddl.StoreFileMissing, match="payloads.db"):
        StoreHolder(home / "state.db")
    assert not (home / "payloads.db").exists()
    backend = SQLiteV2Backend({_scope(home).hermes_home_key: home / "state.db"})
    with pytest.raises(StoreUnavailable, match="cannot be rebuilt"):
        backend.open(_scope(home)).ready()
    backend.close()


def test_projections_of_another_store_are_refused(home: Path, tmp_path: Path):
    StoreHolder(home / "state.db").close()
    other = tmp_path / "other"
    other.mkdir()
    StoreHolder(other / "state.db").close()
    for suffix in ("", "-wal", "-shm"):
        (home / f"projections.db{suffix}").unlink(missing_ok=True)
    for suffix in ("", "-wal"):                                # a closed store keeps its last commits in the WAL
        if (other / f"projections.db{suffix}").exists():
            os.replace(other / f"projections.db{suffix}", home / f"projections.db{suffix}")
    with pytest.raises(_ddl.StoreKindMismatch, match="belongs to store"):
        StoreHolder(home / "state.db")
    with pytest.raises(_ddl.StoreKindMismatch, match="belongs to store"):    # read-only opens check it too
        StoreHolder(home / "state.db", read_only=True)
    probe = _registry.probe_store(home / "state.db")
    assert (probe.status, probe.detail) == ("degraded", "StoreKindMismatch")


def test_a_lost_state_file_is_never_recreated_under_files_holding_data(home: Path, tmp_path: Path):
    holder = StoreHolder(home / "state.db")
    with holder.write_txn(file="projections") as conn:
        conn.execute("UPDATE search_state SET indexed_through_msg = 23")
    holder.close()
    for suffix in ("", "-wal", "-shm"):
        if (home / f"state.db{suffix}").exists():
            os.replace(home / f"state.db{suffix}", tmp_path / f"state.db{suffix}")
    with pytest.raises(StoreUnavailable, match="missing"), translated():
        StoreHolder(home / "state.db")
    assert not (home / "state.db").exists()


@pytest.mark.parametrize("left_behind", [
    ("projections", "INSERT INTO search_purge(docid) VALUES (1)"),
    ("projections", "UPDATE rollup_state SET usage_through = 4"),
    ("projections", "INSERT INTO search_msg(rowid, content, tool_name, tool_calls) VALUES (1, 'hello', '', '')"),
    ("projections", "UPDATE projection_state SET job_holder = 'runner', job_expires_at = 1e12"),
    ("projections", "UPDATE rollup_state SET session_count = 1, total_tokens = 200"),
    ("payloads", "INSERT INTO payloads(sha256, size, media_type, data, created_at) "
                 "VALUES ('" + "b" * 64 + "', 1, 'text/plain', x'00', 0)"),
])
def test_any_sibling_data_marks_a_lost_state_file(home: Path, tmp_path: Path, left_behind):
    file, sql = left_behind
    holder = StoreHolder(home / "state.db")
    with holder.write_txn() as conn:
        _seed_session(conn, "s")
    store_id = holder.store_id
    with holder.write_txn(file=file) as conn:
        conn.execute(sql)
    holder.close()
    for suffix in ("", "-wal", "-shm"):
        if (home / f"state.db{suffix}").exists():
            os.replace(home / f"state.db{suffix}", tmp_path / f"state.db{suffix}")
    probe = _registry.probe_store(home / "state.db")
    assert (probe.status, probe.detail) == ("degraded", "StoreFileMissing")
    with pytest.raises(StoreUnavailable, match="missing"), translated():
        StoreHolder(home / "state.db")
    assert not (home / "state.db").exists() and store_id


def test_a_fresh_store_is_not_mistaken_for_one_holding_data(home: Path):
    StoreHolder(home / "state.db").close()
    assert not _holder.siblings_hold_data({key: home / name for key, name in _holder.FILE_KEYS.items()})


def test_the_probe_of_a_lost_state_file_latches_a_corrupt_sibling(home: Path):
    (home / "payloads.db").write_bytes(b"not a database" * 512)
    probe = _registry.probe_store(home / "state.db")
    assert (probe.status, probe.detail) == ("degraded", "corrupt")
    assert _registry.V2StorageHealth(home / "state.db").storage_state() is StorageState.CORRUPT


def test_a_latched_store_stays_corrupt_after_the_damaged_file_goes(home: Path):
    (home / "payloads.db").write_bytes(b"not a database" * 512)
    assert _registry.probe_store(home / "state.db").detail == "corrupt"
    (home / "payloads.db").unlink()
    probe = _registry.probe_store(home / "state.db")
    assert (probe.status, probe.detail) == ("degraded", "corrupt")


def test_a_damaged_projections_file_under_a_lost_state_file_never_latches(home: Path):
    StoreHolder(home / "state.db").close()
    for name in ("state.db", "state.db-wal", "state.db-shm", "projections.db-wal", "projections.db-shm"):
        (home / name).unlink(missing_ok=True)
    (home / "projections.db").write_bytes(b"not a database" * 512)
    health = _registry.V2StorageHealth(home / "state.db")
    probe = health.probe()
    assert (probe.status, probe.detail) == ("degraded", "StoreFileMissing")
    with pytest.raises(StoreUnavailable, match="missing"), translated():
        StoreHolder(home / "state.db")
    assert health.storage_state() is StorageState.OK and not (home / "state.db").exists()


def _checkpoint(path: Path) -> None:
    """Move every commit of ``path`` out of its WAL into the file itself."""
    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        assert conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
    finally:
        conn.close()


def _damage(path: Path) -> None:
    """Overwrite ``path``'s header in place (same inode, so an open holder still sees the file it opened), after a
    checkpoint empties its WAL so no fresh read finds page 1 there."""
    _checkpoint(path)
    with open(path, "r+b") as f:
        f.write(b"not a database" * 8)


def _damage_table(path: Path, table: str) -> None:
    """Zero the page-type byte of ``table``'s root page in place, after a checkpoint empties the WAL."""
    _checkpoint(path)
    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        root = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = ?", (table,)).fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    finally:
        conn.close()
    with open(path, "r+b") as f:
        f.seek((root - 1) * page_size)
        f.write(b"\x00")


_MALFORMED = "database disk image is malformed"


def test_damaged_projections_never_latch_an_intact_store_and_recover_once_restored(home: Path, tmp_path: Path):
    StoreHolder(home / "state.db").close()
    _checkpoint(home / "projections.db")
    saved = tmp_path / "projections.db"
    shutil.copy(home / "projections.db", saved)
    for suffix in ("-wal", "-shm"):
        (home / f"projections.db{suffix}").unlink(missing_ok=True)
    (home / "projections.db").write_bytes(b"not a database" * 512)
    health = _registry.V2StorageHealth(home / "state.db")
    probe = health.probe()
    assert probe.status == "degraded" and probe.detail != "corrupt"
    for read_only in (False, True):
        with pytest.raises(_backend.CorruptStoreError), translated():
            StoreHolder(home / "state.db", read_only=read_only)
    assert health.storage_state() is StorageState.OK
    shutil.copy(saved, home / "projections.db")
    assert (health.probe().status, health.storage_state()) == ("ok", StorageState.OK)
    StoreHolder(home / "state.db").close()


def test_a_damaged_projections_page_never_latches_and_recovers_once_restored(home: Path, tmp_path: Path):
    StoreHolder(home / "state.db").close()
    _checkpoint(home / "projections.db")
    saved = tmp_path / "projections.db"
    shutil.copy(home / "projections.db", saved)
    _damage_table(home / "projections.db", "projection_state")
    health = _registry.V2StorageHealth(home / "state.db")
    probe = health.probe()
    assert probe.status == "degraded" and probe.detail != "corrupt"
    assert health.storage_state() is StorageState.OK
    shutil.copy(saved, home / "projections.db")
    assert (health.probe().status, health.storage_state()) == ("ok", StorageState.OK)


@pytest.mark.parametrize("damaged,sql", [
    ("projections.db", "SELECT * FROM pj.session_rollup"),
    ("projections.db", "SELECT s.id FROM sessions s CROSS JOIN pj.session_rollup r ON r.session_id = s.id"),
    ("state.db", "SELECT s.title FROM sessions s CROSS JOIN pj.session_rollup r ON r.session_id = s.id"),
    ("state.db", "SELECT title FROM sessions WHERE id = ?"),
], ids=["projections-only", "projections-in-join", "state-in-join", "state-only"])
def test_a_read_of_a_damaged_page_raises_corrupt_without_latching(observer_mode, holder: StoreHolder, home: Path, damaged, sql):
    with holder.write_txn() as conn:
        _seed_session(conn, "s")                         # a join reaches its second table only through a row
    table = "session_rollup" if damaged == "projections.db" else "sessions"
    _damage_table(home / damaged, table)
    with pytest.raises(_backend.CorruptStoreError, match="malformed"), translated(), holder.read() as conn:
        conn.execute(sql, ("s",) if "?" in sql else ()).fetchall()
    assert not _holder.storage_corrupt(home / "state.db")


def test_damage_to_the_search_index_never_latches_and_recovers_once_restored(observer_mode, holder: StoreHolder, home: Path,
                                                                             tmp_path: Path):
    with holder.write_txn(file="projections") as conn:
        conn.execute("INSERT INTO search_msg(rowid, content, tool_name, tool_calls) VALUES (1, 'needle', '', '')")
    _checkpoint(home / "projections.db")
    saved = tmp_path / "projections.db"
    shutil.copy(home / "projections.db", saved)
    _damage_table(home / "projections.db", "search_msg_data")
    with pytest.raises(sqlite3.DatabaseError), holder.read() as conn:
        conn.execute("SELECT rowid FROM pj.search_msg WHERE search_msg MATCH 'needle'").fetchall()
    health = _registry.V2StorageHealth(home / "state.db")
    assert health.storage_state() is StorageState.OK
    shutil.copy(saved, home / "projections.db")
    assert (health.probe().status, health.storage_state()) == ("ok", StorageState.OK)


def test_damage_no_check_can_place_never_latches(observer_mode, holder: StoreHolder, home: Path, monkeypatch):
    monkeypatch.setattr(_holder, "_check", lambda file, sql: None)        # every file locked or unreadable
    with pytest.raises(sqlite3.DatabaseError), holder.read():
        raise sqlite3.DatabaseError(_MALFORMED)
    assert not _holder.storage_corrupt(home / "state.db")


def test_a_deferred_cursor_error_never_latches(observer_mode, holder: StoreHolder, home: Path):
    _damage_table(home / "projections.db", "session_rollup")
    with pytest.raises(sqlite3.DatabaseError, match="malformed"), holder.read() as conn:
        first = conn.execute("SELECT 1 UNION ALL SELECT head_seq FROM pj.session_rollup")   # steps the first row only
        assert conn.execute("SELECT 2").fetchone() == (2,)
        first.fetchall()
    assert not _holder.storage_corrupt(home / "state.db")


def test_a_projections_error_inside_a_state_transaction_never_latches(observer_mode, holder: StoreHolder, home: Path):
    _damage(home / "projections.db")
    with pytest.raises(sqlite3.DatabaseError), holder.write_txn(), holder.read():
        pass
    assert not _holder.storage_corrupt(home / "state.db")


@pytest.mark.parametrize("damaged,table,sql,placed", [
    ("projections.db", "session_rollup", "SELECT * FROM pj.session_rollup", "projections"),
    ("state.db", "sessions", "SELECT title FROM sessions", None),
], ids=["projections-page", "state-page"])
def test_a_read_failing_inside_a_state_transaction_keeps_its_own_placement(observer_mode, holder: StoreHolder, home: Path, damaged,
                                                                           table, sql, placed):
    with holder.write_txn() as conn:
        _seed_session(conn, "s")
    with holder.read():
        pass                                             # a pooled reader: no open or ATTACH tags the error
    if damaged == "projections.db":
        _damage(home / damaged)                          # its schema read places it
    else:
        _damage_table(home / damaged, table)             # page damage below an intact schema is never placed
    with pytest.raises(sqlite3.DatabaseError) as raised, holder.write_txn(), holder.read() as conn:
        conn.execute(sql).fetchall()
    assert getattr(raised.value, _holder._PLACED, (None, None))[1] == placed
    assert not _holder.storage_corrupt(home / "state.db")


@pytest.mark.parametrize("read_first", [False, True], ids=["read-inside-write", "write-inside-read"])
def test_a_read_of_another_store_failing_inside_a_transaction_latches_only_that_store(observer_mode, tmp_path: Path, read_first):
    homes = [tmp_path / "a", tmp_path / "b"]
    for h in homes:
        h.mkdir()
    healthy, damaged = (StoreHolder(h / "state.db") for h in homes)
    try:
        with damaged.read():
            pass
        _damage(homes[1] / "payloads.db")
        with pytest.raises(sqlite3.DatabaseError), contextlib.ExitStack() as stack:
            if read_first:
                conn = stack.enter_context(damaged.read())
                stack.enter_context(healthy.write_txn())
            else:
                stack.enter_context(healthy.write_txn())
                conn = stack.enter_context(damaged.read())
            conn.execute("SELECT * FROM pl.payloads").fetchall()
    finally:
        healthy.close()
        damaged.close()
    assert _holder.storage_corrupt(homes[1] / "state.db")
    assert not _holder.storage_corrupt(homes[0] / "state.db")


def test_damaged_state_or_payloads_still_latch_an_initialized_store(home: Path):
    StoreHolder(home / "state.db").close()
    for suffix in ("-wal", "-shm"):
        (home / f"payloads.db{suffix}").unlink(missing_ok=True)
    (home / "payloads.db").write_bytes(b"not a database" * 512)
    with pytest.raises(sqlite3.DatabaseError):
        StoreHolder(home / "state.db")
    assert _registry.V2StorageHealth(home / "state.db").storage_state() is StorageState.CORRUPT


@pytest.mark.parametrize("pooled", [True, False], ids=["pooled-reader", "new-reader"])
@pytest.mark.parametrize("damaged,placed,latched", [
    (("projections.db",), "projections", False),
    (("payloads.db",), "payloads", True),
    (("state.db",), "state", True),
    (("projections.db", "state.db"), "state", True),
], ids=["projections", "payloads", "state", "state-and-projections"])
def test_a_read_failure_latches_by_the_first_file_whose_schema_fails(observer_mode, holder: StoreHolder, home: Path, damaged, placed,
                                                                     latched, pooled):
    if pooled:
        with holder.read():
            pass
    for name in damaged:
        _damage(home / name)
    assert _holder._damaged_file(home / "state.db") == placed
    with pytest.raises(sqlite3.DatabaseError), holder.read():
        raise sqlite3.DatabaseError(_MALFORMED)
    assert _holder.storage_corrupt(home / "state.db") is latched


def test_an_untagged_read_failure_with_every_schema_intact_never_latches(observer_mode, holder: StoreHolder, home: Path):
    assert _holder._damaged_file(home / "state.db") is None
    with pytest.raises(sqlite3.DatabaseError) as raised, holder.read():
        raise sqlite3.DatabaseError(_MALFORMED)
    assert not hasattr(raised.value, _holder._PLACED)
    assert not _holder.storage_corrupt(home / "state.db")


class _MalformedOnExecute:
    """A connection stand-in whose statements fail as a damaged page would."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def execute(self, sql, params=()):
        raise sqlite3.DatabaseError(_MALFORMED)

    def __getattr__(self, name):
        return getattr(self._conn, name)


@pytest.mark.parametrize("file,latched", [("projections", False), ("payloads", True), ("state", True)])
def test_a_write_failure_latches_by_its_file(holder: StoreHolder, home: Path, file, latched):
    with pytest.raises(sqlite3.DatabaseError), holder.write_txn(file=file) as conn:
        conn._conn = _MalformedOnExecute(conn._conn)
        conn.execute("SELECT 1")
    assert _holder.storage_corrupt(home / "state.db") is latched


@pytest.mark.parametrize("file,table,column,latched", [
    ("projections", "session_rollup", "head_seq", False), ("payloads", "payloads", "data", True),
    ("state", "sessions", "title", True),
])
def test_a_deferred_cursor_failure_on_a_writer_latches_by_its_file(holder: StoreHolder, home: Path, file, table,
                                                                     column, latched):
    _damage_table(home / _holder.FILE_KEYS[file], table)
    with pytest.raises(sqlite3.DatabaseError, match="malformed"), holder.write_txn(file=file) as conn:
        conn._conn.execute("PRAGMA shrink_memory")                      # drop the writer's cached copy of the page
        cur = conn.execute(f"SELECT 1 UNION ALL SELECT {column} FROM {table}")    # steps the first row only
        cur.fetchall()
    assert _holder.storage_corrupt(home / "state.db") is latched


def test_a_returned_cursor_cannot_run_a_statement_past_the_connection(holder: StoreHolder):
    with holder.write_txn(file="payloads") as conn:
        cur = conn.execute("SELECT 1")
        for name in ("execute", "executemany", "executescript", "connection"):
            with pytest.raises(AttributeError):
                getattr(cur, name)
        assert (cur.fetchmany(), cur.rowcount, cur.description[0][0]) == ([(1,)], -1, "1")


def test_a_damaged_file_met_at_begin_latches(observer_mode, holder: StoreHolder, home: Path):
    _damage(home / "payloads.db")
    with pytest.raises(sqlite3.DatabaseError), holder.write_txn(file="payloads"):
        pass
    assert _holder.storage_corrupt(home / "state.db")


def test_a_copy_streamed_from_a_damaged_store_never_latches_the_store_it_writes(observer_mode, tmp_path: Path):
    homes = [tmp_path / "a", tmp_path / "b"]
    for h in homes:
        h.mkdir()
    healthy, damaged = (StoreHolder(h / "state.db") for h in homes)
    try:
        _damage_table(homes[1] / "payloads.db", "payloads")             # before any reader caches the page
        with pytest.raises(sqlite3.DatabaseError, match="malformed") as raised, damaged.read() as src, \
                healthy.write_txn(file="payloads") as dest:
            dest.execute("CREATE TEMP TABLE copied (k TEXT, v TEXT)")
            dest.executemany("INSERT INTO copied VALUES (?, ?)",
                             src.execute("SELECT 'k', 'v' UNION ALL SELECT media_type, data FROM pl.payloads"))
    finally:
        healthy.close()
        damaged.close()
    assert getattr(raised.value, _holder._ORIGIN) == _holder._key(homes[1] / "state.db")
    assert not _holder.storage_corrupt(homes[0] / "state.db")


def test_a_failure_raised_in_a_write_block_by_no_connection_is_placed_by_schema_reads(observer_mode, holder: StoreHolder,
                                                                                      home: Path):
    with pytest.raises(sqlite3.DatabaseError), holder.write_txn():
        raise sqlite3.DatabaseError(_MALFORMED)
    assert not _holder.storage_corrupt(home / "state.db")


def test_a_read_lends_the_raw_connection_only_while_no_observer_is_attached(holder: StoreHolder, observer_mode):
    with holder.read() as conn:
        raw = observer_mode != "observers-on"
        assert isinstance(conn, sqlite3.Connection) is raw
        assert isinstance(conn, statement_counting.TrackedConnection) is not raw
        assert conn.file == "read" and not conn.in_transaction
        with pytest.raises(RuntimeError, match="only available inside a write transaction"):
            conn.after_commit(lambda: None)
    with holder.read(snapshot=True) as conn:
        assert conn.in_transaction
    with holder.write_txn() as conn:                     # a write runs on the tracked connection with the factory
        if observer_mode == "seam-unset":                # installed, on the writer itself with the seam unset
            assert isinstance(conn, _holder._LentConnection) and conn is holder._writers["state"]
        else:
            assert isinstance(conn, statement_counting.TrackedConnection)


def test_a_deadline_progress_handler_interrupts_a_read_in_either_mode(holder: StoreHolder, observer_mode):
    from persistence.sqlite_v2.conversation import _session_listing
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    with holder.read() as conn:
        assert isinstance(conn._conn, sqlite3.Connection)         # the handle, whichever connection was lent
        with pytest.raises(sqlite3.OperationalError, match="interrupted"), _session_listing._interrupted_at(conn, 0.0):
            conn.execute(endless).fetchone()
        assert conn.execute("SELECT 1").fetchone() == (1,)       # the handler is gone once the block exits


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to delete or replace a file the store holds open")
@pytest.mark.parametrize("damage", ["sibling-wal-lost", "state-replaced"])
@pytest.mark.parametrize("raised", [sqlite3.IntegrityError, ValueError])
def test_a_write_failing_in_its_block_on_a_fenced_store_reports_the_fence(holder: StoreHolder, home: Path,
                                                                          tmp_path: Path, observer_mode, damage,
                                                                          raised):
    with holder.write_txn(file="payloads") as conn:
        conn.execute("INSERT INTO payloads(sha256, size, media_type, data, created_at) VALUES (?, 1, 'text/plain', "
                     "x'00', 0)", ("b" * 64,))
    if damage == "sibling-wal-lost":
        os.unlink(home / "payloads.db-wal")
        fence, translated_fence = _holder.WalGenerationLostError, DeletedWalGeneration
    else:
        other = tmp_path / "other"
        other.mkdir()
        StoreHolder(other / "state.db").close()
        os.replace(other / "state.db", home / "state.db")
        fence, translated_fence = _holder.StoreFileReplacedError, StoreReplaced
    with pytest.raises(fence) as caught, holder.write_txn(file="payloads" if damage == "state-replaced" else "state"):
        raise raised("the block refused")
    assert isinstance(caught.value.__cause__, raised)
    with pytest.raises(translated_fence), translated(), holder.write_txn():   # sticky
        pass


def test_a_read_failure_carries_its_store_as_origin(holder: StoreHolder, home: Path, observer_mode):
    _damage_table(home / "projections.db", "session_rollup")
    with pytest.raises(sqlite3.DatabaseError, match="malformed") as raised, holder.read() as conn:
        conn.execute("SELECT 1 UNION ALL SELECT head_seq FROM pj.session_rollup").fetchall()   # fails in the fetch
    assert getattr(raised.value, _holder._ORIGIN) == _holder._key(home / "state.db")
    with pytest.raises(sqlite3.OperationalError) as raised, holder.read() as conn:
        conn.execute("SELECT nothing FROM no_such_table")
    assert getattr(raised.value, _holder._ORIGIN) == _holder._key(home / "state.db")
    with holder.read() as conn:                          # a failed lease returned its slot and the pool still lends
        assert conn.execute("SELECT 1").fetchone() == (1,)
    assert holder._lent == 0


def test_a_copy_fed_through_a_generator_from_a_damaged_store_never_latches_the_store_it_writes(tmp_path: Path,
                                                                                                observer_mode):
    homes = [tmp_path / "a", tmp_path / "b"]
    for h in homes:
        h.mkdir()
    healthy, damaged = (StoreHolder(h / "state.db") for h in homes)
    try:
        _damage_table(homes[1] / "payloads.db", "payloads")
        with pytest.raises(sqlite3.DatabaseError, match="malformed") as raised, damaged.read() as src, \
                healthy.write_txn(file="payloads") as dest:
            dest.execute("CREATE TEMP TABLE copied (k TEXT, v TEXT)")
            rows = src.execute("SELECT 'k', 'v' UNION ALL SELECT media_type, data FROM pl.payloads")
            dest.executemany("INSERT INTO copied VALUES (?, ?)", (tuple(row) for row in rows))
    finally:
        healthy.close()
        damaged.close()
    assert getattr(raised.value, _holder._ORIGIN) == _holder._key(homes[1] / "state.db")
    assert not _holder.storage_corrupt(homes[0] / "state.db")


def test_a_write_stats_the_store_ten_times(holder: StoreHolder, monkeypatch):
    with holder.write_txn():                             # the first commit records the WAL identities
        pass
    seen: list[str] = []
    real = _holder._identity
    monkeypatch.setattr(_holder, "_identity", lambda path: seen.append(str(path)) or real(path))
    with holder.write_txn(file="payloads") as conn:
        assert len(seen) == 2                            # the written file and its WAL, once BEGIN holds the lock
        conn.execute("SELECT 1")
    assert len(seen) == 10                               # + all three files and WALs before COMMIT, + 2 after it
    assert seen[:2] == seen[-2:] == [str(holder.paths["payloads"]), str(holder.paths["payloads"]) + "-wal"]


def test_the_read_pool_lends_at_most_its_ceiling_and_waits_for_a_slot(holder: StoreHolder):
    leases = [holder.read() for _ in range(_holder.READ_POOL_MAX)]
    for lease in leases:
        lease.__enter__()
    with pytest.raises(sqlite3.OperationalError, match="read pool exhausted"), holder.read(patience_s=0):
        pass
    got = []

    def wait_for_a_slot() -> None:
        lease = holder.read(patience_s=5.0)
        lease.__enter__()
        got.append(lease)

    waiter = threading.Thread(target=wait_for_a_slot)
    waiter.start()
    time.sleep(0.05)
    assert not got                                       # still waiting for a slot
    leases.pop().__exit__(sqlite3.DatabaseError, sqlite3.DatabaseError("x"), None)   # an unhealthy return frees one
    waiter.join(5)
    assert len(got) == 1 and holder._lent == _holder.READ_POOL_MAX
    for lease in leases + got:
        lease.__exit__(None, None, None)
    assert holder._lent == 0 and len(holder._idle) == len(holder._readers) == _holder.READ_POOL_MAX


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a chmod 000 file")
def test_an_unreadable_sibling_under_a_lost_state_file_reports_its_error(home: Path):
    StoreHolder(home / "state.db").close()
    for name in ("state.db", "state.db-wal", "state.db-shm"):
        (home / name).unlink(missing_ok=True)
    (home / "payloads.db").chmod(0)
    try:
        probe = _registry.probe_store(home / "state.db")
        assert (probe.status, probe.detail) == ("degraded", "OperationalError")
        with pytest.raises(sqlite3.OperationalError, match="unable to open"):
            StoreHolder(home / "state.db")
    finally:
        (home / "payloads.db").chmod(0o644)
    assert _registry.V2StorageHealth(home / "state.db").storage_state() is StorageState.OK
    assert not (home / "state.db").exists()


def test_a_drifted_sibling_under_a_lost_state_file_counts_as_data(home: Path):
    StoreHolder(home / "state.db").close()
    for name in ("state.db", "state.db-wal", "state.db-shm"):
        (home / name).unlink(missing_ok=True)
    conn = _raw(home / "projections.db")
    conn.execute("DROP TABLE search_purge")
    conn.close()
    assert _holder.siblings_hold_data({key: home / name for key, name in _holder.FILE_KEYS.items()})


def test_the_probe_of_a_lost_state_file_is_refused_under_an_in_memory_lock(home: Path, monkeypatch):
    StoreHolder(home / "state.db").close()
    for suffix in ("", "-wal", "-shm"):
        (home / f"state.db{suffix}").unlink(missing_ok=True)
    opened = []
    real_connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: (opened.append(a[0]), real_connect(*a, **k))[1])
    monkeypatch.setattr(io_guard, "_mode", "raise")
    with io_guard.MemoryLock("test.v2.probe"):
        probe = _registry.probe_store(home / "state.db")
    assert (probe.status, probe.detail) == ("degraded", "StorageIOUnderMemoryLock") and opened == []


def test_a_file_of_another_kind_is_refused_before_any_read(home: Path):
    legacy = sqlite3.connect(str(home / "state.db"))
    legacy.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
    legacy.execute("PRAGMA user_version = 33")
    legacy.commit()
    legacy.close()
    with pytest.raises(_ddl.StoreKindMismatch, match="migrate-store"):
        StoreHolder(home / "state.db")
    backend = SQLiteV2Backend({_scope(home).hermes_home_key: home / "state.db"})
    store = backend.open(_scope(home))
    with pytest.raises(PermanentStoreError, match="not a sqlite-v2 state.db"):
        store.ready()
    backend.close()


# ------------------------------------------------------------------ schema law (DDL-02..09, section 4 precedence)

def _objects(path: Path) -> dict[str, tuple[str, str]]:
    conn = sqlite3.connect(str(path))
    try:
        return {name: (kind, sql or "") for kind, name, sql in conn.execute("SELECT type, name, sql FROM sqlite_master")}
    finally:
        conn.close()


def _columns(path: Path, table: str) -> list[tuple]:
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute(f"PRAGMA table_info({table})").fetchall()
    finally:
        conn.close()


def test_schema_holds_the_ruled_objects_and_none_of_the_banned_ones(holder: StoreHolder, home: Path):
    state, pj = _objects(home / "state.db"), _objects(home / "projections.db")
    for banned in ("session_list", "search_tri_override", "search_words", "postings_purge", "p1_messages_head",
                   "p3_messages_cov", "p3_usage_cov", "p3_parts_tool_call", "turns_pending", "turns_live", "parts_call",
                   "messages_session_recency", "session_model_usage", "gateway_routing", "session_admissions"):
        assert banned not in state and banned not in pj, banned
    for required in ("p1_turns_live_cover", "p1_prefixes_narrow", "p1_receipts_key", "parts_call_id", "parts_blob",
                     "messages_edits_seq", "usage_session", "usage_turn", "turns_webhook_chat",
                     "sessions_open", "session_runtime_close", "deliveries_obligations", "handoffs_pending",
                     "reactions_session", "receipts_expiring", "session_origins_source", "session_origins_chat",
                     "runs_origin_turn", "deliveries_subscription", "subscriptions_session_all", "runtime_epoch"):
        assert required in state, required
    for required in ("search_msg", "search_trigram", "search_doc", "search_doc_session", "search_state",
                     "search_purge", "session_rollup", "session_rollup_recent", "rollup_state", "projection_state"):
        assert required in pj, required
    assert "turn_seq" not in {c[1] for c in _columns(home / "state.db", "store")}
    rollup_cols = [c[1] for c in _columns(home / "projections.db", "session_rollup")]
    assert "project_id" not in rollup_cols
    assert rollup_cols[-1] == "usage_through"
    assert "entry_count" in rollup_cols
    for dropped in ("display_count", "preview", "cwd", "git_repo_root", "has_prompt", "model", "billing_provider"):
        assert dropped not in rollup_cols
    assert "indexed_through_msg" in {c[1] for c in _columns(home / "projections.db", "search_state")}
    views = {c[1]: c for c in _columns(home / "state.db", "session_views")}
    assert "last_read_at" in views and "last_read_seq" not in views and "project_id" in views
    assert views["session_id"][5] == 1 and views["principal_id"][5] == 2    # PRIMARY KEY (session_id, principal_id)
    assert "partial" not in state["usage_session"][1] and "usage(session_id)" in state["usage_session"][1]
    for table in ("search_msg", "search_trigram"):
        options = _ddl.fts5_options(pj[table][1])
        assert options["content"] == "" and options["contentless_delete"] == "1"
        assert options.get("detail", "full") == "full"
    assert "tool_calls" in pj["search_msg"][1] and "tool_calls" not in pj["search_trigram"][1]


def test_turn_id_is_optional_on_messages_and_usage(holder: StoreHolder):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
        conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at) VALUES ('s1', 1, 'message', 'user', 1)")
        conn.execute("INSERT INTO usage(session_id, at) VALUES ('s1', 1)")
    with holder.read() as conn:
        assert conn.execute("SELECT turn_id FROM messages").fetchone() == (None,)


def test_the_usage_ledger_takes_only_the_foreign_key_action(holder: StoreHolder):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
        conn.execute("INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
                     "payload_digest, admitted_at) VALUES ('t1', 's1', 1, 'uid:1', 'r1', 'queue', 'queued', '{}', 'd', 1)")
        conn.execute("INSERT INTO usage(session_id, turn_id, at, input_tokens) VALUES ('s1', 't1', 1, 21)")
        conn.execute("INSERT INTO usage(session_id, at, input_tokens) VALUES ('s1', 2, 5)")
    for sql in ("UPDATE usage SET turn_id = NULL, input_tokens = 999",     # clearing the turn cannot carry an edit
                "UPDATE usage SET input_tokens = 999",
                "UPDATE usage SET turn_id = 'other'"):
        with pytest.raises(sqlite3.IntegrityError, match="usage is a ledger"):
            with holder.write_txn() as conn:
                conn.execute(sql)
    with holder.write_txn() as conn:
        conn.execute("DELETE FROM turns WHERE id = 't1'")      # ON DELETE SET NULL is the one update allowed
    with holder.read() as conn:
        assert conn.execute("SELECT turn_id, input_tokens FROM usage ORDER BY id").fetchall() == [
            (None, 21), (None, 5)]


def test_a_run_receipt_carries_its_result_exactly_once(holder: StoreHolder):
    with holder.write_txn() as conn:
        conn.execute("INSERT INTO epochs(epoch, instance_id, started_at) VALUES (1, 'test', 0)")
        conn.execute("INSERT INTO runs(id, kind, status, owner_epoch, generation, adoption_digest, created_at, updated_at) "
                     "VALUES ('r1', 'cron', 'running', 1, 1, 'd', 0, 0)")
        conn.execute("INSERT INTO run_receipts(run_id, sequence, payload_digest, result_text) VALUES ('r1', 1, 'd', 'ok')")
        conn.execute("INSERT INTO run_receipts(run_id, sequence, payload_digest, result_sha256) "
                     "VALUES ('r1', 2, 'd', ?)", ("0" * 64,))
    for text, sha in ((None, None), ("both", "0" * 64)):
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            with holder.write_txn() as conn:
                conn.execute("INSERT INTO run_receipts(run_id, sequence, payload_digest, result_text, result_sha256) "
                             "VALUES ('r1', 9, 'd', ?, ?)", (text, sha))


def test_fts_guard_refuses_contentless_tables_without_full_detail():
    ok = "CREATE VIRTUAL TABLE t USING fts5(a, content='', contentless_delete=1)"
    assert _ddl.guard_fts_ddl(ok) == ok
    with pytest.raises(_ddl.FtsDetailError):
        _ddl.guard_fts_ddl("CREATE VIRTUAL TABLE t USING fts5(a, content='', detail=column)")
    assert _ddl.guard_fts_ddl("CREATE VIRTUAL TABLE t USING fts5(a, detail=none)")      # content-bearing: no guard


@pytest.mark.skipif(shutil.which("sqlite3") is None, reason="needs the sqlite3 CLI for .eqp trigger")
def test_a_session_delete_plans_no_foreign_key_scan(tmp_path: Path):
    db = tmp_path / "fk.db"
    script = "PRAGMA foreign_keys=ON;\n" + "\n".join(s + ";" for s in _ddl.statements("state.db")) + (
        "\n.eqp trigger\nDELETE FROM sessions WHERE id = 'x';\n"
        "DELETE FROM turns WHERE id = 't';\nDELETE FROM subscriptions WHERE id = 's';\n")
    out = subprocess.run(["sqlite3", str(db)], input=script, capture_output=True, text=True, timeout=60, check=False)
    assert out.returncode == 0, out.stderr
    plan = [line for line in out.stdout.splitlines() if "SEARCH" in line or "SCAN" in line]
    assert plan, out.stdout
    assert [line for line in plan if "SCAN" in line] == []


# ------------------------------------------------------------------ writes: busy_fix, patience, io_guard (DDL-10, MD-02)

def _blocker(home: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(home / "state.db"), isolation_level=None, check_same_thread=False)
    conn.execute("BEGIN IMMEDIATE")
    return conn


def test_a_busy_write_gives_up_at_its_patience_without_overshooting(holder: StoreHolder, home: Path, monkeypatch):
    blocker = _blocker(home)
    waits: list[int] = []
    real_set_busy = holder._set_busy
    monkeypatch.setattr(holder, "_set_busy", lambda key, conn, ms: (waits.append(ms), real_set_busy(key, conn, ms)))
    try:
        started = time.monotonic()
        with pytest.raises(StoreContention), translated():
            with holder.write_txn(patience_s=_holder.ACTIVITY_WRITE_PATIENCE_S):
                pass
        waited = time.monotonic() - started
        assert waited >= 0.45, waited                          # it used its patience before giving up
        assert waited < 2.5, waited                            # legacy's busy handler overshot 0.5 s to 2.5-3.0 s
        assert len(waits) > 1 and max(waits) <= _holder.BUSY_CAP_MS    # retried in short, capped busy waits
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()


def test_a_write_waits_for_a_peer_that_commits_within_its_patience(holder: StoreHolder, home: Path):
    blocker = _blocker(home)
    timer = threading.Timer(0.3, lambda: (blocker.execute("ROLLBACK"), blocker.close()))
    timer.start()
    try:
        with holder.write_txn(patience_s=10.0) as conn:
            _seed_session(conn, "s1")
    finally:
        timer.join()
    with holder.read() as conn:
        assert conn.execute("SELECT id FROM sessions").fetchall() == [("s1",)]


def test_close_leaves_a_write_it_gave_up_waiting_for_to_finish(holder: StoreHolder, home: Path, monkeypatch):
    monkeypatch.setattr(_holder, "CLOSE_WAIT_S", 0.05)
    inserted, resume, outcome = threading.Event(), threading.Event(), []

    def slow_write():
        try:
            with holder.write_txn() as conn:
                _seed_session(conn, "s1")
                inserted.set()
                assert resume.wait(10)
            outcome.append("committed")
        except BaseException as exc:                           # the test reports whatever the writer saw
            outcome.append(repr(exc))

    writer = threading.Thread(target=slow_write)
    writer.start()
    assert inserted.wait(5)
    holder.close()                                             # gives up waiting for the write
    assert holder.closed and "state" in holder._writers        # and leaves its connection to it
    resume.set()
    writer.join()
    assert outcome == ["committed"] and holder._writers == {}
    conn = _raw(home / "state.db")
    try:
        assert conn.execute("SELECT id FROM sessions").fetchall() == [("s1",)]
    finally:
        conn.close()


def test_a_failed_write_rolls_back_and_releases_the_writer(observer_mode, holder: StoreHolder):
    with pytest.raises(RuntimeError, match="boom"):
        with holder.write_txn() as conn:
            _seed_session(conn, "s1")
            raise RuntimeError("boom")
    with holder.write_txn() as conn:                           # the lock and the transaction were released
        _seed_session(conn, "s2")
    with holder.read() as conn:
        assert conn.execute("SELECT id FROM sessions").fetchall() == [("s2",)]


def test_after_commit_runs_only_after_a_commit(observer_mode, holder: StoreHolder):
    ran = []
    with holder.write_txn() as conn:
        conn.after_commit(lambda: ran.append(holder._locks["state"].locked()))
    assert ran == [False]                                      # after the writer lock was released
    with pytest.raises(ValueError):
        with holder.write_txn() as conn:
            conn.after_commit(lambda: ran.append("rolled back"))
            raise ValueError
    assert ran == [False]


def test_storage_io_under_an_in_memory_lock_is_refused(holder: StoreHolder, monkeypatch):
    monkeypatch.setattr(io_guard, "_mode", "raise")
    lock = io_guard.MemoryLock("test.v2.lock")
    with lock:
        with pytest.raises(io_guard.StorageIOUnderMemoryLock, match="storage read"):
            with holder.read():
                pass
        with pytest.raises(io_guard.StorageIOUnderMemoryLock, match="storage write"):
            with holder.write_txn():
                pass
        with pytest.raises(io_guard.StorageIOUnderMemoryLock, match="storage write"):
            holder.drain_usage()                               # even when it would only wait for another write
    with holder.read():                                        # and allowed once the lock is released
        pass


def test_opening_a_store_under_an_in_memory_lock_is_refused_before_any_file(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(io_guard, "_mode", "raise")
    target = tmp_path / "fresh"
    with io_guard.MemoryLock("test.v2.open"):
        with pytest.raises(io_guard.StorageIOUnderMemoryLock, match="storage write"):
            StoreHolder(target / "state.db")
    assert not target.exists()


def test_a_read_only_holder_never_writes_or_creates(home: Path):
    with pytest.raises(sqlite3.OperationalError, match="unable to open"):
        StoreHolder(home / "state.db", read_only=True)
    assert not (home / "state.db").exists()
    StoreHolder(home / "state.db").close()
    reader = StoreHolder(home / "state.db", read_only=True)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            with reader.write_txn():
                pass
        with reader.read() as conn:
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("INSERT INTO migrations(name, applied_at) VALUES ('x', 1)")
    finally:
        reader.close()


# ------------------------------------------------------------------ generation fence

@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to replace or move a file the store holds open")
def test_a_replaced_state_file_fences_the_writer(observer_mode, holder: StoreHolder, home: Path, tmp_path: Path):
    other = tmp_path / "other"
    other.mkdir()
    StoreHolder(other / "state.db").close()
    os.replace(other / "state.db", home / "state.db")
    for _ in range(2):                                         # sticky
        with pytest.raises(StoreReplaced, match=r"^(state\.db|a file of this store) was replaced"), translated():
            with holder.write_txn():
                pass


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to replace or move a file the store holds open")
@pytest.mark.parametrize("read_only", [False, True])
def test_a_holder_never_lends_a_reader_on_a_replacing_store(observer_mode, home: Path, tmp_path: Path, read_only: bool):
    StoreHolder(home / "state.db").close()
    other = tmp_path / "other"
    other.mkdir()
    StoreHolder(other / "state.db").close()
    holder = StoreHolder(home / "state.db", read_only=read_only)
    try:
        with holder.read() as first:
            original = first.execute("SELECT store_id FROM store").fetchone()[0]
            os.replace(home, tmp_path / "moved")              # the profile directory is replaced by another store
            os.replace(other, home)
            with pytest.raises(StoreReplaced), translated():  # a second reader would open the replacement
                with holder.read():
                    pass
            assert first.execute("SELECT store_id FROM store").fetchone()[0] == original
    finally:
        holder.close()


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to replace or move a file the store holds open")
def test_a_write_that_waited_while_the_store_was_replaced_is_refused(observer_mode, holder: StoreHolder, home: Path, tmp_path: Path,
                                                                    monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    StoreHolder(other / "state.db").close()
    blocker = _blocker(home)
    waiting, outcome = threading.Event(), []
    real_set_busy = holder._set_busy
    monkeypatch.setattr(holder, "_set_busy", lambda *a: (waiting.set(), real_set_busy(*a)))

    def write():
        try:
            with translated(), holder.write_txn(patience_s=30.0) as conn:
                _seed_session(conn, "saved")
            outcome.append("committed")
        except StoreReplaced:
            outcome.append("replaced")

    writer = threading.Thread(target=write)
    writer.start()
    assert waiting.wait(5)                                     # its BEGIN IMMEDIATE is waiting on the blocker
    os.replace(home, tmp_path / "moved")
    os.replace(other, home)
    blocker.execute("ROLLBACK")
    blocker.close()
    writer.join()
    assert outcome == ["replaced"]
    moved = _raw(tmp_path / "moved" / "state.db")
    try:
        assert moved.execute("SELECT id FROM sessions").fetchall() == []
    finally:
        moved.close()


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to replace or move a file the store holds open")
def test_a_store_replaced_during_the_transaction_body_never_commits(observer_mode, holder: StoreHolder, home: Path, tmp_path: Path):
    other = tmp_path / "other"
    other.mkdir()
    StoreHolder(other / "state.db").close()
    ran = []
    with pytest.raises(StoreReplaced), translated():
        with holder.write_txn() as conn:
            _seed_session(conn, "saved")
            conn.after_commit(lambda: ran.append(True))
            os.replace(home, tmp_path / "moved")
            os.replace(other, home)
    assert ran == []
    for path in (home / "state.db", tmp_path / "moved" / "state.db"):
        conn = _raw(path)
        try:
            assert conn.execute("SELECT id FROM sessions").fetchall() == []
        finally:
            conn.close()


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to replace or move a file the store holds open")
def test_a_store_replaced_while_commit_runs_is_reported_replaced(observer_mode, home: Path, tmp_path: Path):
    other = tmp_path / "other"
    other.mkdir()
    StoreHolder(other / "state.db").close()
    armed = []

    def swap_on_commit(statement: str) -> None:
        if armed and statement == "COMMIT":
            armed.clear()
            os.replace(home, tmp_path / "moved")
            os.replace(other, home)

    hook = lambda conn: conn.set_trace_callback(swap_on_commit)
    _holder.add_connection_hook(hook)
    try:
        holder = StoreHolder(home / "state.db")
    finally:
        _holder.remove_connection_hook(hook)
    ran = []
    try:
        with pytest.raises(StoreReplaced), translated():
            with holder.write_txn() as conn:
                _seed_session(conn, "saved")
                conn.after_commit(lambda: ran.append(True))
                armed.append(True)
        assert ran == []
        with pytest.raises(StoreReplaced), translated():       # and the fence is sticky
            with holder.write_txn():
                pass
    finally:
        holder.close()
    current = _raw(home / "state.db")
    try:
        assert current.execute("SELECT id FROM sessions").fetchall() == []
    finally:
        current.close()


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to delete a WAL file the store holds open")
def test_a_deleted_wal_generation_of_any_file_stops_every_write(observer_mode, holder: StoreHolder, home: Path):
    with holder.write_txn(file="payloads") as conn:
        conn.execute("INSERT INTO payloads(sha256, size, media_type, data, created_at) VALUES (?, 1, 'text/plain', x'00', 0)",
                     ("a" * 64,))
    os.unlink(home / "payloads.db-wal")
    with pytest.raises(DeletedWalGeneration), translated():  # a state.db write after damage to payloads.db
        with holder.write_txn():
            pass


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to delete a WAL file the store holds open")
def test_a_deleted_wal_generation_stops_writes_on_that_file(observer_mode, holder: StoreHolder, home: Path):
    with holder.write_txn(file="projections") as conn:
        conn.execute("UPDATE rollup_state SET folded_at = 1")
    assert holder._wal_identity["projections"] is not None
    os.unlink(home / "projections.db-wal")
    with pytest.raises(DeletedWalGeneration, match="the WAL of projections.db"), translated():
        with holder.write_txn(file="projections"):
            pass
    with pytest.raises(DeletedWalGeneration), translated():  # sticky for the whole holder
        with holder.write_txn():
            pass


# ------------------------------------------------------------------ statement observers and the registry (G1-00, R4)

def test_observers_count_repository_statements_only(holder: StoreHolder):
    seen: list[tuple[str, bool]] = []

    def observe(_h, sql, many):
        seen.append((sql.split()[0].upper(), many))

    statement_counting.add_statement_observer(observe)
    try:
        with holder.write_txn() as conn:
            _seed_session(conn, "s1")
            conn.executemany("INSERT INTO migrations(name, applied_at) VALUES (?, ?)", [("a", 1), ("b", 2), ("c", 3)])
            conn.execute("SAVEPOINT x")
            conn.execute("RELEASE x")
            conn.execute("PRAGMA foreign_keys")
        with holder.read(snapshot=True) as conn:
            conn.execute("SELECT COUNT(*) FROM migrations").fetchone()
    finally:
        statement_counting.remove_statement_observer(observe)
    assert seen == [("INSERT", False), ("INSERT", False), ("INSERT", True), ("SELECT", False)]
    assert not statement_counting.is_counted("  begin immediate") and not statement_counting.is_counted("COMMIT;")
    assert statement_counting.is_counted("WITH x AS (SELECT 1) SELECT * FROM x")


def test_declare_registers_the_exact_statement_and_refuses_conflicts():
    text = sql_registry.declare("test.core.declare", "admin", "\n  SELECT  1\n   FROM store  \n")
    assert text == "SELECT  1\n   FROM store"
    assert sql_registry.declare("test.core.declare", "admin", text) == text
    assert sql_registry.is_registered(text) and sql_registry.get("test.core.declare").module == __name__
    assert not sql_registry.is_registered("SELECT 1 FROM store")
    literal = sql_registry.declare("test.core.literal", "admin", "SELECT 'a  b'")
    comment = sql_registry.declare("test.core.comment", "admin", "SELECT 1 -- note\n UNION ALL SELECT 2")
    conn = sqlite3.connect(":memory:")
    assert conn.execute(literal).fetchall() == [("a  b",)]
    assert conn.execute(comment).fetchall() == [(1,), (2,)]
    assert not sql_registry.is_registered("SELECT 'a b'")
    with pytest.raises(ValueError):
        sql_registry.declare("test.core.declare", "admin", "SELECT 2 FROM store")
    with pytest.raises(ValueError):
        sql_registry.declare("test.core.other", "admin", text)
    with pytest.raises(ValueError):
        sql_registry.declare("test.core.class", "hot path", "SELECT 3")


def test_every_registered_statement_prepares_against_the_schema(holder: StoreHolder):
    statements = [s for s in sql_registry.all_statements() if not s.name.startswith("test.")]
    expected = {"lineage.resolve", "lineage.chain", "usage.buffer.flush", "health.probe"}
    if getattr(rollup, "__stub__", False):                    # the rollup's real statements replace its stub's
        expected |= {"rollup.stub.live_counts", "rollup.stub.previews"}
    assert {s.name for s in statements} >= expected
    def _is_temp_ddl(sql: str) -> bool:
        up = " ".join(sql.upper().split())
        return up.startswith(("CREATE TEMP ", "CREATE VIRTUAL TABLE TEMP.", "CREATE VIRTUAL TABLE IF NOT EXISTS TEMP."))

    for statement in statements:
        assert statement.cls in sql_registry.CLASSES
    conn = holder._writers["state"]
    conn.execute("ATTACH DATABASE ? AS pj", (str(holder.paths["projections"]),))
    conn.execute("ATTACH DATABASE ? AS pl", (str(holder.paths["payloads"]),))
    try:
        for statement in statements:
            if _is_temp_ddl(statement.sql):
                conn.execute(statement.sql)
        for statement in statements:
            if _is_temp_ddl(statement.sql):
                continue
            conn.execute("EXPLAIN QUERY PLAN " + statement.sql, _null_params(statement.sql)).fetchall()
    finally:
        conn.execute("DETACH DATABASE pj")
        conn.execute("DETACH DATABASE pl")


def _null_params(sql: str):
    import re

    if ":" in sql and re.search(r":[a-z_]+", sql):
        return {name: None for name in re.findall(r":([a-z_]+)", sql)}
    numbered = [int(n) for n in re.findall(r"\?(\d+)", sql)]
    return (None,) * max(numbered + [sql.count("?") - len(numbered)])


# ------------------------------------------------------------------ SEAM-02 usage buffer

def _usage(sid: str, at: float, **extra):
    return {"session_id": sid, "at": at, "input_tokens": 10, **extra}


def _usage_rows(holder: StoreHolder):
    with holder.read() as conn:
        return conn.execute("SELECT session_id, at, turn_id FROM usage ORDER BY id").fetchall()


def test_usage_rides_a_write_and_survives_a_rollback_in_order(holder: StoreHolder):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
    for at in (1.0, 2.0, 3.0):
        holder.usage_buffer.enqueue(_usage("s1", at))
    with pytest.raises(RuntimeError):
        with holder.write_txn(flush_usage=True) as conn:
            conn.execute("INSERT INTO migrations(name, applied_at) VALUES ('m', 1)")
            raise RuntimeError("body failed before the flush")
    assert holder.usage_buffer.pending() == 3 and _usage_rows(holder) == []
    with pytest.raises(sqlite3.IntegrityError):                # the flush ran, then COMMIT itself failed
        with holder.write_txn(flush_usage=True) as conn:
            conn.execute("PRAGMA defer_foreign_keys = ON")
            conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) "
                         "VALUES ('bad', 'nobody', 'x', 0)")
    assert holder.usage_buffer.pending() == 3 and _usage_rows(holder) == []
    holder.usage_buffer.enqueue(_usage("s1", 4.0))
    with holder.write_txn(flush_usage=True):
        pass
    assert _usage_rows(holder) == [("s1", 1.0, None), ("s1", 2.0, None), ("s1", 3.0, None), ("s1", 4.0, None)]
    assert holder.usage_buffer.pending() == 0


def test_usage_flush_by_session_and_for_gone_sessions_and_turns(holder: StoreHolder):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
        _seed_session(conn, "s2")
    holder.usage_buffer.enqueue(_usage("s1", 1.0, turn_id="no-such-turn"))
    holder.usage_buffer.enqueue(_usage("s2", 2.0))
    holder.usage_buffer.enqueue(_usage("gone", 3.0))
    assert holder.drain_usage("s2") == 1
    assert _usage_rows(holder) == [("s2", 2.0, None)]
    assert holder.usage_buffer.pending() == 2 and len(holder.usage_buffer.peek_batch("s1")) == 1
    assert holder.drain_usage() == 2                           # the gone session's row is dropped, not fatal
    assert _usage_rows(holder) == [("s2", 2.0, None), ("s1", 1.0, None)]
    assert holder.drain_usage() == 0
    with pytest.raises(ValueError):
        holder.usage_buffer.enqueue({"session_id": "s1", "at": 1.0, "tokens": 3})
    with pytest.raises(ValueError):
        holder.usage_buffer.enqueue({"session_id": "s1"})


def _pause_flush(holder: StoreHolder):
    """Make the next flush claim its batch, signal ``flushed``, then hold its transaction open until ``release``."""
    flushed, release = threading.Event(), threading.Event()
    real = holder.usage_buffer.flush_in_txn

    def flush_and_wait(conn, **kw):
        token = real(conn, **kw)
        flushed.set()
        assert release.wait(10)
        return token

    holder.usage_buffer.flush_in_txn = flush_and_wait
    return flushed, release, real


def test_usage_enqueued_during_a_flush_waits_for_the_next_one(holder: StoreHolder):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
    holder.usage_buffer.enqueue(_usage("s1", 1.0))
    flushed, release, real = _pause_flush(holder)
    writer = threading.Thread(target=lambda: holder.drain_usage())
    writer.start()
    assert flushed.wait(5)
    holder.usage_buffer.enqueue(_usage("s1", 2.0))
    assert holder.usage_buffer.pending() == 1 and holder.usage_buffer.in_flight() == 1
    release.set()
    writer.join()
    holder.usage_buffer.flush_in_txn = real
    assert _usage_rows(holder) == [("s1", 1.0, None)] and holder.usage_buffer.pending() == 1
    holder.drain_usage()
    assert _usage_rows(holder) == [("s1", 1.0, None), ("s1", 2.0, None)]


def test_a_drain_waits_for_a_batch_another_write_is_committing(holder: StoreHolder):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
    holder.usage_buffer.enqueue(_usage("s1", 1.0))
    flushed, release, real = _pause_flush(holder)
    writer = threading.Thread(target=lambda: holder.drain_usage())
    writer.start()
    assert flushed.wait(5)
    holder.usage_buffer.flush_in_txn = real
    state_lock, asked, seen = holder._locks["state"], threading.Event(), []

    class SignallingLock:                                      # tells the test when the drain starts waiting
        def acquire(self, *args, **kwargs):
            asked.set()
            return state_lock.acquire(*args, **kwargs)

        def release(self):
            state_lock.release()

    holder._locks["state"] = SignallingLock()

    def second_drain():
        holder.drain_usage("s1")
        seen.extend(_usage_rows(holder))

    reader = threading.Thread(target=second_drain)
    reader.start()
    assert asked.wait(5)                                       # it waits on the writer committing the claimed batch
    assert seen == [] and reader.is_alive()
    release.set()
    writer.join()
    reader.join()
    assert seen == [("s1", 1.0, None)]


def test_a_drain_never_misses_a_batch_that_rolls_back_while_it_looks(holder: StoreHolder):
    """A batch claimed by a write whose COMMIT fails returns to the queue; a drain looking at that moment still
    writes it (the batch is never seen as neither pending nor in flight)."""
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
    holder.usage_buffer.enqueue(_usage("s1", 1.0))
    flushed, release, real = _pause_flush(holder)
    failed = threading.Event()

    def failing_write():
        with pytest.raises(sqlite3.IntegrityError):
            with holder.write_txn(flush_usage=True) as conn:
                conn.execute("PRAGMA defer_foreign_keys = ON")
                conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at) "
                             "VALUES ('no-such-session', 1, 'message', 'user', 1)")   # fails at COMMIT
        failed.set()

    writer = threading.Thread(target=failing_write)
    writer.start()
    assert flushed.wait(5)
    holder.usage_buffer.flush_in_txn = real
    real_outstanding = holder.usage_buffer.outstanding
    seen = []

    def outstanding_then_roll_back(*args, **kw):
        counts = real_outstanding(*args, **kw)
        seen.append(counts)
        if len(seen) == 1:                                     # the writer rolls back right after the first look
            release.set()
            assert failed.wait(5)
        return counts

    holder.usage_buffer.outstanding = outstanding_then_roll_back
    try:
        assert holder.drain_usage() == 1
    finally:
        holder.usage_buffer.outstanding = real_outstanding
        release.set()
        writer.join()
    assert seen[0] == (0, 1)
    assert _usage_rows(holder) == [("s1", 1.0, None)] and holder.usage_buffer.outstanding() == (0, 0)


def test_usage_buffer_concurrent_enqueues_are_each_written_once(holder: StoreHolder):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")

    def producer(base: int):
        for i in range(50):
            holder.usage_buffer.enqueue(_usage("s1", float(base + i)))
            if i % 10 == 0:
                holder.drain_usage()

    threads = [threading.Thread(target=producer, args=(k * 1000,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    holder.drain_usage()
    ats = [row[1] for row in _usage_rows(holder)]
    assert sorted(ats) == sorted(float(k * 1000 + i) for k in range(4) for i in range(50))


def test_usage_buffer_refuses_a_flush_outside_a_transaction():
    buffer = UsageBuffer()
    buffer.enqueue(_usage("s1", 1.0))
    conn = sqlite3.connect(":memory:")
    with pytest.raises(RuntimeError):
        buffer.flush_in_txn(conn)
    with pytest.raises(ValueError):
        buffer.ack_committed(buffer.peek_batch())
    assert buffer.pending() == 1


def test_usage_buffer_inherit_resolves_session_route_and_warns_on_retired(holder: StoreHolder, caplog):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
        sha = "a" * 64
        conn.execute("INSERT INTO prefixes(sha256, model, created_at) VALUES (?, 'm-stored', 1)", (sha,))
        conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, prefix_sha256, prefix_cause) "
                     "VALUES ('s1', 1, 'prefix', 1, ?, 'config')", (sha,))
        conn.execute("INSERT INTO usage(session_id, entry, at, billing_provider, billing_base_url, billing_mode, "
                     "api_calls) VALUES ('s1', 'route', 1, 'prov', 'https://u.test', 'api', 0)")
        conn.execute("INSERT INTO receipts(key, kind, session_id, created_at) "
                     "VALUES ('retired_session:gone', 'retired_session', 'gone', 1)")
    holder.usage_buffer.enqueue(_usage("s1", 2.0), inherit=True)
    holder.usage_buffer.enqueue(_usage("gone", 3.0), inherit=True)
    with caplog.at_level("WARNING", logger="hermes_state"):
        assert holder.drain_usage() == 2
    assert any("gone" in rec.getMessage() for rec in caplog.records if rec.levelname == "WARNING")
    with holder.read() as conn:
        rows = conn.execute(
            "SELECT session_id, entry, model, billing_provider, billing_base_url, billing_mode "
            "FROM usage WHERE entry = 'call' ORDER BY id").fetchall()
    assert rows == [("s1", "call", "m-stored", "prov", "https://u.test", "api")]


def test_usage_buffer_apply_preserves_order_and_survives_rollback(holder: StoreHolder):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
    applied: list[float] = []

    def custom_apply(conn, row):
        applied.append(row["at"])
        conn.execute("INSERT INTO usage(session_id, entry, at, input_tokens) VALUES (?, 'call', ?, ?)",
                     (row["session_id"], row["at"], row["input_tokens"]))

    holder.usage_buffer.enqueue(_usage("s1", 1.0))
    holder.usage_buffer.enqueue(_usage("s1", 2.0), apply=custom_apply)
    holder.usage_buffer.enqueue(_usage("s1", 3.0), inherit=True)
    with pytest.raises(sqlite3.IntegrityError):
        with holder.write_txn(flush_usage=True) as conn:
            conn.execute("PRAGMA defer_foreign_keys = ON")
            conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) "
                         "VALUES ('bad', 'nobody', 'x', 0)")
    assert holder.usage_buffer.pending() == 3 and _usage_rows(holder) == [] and applied == [2.0]
    assert holder.drain_usage() == 3
    assert _usage_rows(holder) == [("s1", 1.0, None), ("s1", 2.0, None), ("s1", 3.0, None)]
    assert applied == [2.0, 2.0] and holder.usage_buffer.pending() == 0


# ------------------------------------------------------------------ SEAM-01 lineage

def test_resolve_and_lineage_follow_continuations_only(holder: StoreHolder):
    with holder.write_txn() as conn:
        for sid in ("root", "mid", "tip", "branch", "lone", "fork", "z-old", "a-new"):
            _seed_session(conn, sid)
        conn.execute("INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES ('mid', 'continuation', 'root', 1)")
        conn.execute("INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES ('tip', 'continuation', 'mid', 2)")
        conn.execute("INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES ('branch', 'branch', 'mid', 3)")
        conn.execute("INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES ('z-old', 'continuation', 'fork', 1)")
        conn.execute("INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES ('a-new', 'continuation', 'fork', 2)")
    with holder.read() as conn:
        assert _lineage.resolve_session_id(conn, "mid") == "mid"
        assert _lineage.resolve_session_id(conn, "seg-1") is None
        assert _lineage.resolve_session_id(conn, "nope") is None
        assert _lineage.resolve_session_id(conn, "") is None
        assert _lineage.lineage_session_ids(conn, "mid") == ("root", "mid", "tip")
        assert _lineage.lineage_session_ids(conn, "tip") == ("root", "mid", "tip")
        assert _lineage.lineage_session_ids(conn, "branch") == ("branch",)
        assert _lineage.lineage_session_ids(conn, "lone") == ("lone",)
        assert _lineage.lineage_session_ids(conn, "fork") == ("fork", "z-old")    # down the oldest child only
        assert _lineage.lineage_session_ids(conn, "a-new") == ("fork", "a-new")


def _lineage_steps(holder: StoreHolder, siblings: int) -> int:
    """VM instructions of one lineage walk from a session with ``siblings`` continuation children."""
    with holder.write_txn() as conn:
        conn.execute("DELETE FROM sessions")
        _seed_session(conn, "p")
        for i in range(siblings):
            _seed_session(conn, f"c{i:05d}")
            conn.execute("INSERT INTO links(session_id, kind, from_session_id, created_at) "
                         "VALUES (?, 'continuation', 'p', ?)", (f"c{i:05d}", 10.0 + i))
    raw = sqlite3.connect(str(holder.db_path), isolation_level=None)
    try:
        steps = [0]
        raw.set_progress_handler(lambda: steps.__setitem__(0, steps[0] + 1), 1)
        assert _lineage.lineage_session_ids(raw, "p") == ("p", "c00000")
        return steps[0]
    finally:
        raw.close()


def test_the_oldest_child_lookup_does_not_grow_with_siblings(holder: StoreHolder):
    plan = " | ".join(row[3] for row in holder._writers["state"].execute(
        "EXPLAIN QUERY PLAN " + _lineage._LINEAGE, ("p",)).fetchall())
    assert "links_from" in plan
    few, many = _lineage_steps(holder, 10), _lineage_steps(holder, 1000)
    assert many < few * 2, (few, many)


# ------------------------------------------------------------------ SEAM-03/04/05 signature locks and the rollup fallback

def test_seam_signatures_are_locked():
    params = inspect.signature(delete_engine.execute_delete_in_txn).parameters
    assert list(params) == ["conn", "root_ids", "mode", "include_compression_chain", "skip_guarded", "refuse_guarded",
                            "keep_pinned", "expected_ids", "expected_display", "media_root", "now"]
    assert all(params[name].kind is inspect.Parameter.KEYWORD_ONLY for name in list(params)[2:])
    assert params["mode"].default == "closure" and "if_empty" in delete_engine.DELETE_MODES
    assert list(inspect.signature(delete_engine.post_commit_purge).parameters) == ["holder", "result"]
    assert list(inspect.signature(rollup.read_session_totals).parameters) == ["read_conn", "session_id"]
    assert list(inspect.signature(rollup.read_batch_previews).parameters) == ["read_conn", "session_ids"]
    assert list(inspect.signature(projections_maint.session_projection_revision).parameters) == ["holder",
                                                                                             "busy_timeout_s"]
    assert list(inspect.signature(projections_maint.bump_session_projection_revision).parameters) == ["conn"]
    assert "busy_timeout_s" in inspect.signature(projections_maint.session_projection_digest).parameters


def test_rollup_fallback_reads_exact_live_totals_and_previews(holder: StoreHolder):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
        _seed_session(conn, "s2")
        _seed_message(conn, "s1", 1, body="first question")
        _seed_message(conn, "s1", 2, role="assistant", body="answer", tool_calls=2)
        _seed_message(conn, "s1", 3, body="second")
        _seed_message(conn, "s1", 4, kind="compaction", role="assistant", body="summary", from_seq=1, to_seq=2)
        _seed_message(conn, "s1", 5, role="assistant", body="after", tool_calls=1)
        _seed_message(conn, "s1", 6, kind="rewind", body=None, from_seq=5, to_seq=5)
        _seed_message(conn, "s2", 1, role="assistant", body="no user text")
        _seed_session(conn, "s3")
        _seed_message(conn, "s3", 1, role="assistant", body="calls", tool_calls=2)
        _seed_message(conn, "s3", 2, role="assistant", body="kept", tool_calls=1)
        edit = conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
                            "VALUES ('s3', 3, 'edit', 3, 1, 1, 'prune_rewrite')").lastrowid
        conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, body) VALUES (?, 0, 'text', 'plain', 'pruned')",
                     (edit,))
        conn.executemany(
            "INSERT INTO usage(session_id, entry, at, model, billing_provider, input_tokens, output_tokens, "
            "estimated_cost_usd) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [("s1", "call", 1, "m-old", "p", 100, 10, 0.5),
             ("s1", "absolute", 2, "m", "p", 1000, 100, 2.0),
             ("s1", "call", 3, "m", "p", 5, 1, 0.25),
             ("s1", "aux", 4, "m", "p", 7, 7, 9.0),
             ("s2", "call", 1, "x", None, 1, 1, None)])
    with holder.read(snapshot=True) as conn:
        totals = rollup.read_session_totals(conn, "s1")
        assert (totals.message_count, totals.tool_call_count) == (2, 0)    # live: entries 3 and 4 (5 rewound)
        assert (totals.input_tokens, totals.output_tokens, totals.estimated_cost_usd) == (1005, 101, 2.25)
        assert totals.actual_cost_usd is None and totals.api_call_count == 2
        assert (totals.model, totals.billing_provider) == ("m", "p")
        pruned = rollup.read_session_totals(conn, "s3")          # entry 1's tool calls were rewritten away
        assert (pruned.message_count, pruned.tool_call_count) == (2, 1)
        empty = rollup.read_session_totals(conn, "none")
    with holder.write_txn() as conn:
        conn.execute("INSERT INTO usage(session_id, entry, at, cost_status, cost_source, pricing_version) "
                     "VALUES ('s2', 'call', 2, 'estimated', 'local', 'v1')")
        conn.execute("INSERT INTO usage(session_id, entry, at, cost_status) VALUES ('s2', 'call', 3, 'actual')")
        conn.execute("INSERT INTO usage(session_id, entry, at) VALUES ('s2', 'call', 4)")
    with holder.read(snapshot=True) as conn:
        labelled = rollup.read_session_totals(conn, "s2")          # each label: the latest call that carried one
        assert (labelled.cost_status, labelled.cost_source, labelled.pricing_version) == ("actual", "local", "v1")
        assert labelled.model is None                              # the billing fields stay the latest call's
        empty = rollup.read_session_totals(conn, "none")
        assert empty.message_count == 0 and empty.model is None
        previews = rollup.read_batch_previews(conn, ["s1", "s2", "missing", "s1"])
    assert previews == {"s1": "first question", "s2": None, "missing": None}


# ------------------------------------------------------------------ registry

def test_registry_shares_one_holder_per_store_and_closes_on_last_release(home: Path):
    first = _registry.acquire(home / "state.db")
    second = _registry.acquire(home / "." / "state.db")
    assert first is second and _registry.stats()["total_refcounts"] == 2
    assert _registry.wal_active(home / "state.db")
    _registry.release(first)
    assert not first.closed
    _registry.release(second)
    assert first.closed and not _registry.wal_active(home / "state.db")
    assert _registry.stats() == {"live_generations": 0, "retired_generations": 0, "total_refcounts": 0}


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to replace or move a file the store holds open")
def test_registry_retires_a_replaced_store_and_sweeps_by_directory(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    old = _registry.acquire(a / "state.db")
    other = _registry.acquire(b / "state.db")
    spare = tmp_path / "spare"
    spare.mkdir()
    StoreHolder(spare / "state.db").close()
    os.replace(spare / "state.db", a / "state.db")
    new = _registry.acquire(a / "state.db")
    assert new is not old and not old.closed and _registry.stats()["retired_generations"] == 1
    assert _registry.close_all_under(a) == 2
    assert old.closed and new.closed and not other.closed
    assert _registry.close_all() == 1 and other.closed and other._closed_by_close_all


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to replace or move a file the store holds open")
def test_a_new_handle_gets_the_current_generation_after_a_replacement(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    scope = persistence_assembly.profile_scope(home=home)
    first = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    second = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    try:
        old = first.open(scope).holder()
        spare = tmp_path / "spare"
        spare.mkdir()
        StoreHolder(spare / "state.db").close()
        os.replace(spare / "state.db", home / "state.db")
        new = second.open(scope).holder()
        assert new is not old and _registry.is_current(new) and not _registry.is_current(old)
        assert first.open(scope).holder() is new                # a fresh handle on the first backend too
    finally:
        first.close()
        second.close()


# ------------------------------------------------------------------ backend and package wiring

def _scope(home: Path) -> ProfileScope:
    return persistence_assembly.profile_scope(home=home)


def test_store_handle_carries_every_persistence_store_attribute(home: Path):
    from persistence.core.backend import PersistenceStore

    backend = SQLiteV2Backend({_scope(home).hermes_home_key: home / "state.db"})
    store = backend.open(_scope(home))
    try:
        declared = set(inspect.get_annotations(PersistenceStore))
        assert declared == set(CAPABILITY_ATTRIBUTES) | {"scope", "read_only", "capabilities", "aio"}
        for name in declared:
            assert getattr(store, name) is not None, name
        assert not (home / "state.db").exists()                # opening a handle touches no file
        for attribute in _stub_attributes(store):
            repository = getattr(store, attribute)
            verb = next(name for name in sorted(dir(repository)) if not name.startswith("_")
                        and any(_required_args(repository, name)))
            args, kwargs = _required_args(repository, verb)
            with pytest.raises(NotImplementedError, match=f"{attribute}.{verb}"):
                getattr(repository, verb)(*args, **kwargs)
            with pytest.raises(TypeError):                     # the stub keeps the protocol signature
                getattr(repository, verb)()
        assert store.health.probe().detail == "not initialized"
        store.ready()
        assert store.health.probe().status == "ok" and store.health.storage_state() is StorageState.OK
        assert store.serves_same_store(backend.open(_scope(home)))
        admin = backend.open_store_admin(_scope(home))
        assert isinstance(admin, AdminUnsupported) is (not _backend._ADMIN)
        assert backend.capabilities.physical_admin is bool(_backend._ADMIN)
    finally:
        backend.close()
    with pytest.raises(RuntimeError):
        store.require_open()


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to replace or move a file the store holds open")
def test_a_reader_and_a_writer_on_one_store_serve_the_same_store(home: Path, tmp_path: Path):
    scope = _scope(home)
    writer = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    reader = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"}, read_only=True)
    other_home = tmp_path / "other"
    other_home.mkdir()
    other = SQLiteV2Backend({_scope(other_home).hermes_home_key: other_home / "state.db"})
    try:
        w = writer.open(scope)
        w.ready()
        r = reader.open(scope)
        assert w.serves_same_store(r) and r.serves_same_store(w)
        assert not w.serves_same_store(other.open(_scope(other_home)))
        spare = tmp_path / "spare"
        spare.mkdir()
        StoreHolder(spare / "state.db").close()
        os.replace(spare / "state.db", home / "state.db")
        fresh = writer.open(scope)                           # a fresh handle is on the replacement; w and r are not
        assert not fresh.serves_same_store(w) and not fresh.serves_same_store(r)
    finally:
        for backend in (writer, reader, other):
            backend.close()


def test_a_filesystem_failure_on_open_is_a_store_error(tmp_path: Path):
    parent = tmp_path / "not-a-directory"
    parent.write_text("")
    scope = _scope(parent)
    for read_only in (False, True):
        backend = SQLiteV2Backend({scope.hermes_home_key: parent / "state.db"}, read_only=read_only)
        try:
            with pytest.raises(StoreUnavailable):
                backend.open(scope).ready()
        finally:
            backend.close()


@pytest.mark.parametrize("raised,contract", [
    (_holder.WalGenerationLostError("w"), DeletedWalGeneration), (_holder.StoreFileReplacedError("r"), StoreReplaced),
    (_holder.DriftError("d"), DeclarativeDrift), (_ddl.StoreKindMismatch("k"), PermanentStoreError),
    (_ddl.StoreFileMissing("m"), StoreUnavailable), (sqlite3.OperationalError("database is locked"), StoreContention),
    (OSError("o"), StoreUnavailable),
], ids=lambda value: type(value).__name__ if isinstance(value, BaseException) else value.__name__)
def test_translated_raises_each_store_failure_as_its_contract_error_chaining_the_original(raised, contract):
    with pytest.raises(contract) as caught, translated():
        raise raised
    assert caught.value.__cause__ is raised and str(caught.value) == str(raised)
    with pytest.raises(KeyError), translated():          # anything else passes through unchanged
        raise KeyError("k")
    with translated():
        pass


def _required_args(repository, verb: str) -> tuple[list, dict]:
    """None for every required parameter of a stub verb: the positional ones, then the keyword-only ones."""
    params = list(inspect.signature(getattr(type(repository), verb)).parameters.values())[1:]
    required = [p for p in params if p.default is inspect.Parameter.empty]
    positional = [None for p in required if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return positional, {p.name: None for p in required if p.kind is p.KEYWORD_ONLY}


def _stub_attributes(store) -> list[str]:
    return [a for a in CAPABILITY_ATTRIBUTES if isinstance(getattr(store, a), _backend._Unimplemented)]


def test_stub_sentinels_name_exactly_the_modules_still_unimplemented():
    stubs = set(v2.stub_modules())
    core = {"_backend", "_holder", "_ddl", "_registry", "_lineage", "_usage_buffer", "long_read", "sql_registry"}
    assert not {f"persistence.sqlite_v2.{name}" for name in core} & stubs
    assert not [name for name in v2.provider_modules() if ".migrate" in name]
    for name in v2.provider_modules():
        module = sys.modules[name]
        assert (name in stubs) is (getattr(module, "__stub__", False) is True)


def test_every_file_of_the_package_ships_as_a_module():
    root = Path(v2.__file__).parent
    data = [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".py"]
    assert data == []                                          # no package data the wheel would have to declare


def test_the_provider_never_loads_the_legacy_package():
    code = ("import sys, persistence.sqlite_v2; "
            "print(sorted(m for m in sys.modules if m == 'persistence.sqlite' or m.startswith('persistence.sqlite.')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False,
                         cwd=str(Path(persistence_assembly.__file__).parent))
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def test_read_only_backend_drift_probe_and_missing_store(home: Path):
    scope = _scope(home)
    reader = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"}, read_only=True)
    with pytest.raises(StoreUnavailable):
        reader.open(scope).ready()
    assert not (home / "state.db").exists()
    StoreHolder(home / "state.db").close()
    pj = _raw(home / "projections.db")
    pj.execute("DROP TABLE search_purge")
    pj.close()
    drift = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"}, read_only=True, check_drift=True)
    before = _backend.last_init_error()
    with pytest.raises(DeclarativeDrift, match="search_purge"):
        drift.open(scope).ready()
    assert _backend.last_init_error() is before                # a drift probe reports to its caller only
    plain = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"}, read_only=True)
    plain.open(scope).ready()
    for backend in (reader, drift, plain):
        backend.close()


@pytest.mark.parametrize("file, sql, missing", [
    ("state.db", "ALTER TABLE sessions DROP COLUMN end_reason", "column sessions.end_reason"),
    ("projections.db", "DROP TABLE projection_state", "table projection_state"),
    ("state.db", "DROP TABLE store", "table store"),
])
def test_the_drift_probe_names_a_missing_column_or_identity_table(home: Path, file: str, sql: str, missing: str):
    StoreHolder(home / "state.db").close()
    raw = _raw(home / file)
    raw.execute(sql)
    raw.close()
    scope = _scope(home)
    drift = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"}, read_only=True, check_drift=True)
    try:
        with pytest.raises(DeclarativeDrift, match=missing):
            drift.open(scope).ready()
    finally:
        drift.close()


# ------------------------------------------------------------------ checkpointer and long reads

def test_checkpointer_copies_and_restarts_and_raises_the_wal_guard(holder: StoreHolder, monkeypatch, caplog):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
    monkeypatch.setattr(_holder, "PASSIVE_AT_BYTES", 0)
    monkeypatch.setattr(_holder, "RESTART_AT_BYTES", 0)
    monkeypatch.setattr(_holder, "WAL_GUARD_BYTES", 0)
    checkpointer = holder.checkpointer
    out = checkpointer.tick(now=100.0)
    assert out["state"]["log"] == out["state"]["checkpointed"] and out["state"]["restart"] is not None
    assert checkpointer.alerting() == ()
    caplog.set_level("ERROR", logger="hermes_state")
    checkpointer.tick(now=100.0 + _holder.WAL_GUARD_SECONDS)
    assert "state" in checkpointer.alerting() and "WAL guard" in caplog.text
    monkeypatch.setattr(_holder, "WAL_GUARD_BYTES", 1 << 40)
    checkpointer.tick(now=500.0)
    assert checkpointer.alerting() == ()


def test_the_checkpointer_refuses_under_an_in_memory_lock(holder: StoreHolder, monkeypatch):
    with holder.write_txn() as conn:
        _seed_session(conn, "s1")
    monkeypatch.setattr(_holder, "PASSIVE_AT_BYTES", 0)
    monkeypatch.setattr(io_guard, "_mode", "raise")
    checkpointer = holder.checkpointer
    with io_guard.MemoryLock("test.v2.checkpoint"):
        with pytest.raises(io_guard.StorageIOUnderMemoryLock, match="storage write"):
            checkpointer.tick()
    assert checkpointer._conns == {}                           # refused before it opened anything
    assert checkpointer.tick()["state"]["log"] > 0


class _Reader:
    """A side reader whose store reports ``holder``'s state file and store id (or ``changes`` of them)."""

    opened: list = []

    def __init__(self, holder: StoreHolder, identity=None, store_id=None):
        self._holder = SimpleNamespace(_identity={"state": identity or holder._identity["state"]},
                                       store_id=store_id or holder.store_id)

    def __enter__(self):
        _Reader.opened.append(self)
        return self

    def __exit__(self, *exc):
        _Reader.opened.remove(self)

    def ready(self):
        pass

    def holder(self):
        return self._holder


def test_side_reader_needs_a_live_writer_and_a_free_slot(home: Path):
    with long_read.side_reader(home / "state.db", lambda: None, lambda r: r) as reader:
        assert reader is None                                  # nobody here writes the store
    holder = _registry.acquire(home / "state.db")
    try:
        def opener():
            return _Reader(holder)
        with long_read.side_reader(home / "state.db", opener, lambda r: r) as r1, \
                long_read.side_reader(home / "state.db", opener, lambda r: r) as r2, \
                long_read.side_reader(home / "state.db", opener, lambda r: r) as r3:
            assert r1 is not None and r2 is not None and r3 is None
            assert len(_Reader.opened) == 2
        assert _Reader.opened == [] and long_read._budget_for(home / "state.db").long_reads() == 0
    finally:
        _registry.release(holder)


@pytest.mark.parametrize("change", [{"identity": (0, 0)}, {"store_id": "another-store"}])
def test_a_side_reader_on_a_file_its_writer_does_not_hold_yields_none_and_frees_its_slot(home: Path, change):
    """Ports ``tests/persistence_sqlite/test_open_long_read.py::
    test_a_store_file_replaced_while_the_side_reader_opens_yields_the_store`` (main c19bd33f177, a117d902f30): the
    reader opened another file (or another store's file) while it opened, so it closes and the caller reads the store."""
    holder = _registry.acquire(home / "state.db")
    try:
        with long_read.side_reader(home / "state.db", lambda: _Reader(holder, **change), lambda r: r) as reader:
            assert reader is None
            assert _Reader.opened == [] and long_read._budget_for(home / "state.db").long_reads() == 0
    finally:
        _registry.release(holder)


# ------------------------------------------------------------------ persistence_assembly wiring (MD-01)

def _v2_home(tmp_path: Path, name: str, provider: str = "sqlite-v2") -> Path:
    home = tmp_path / name
    home.mkdir()
    (home / "config.yaml").write_text(f"persistence:\n  provider: {provider}\n", encoding="utf-8")
    return home


def test_assembly_opens_sqlite_v2_beside_legacy_and_sweeps_both(tmp_path: Path):
    v2_home = _v2_home(tmp_path, "v2")
    legacy_home = _v2_home(tmp_path, "legacy", provider="sqlite")
    with persistence_assembly.open_persistence(_scope(v2_home), eager=True) as new, \
            persistence_assembly.open_persistence(_scope(legacy_home), eager=True) as old:
        new.require_open()
        assert type(new._bound_store()).__module__ == "persistence.sqlite_v2._backend"
        assert type(old._bound_store()).__module__ == "persistence.sqlite._backend"
        assert (v2_home / "projections.db").exists() and not (legacy_home / "projections.db").exists()
        assert type(persistence_assembly.storage_health(_scope(v2_home))).__name__ == "V2StorageHealth"
        assert type(persistence_assembly.storage_health(_scope(legacy_home))).__name__ == "SQLiteStorageHealth"
        assert persistence_assembly.storage_health(_scope(v2_home)).probe().status == "ok"
        with persistence_assembly.live_stores() as handles:
            kinds = {h.scope.hermes_home_key: type(h._bound_store()).__module__ for h in handles}
        assert kinds[_scope(v2_home).hermes_home_key] == "persistence.sqlite_v2._backend"
        assert kinds[_scope(legacy_home).hermes_home_key] == "persistence.sqlite._backend"
        with persistence_assembly.open_persistence_reader(v2_home / "state.db") as reader:
            assert reader.read_only and type(reader._bound_store()).__name__ == "SQLiteV2Store"
        with persistence_assembly.open_long_read(new) as long:
            assert long is not new and long.read_only
            assert type(long._bound_store()).__name__ == "SQLiteV2Store"
        admin = persistence_assembly.open_store_admin(_scope(v2_home))
        assert isinstance(admin, AdminUnsupported) is (not _backend._ADMIN)    # until the admin doors register
        holder = new._bound_store().holder()
        legacy_holder = old._bound_store().holder()
        assert persistence_assembly.close_stores_under(v2_home) == 1
        assert holder.closed and not legacy_holder._closed_by_close_all
        reopened = new._bound_store().holder()                 # a swept store opens again on its next touch
        assert reopened is not holder and not reopened.closed
        assert persistence_assembly.close_all_stores() == 2
        assert legacy_holder._closed_by_close_all and reopened.closed and reopened._closed_by_close_all


def test_assembly_refuses_an_unknown_provider_and_reports_health_for_a_new_store(tmp_path: Path):
    bad = _v2_home(tmp_path, "bad", provider="sqlite-v3")
    with pytest.raises(ValueError, match="sqlite-v2"):
        persistence_assembly.open_persistence(_scope(bad), eager=True)
    fresh = _v2_home(tmp_path, "fresh")
    health = persistence_assembly.storage_health(_scope(fresh))
    assert health.probe().detail == "not initialized" and not persistence_assembly.store_exists(_scope(fresh))
    assert persistence_assembly.transcript_write_patience_s() == _holder.TRANSCRIPT_WRITE_PATIENCE_S
