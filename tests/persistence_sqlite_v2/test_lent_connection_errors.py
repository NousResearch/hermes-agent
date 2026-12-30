"""What a lent connection does, in both lending modes.

``factory``: the tests' counting factory installed (``statement_counting``, what ``conftest.py`` sets for this
directory: writes lend a ``TrackedConnection``, the base's class). ``seam-unset``: the holder's ``_lend_factory`` unset,
as production runs (writes lend the writer itself as a ``_LentConnection``). Every case is expected green in both modes
and at the base, where the factory mode is what production lent. The one difference between the modes, a lent
connection kept past its block, is pinned by the last test.

The fence errors (a replaced store file, a lost WAL generation), after_commit on ``state`` and a read's origin run in
both modes through ``test_core_engine.py``'s ``observer_mode`` (its ``seam-unset`` parameter); this file covers the
rest of the lent surface.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from persistence.sqlite_v2 import _holder, _registry
from persistence.sqlite_v2._holder import FILE_KEYS, StoreHolder
from persistence.sqlite_v2.conversation import _session_graph, _session_listing
from persistence.sqlite_v2.housekeeping import delete_engine, maintenance
from tests.persistence_sqlite_v2 import statement_counting

# A statement whose first row steps fine and whose second raises while stepping: the error leaves a fetch.
_FAILS_IN_FETCH = "SELECT 1 UNION ALL SELECT abs(-9223372036854775808)"
_FAILS_IN_EXECUTE = "SELECT abs(-9223372036854775808)"


@pytest.fixture(params=["factory", "seam-unset"])
def lend_mode(request, monkeypatch) -> str:
    if request.param == "seam-unset":
        monkeypatch.setattr(_holder, "_lend_factory", None)
    else:
        assert statement_counting.installed()
    return request.param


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
        _registry.close_all()


def _origin(exc: BaseException) -> tuple[object, object]:
    return getattr(exc, _holder._ORIGIN, None), getattr(exc, _holder._FILE_TAG, None)


def _lent_class(mode: str) -> type:
    return _holder._LentConnection if mode == "seam-unset" else statement_counting.TrackedConnection


# ------------------------------------------------------------------ origin marking (point 5)

@pytest.mark.parametrize("file", list(FILE_KEYS))
def test_an_error_from_execute_carries_the_store_and_file(lend_mode, holder: StoreHolder, home: Path, file):
    with pytest.raises(sqlite3.OperationalError, match="overflow") as raised, holder.write_txn(file=file) as conn:
        assert isinstance(conn, _lent_class(lend_mode))
        conn.execute(_FAILS_IN_EXECUTE)
    assert _origin(raised.value) == (_holder._key(home / "state.db"), file)


@pytest.mark.parametrize("file", list(FILE_KEYS))
def test_an_error_from_executemany_carries_the_store_and_file(lend_mode, holder: StoreHolder, home: Path,
                                                                       file):
    with pytest.raises(sqlite3.OperationalError) as raised, holder.write_txn(file=file) as conn:
        conn.executemany("INSERT INTO no_such_table VALUES (?)", [(1,), (2,)])
    assert _origin(raised.value) == (_holder._key(home / "state.db"), file)


@pytest.mark.parametrize("consume", ["fetchall", "fetchone", "fetchmany", "iterate"])
@pytest.mark.parametrize("file", list(FILE_KEYS))
def test_an_error_from_a_fetch_carries_the_store_and_file(lend_mode, holder: StoreHolder, home: Path, file,
                                                                   consume):
    with pytest.raises(sqlite3.OperationalError, match="overflow") as raised, holder.write_txn(file=file) as conn:
        cur = conn.execute(_FAILS_IN_FETCH)                   # the first row steps: execute returns
        if consume == "fetchall":
            cur.fetchall()
        elif consume == "fetchone":
            assert cur.fetchone() == (1,)
            cur.fetchone()
        elif consume == "fetchmany":
            cur.fetchmany(5)
        else:
            list(cur)
    assert _origin(raised.value) == (_holder._key(home / "state.db"), file)


@pytest.mark.parametrize("feed", ["cursor", "generator"])
def test_executemany_fed_by_another_stores_cursor_leaves_the_error_to_that_store(lend_mode, tmp_path: Path,
                                                                                          feed):
    homes = [tmp_path / "dest", tmp_path / "src"]
    for h in homes:
        h.mkdir()
    dest_holder, src_holder = (StoreHolder(h / "state.db") for h in homes)
    try:
        with pytest.raises(sqlite3.OperationalError, match="overflow") as raised, src_holder.read() as src, \
                dest_holder.write_txn(file="payloads") as dest:
            dest.execute("CREATE TEMP TABLE copied (v INTEGER)")
            rows = src.execute(_FAILS_IN_FETCH)
            dest.executemany("INSERT INTO copied VALUES (?)", rows if feed == "cursor" else (tuple(r) for r in rows))
    finally:
        dest_holder.close()
        src_holder.close()
        _registry.close_all()
    assert getattr(raised.value, _holder._ORIGIN) == _holder._key(homes[1] / "state.db")
    assert getattr(raised.value, _holder._FILE_TAG, None) != "payloads"


def test_executemany_counts_once_with_its_unexpanded_text_in_factory_mode(holder: StoreHolder):
    seen: list[tuple[str, bool]] = []

    def observe(_h, sql, many):
        seen.append((sql, many))

    statement_counting.add_statement_observer(observe)
    try:
        with holder.write_txn(file="payloads") as conn:
            conn.execute("CREATE TEMP TABLE t (v INTEGER)")
            conn.executemany("INSERT INTO t VALUES (?)", [(1,), (2,), (3,)])
    finally:
        statement_counting.remove_statement_observer(observe)
    assert seen == [("CREATE TEMP TABLE t (v INTEGER)", False), ("INSERT INTO t VALUES (?)", True)]


# ------------------------------------------------------------------ the guards (point 5, review C)

@pytest.mark.parametrize("file", list(FILE_KEYS))
def test_a_lent_connection_refuses_to_end_the_transaction(lend_mode, holder: StoreHolder, file):
    with holder.write_txn(file=file) as conn:
        conn.execute("CREATE TEMP TABLE kept (v INTEGER)")
        conn.execute("INSERT INTO kept VALUES (1)")
        for name in ("commit", "rollback", "close", "executescript"):
            with pytest.raises(AttributeError):
                getattr(conn, name)
            assert not hasattr(conn, name)
            with pytest.raises(AttributeError):              # an instance attribute cannot shadow the refusal
                setattr(conn, name, lambda *a: None)
        cur = conn.execute("SELECT v FROM kept")
        for name in ("execute", "executemany", "executescript", "connection"):
            with pytest.raises(AttributeError):
                getattr(cur, name)
            with pytest.raises(AttributeError):
                setattr(cur, name, lambda *a: None)
        assert cur.fetchall() == [(1,)]
        assert conn.in_transaction
    writer = holder._writers[file]
    assert not writer.in_transaction                          # the holder itself committed
    if lend_mode == "seam-unset":
        assert type(writer) is _holder._WriteConnection
    for name in ("commit", "rollback", "close", "executescript"):  # the writer refuses them outside a block too
        assert not hasattr(writer, name)


# ------------------------------------------------------------------ after_commit on every file (point 5)

@pytest.mark.parametrize("file", list(FILE_KEYS))
def test_after_commit_runs_only_after_a_commit_on_every_file(lend_mode, holder: StoreHolder, file):
    ran: list[object] = []
    with holder.write_txn(file=file) as conn:
        conn.after_commit(lambda: ran.append(holder._locks[file].locked()))
        assert ran == []
    assert ran == [False]
    with pytest.raises(ValueError), holder.write_txn(file=file) as conn:
        conn.after_commit(lambda: ran.append("rolled back"))
        raise ValueError
    assert ran == [False]
    with holder.write_txn(file=file) as conn:               # a new block queues on its own list, not the ended one
        conn.after_commit(lambda: ran.append("second"))
    assert ran == [False, "second"]


# ------------------------------------------------------------------ the readers of the write connection (review D)

@pytest.mark.parametrize("file", list(FILE_KEYS))
def test_the_attribute_readers_get_what_they_got_at_the_base(lend_mode, holder: StoreHolder, file):
    with holder.write_txn(file=file) as conn:
        writer = holder._writers[file]
        # in_transaction: _usage_buffer.py, conversation/messages.py, projections/search_query.py, admin/_integrity.py
        assert conn.in_transaction is True
        # file: conversation/_session_graph.py:325 and housekeeping/maintenance.py:291 (getattr with a default)
        assert conn.file == file
        assert _session_graph._on_writer(conn) is True
        assert maintenance._Facts(conn)._writer is True
        # _holder: housekeeping/delete_engine.py:348 (getattr with a default)
        assert conn._holder is holder
        with delete_engine._reader(conn) as reader:
            assert reader is not conn and reader.in_transaction and reader.file == "read"
        # _conn: conversation/_session_listing.py:862, the SQLite handle (at the base the raw writer)
        assert conn._conn is writer and isinstance(conn._conn, sqlite3.Connection)
        with _session_listing._interrupted_at(conn, time.monotonic() + 60):
            assert conn.execute("SELECT 1").fetchone() == (1,)


@pytest.mark.parametrize("file", list(FILE_KEYS))
def test_the_deadline_handler_interrupts_a_statement_on_a_lent_writer(lend_mode, holder: StoreHolder, file,
                                                                             monkeypatch):
    monkeypatch.setattr(_session_listing, "_clock", lambda: 1.0)
    with holder.write_txn(file=file) as conn:
        with pytest.raises(sqlite3.OperationalError, match="interrupted"), _session_listing._interrupted_at(conn, 0.0):
            conn.execute("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c LIMIT 1000000) "
                         "SELECT count(*) FROM c").fetchone()
        assert conn.execute("SELECT 1").fetchone() == (1,)    # the handler is removed on exit


def test_the_readers_still_tell_a_read_from_a_write(lend_mode, holder: StoreHolder):
    with holder.read() as conn:
        assert _session_graph._on_writer(conn) is False
        assert maintenance._Facts(conn)._writer is False
        assert isinstance(conn._conn, sqlite3.Connection)


# ------------------------------------------------------------------ the one behaviour difference

def test_a_lent_connection_kept_past_its_block(lend_mode, holder: StoreHolder, home: Path):
    """Reachable only by keeping a lent connection after its block ends (no production caller does). With the factory
    (the base's lending) the kept object is still the tracked wrapper: it marks origin, and its ``after_commit`` queues
    onto its own ended block, so a callback registered through it never runs. With the seam unset the kept object is
    the writer back as a ``_WriteConnection``: its statements are SQLite's own, unmarked, and its ``after_commit``
    queues onto whichever block holds the writer next. In both modes it can end no transaction."""
    ran: list[str] = []
    with holder.write_txn() as conn:
        kept = conn
        register = conn.after_commit
    with pytest.raises(sqlite3.OperationalError, match="overflow") as raised:
        kept.execute(_FAILS_IN_EXECUTE)
    for name in ("commit", "rollback", "close", "executescript"):
        assert not hasattr(kept, name)
    with holder.write_txn():                                  # a later block on the same writer
        register(lambda: ran.append("kept"))
    if lend_mode == "seam-unset":
        assert type(kept) is _holder._WriteConnection and kept is holder._writers["state"]
        assert _origin(raised.value) == (None, None)
        assert ran == ["kept"]
    else:
        assert isinstance(kept, statement_counting.TrackedConnection)
        assert _origin(raised.value) == (_holder._key(home / "state.db"), "state")
        assert ran == []
