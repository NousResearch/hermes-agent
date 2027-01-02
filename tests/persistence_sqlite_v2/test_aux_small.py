"""sqlite-v2 ``state_meta`` and ``health``: the plain key/value door on ``state_meta`` with its compare-and-set
``replace`` and rowid-ordered ``list_prefix``, the health facade on a handle, their statement budgets and their access
paths; and the engine's own rules a handle relies on (lineage walks, the usage buffer, the registry, the schema guards)."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import persistence_assembly
from hermes_constants import get_hermes_home
from persistence import CorruptStoreError, PermanentStoreError, PersistenceError
from persistence.core.health import StorageHealth, StorageState
from persistence.housekeeping.state_meta import StateMetaEntry, StateMetaRepository
from persistence.sqlite import SQLiteBackend
from persistence.sqlite_v2 import _ddl, _holder, _lineage, _registry, health, long_read, sql_registry
from persistence.sqlite_v2._backend import SQLiteV2Backend, SQLiteV2Store
from persistence.sqlite_v2.authority import _shared
from persistence.sqlite_v2.ddl import projections
from persistence.sqlite_v2.housekeeping import state_meta
from tests.persistence_sqlite_v2 import statement_counting

STATEMENTS = ("state_meta.get", "state_meta.set", "state_meta.replace", "state_meta.list_prefix")


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@contextmanager
def _backend(home: Path, *, read_only: bool = False) -> Iterator[SQLiteV2Store]:
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"}, read_only=read_only)
    try:
        yield backend.open(scope)
    finally:
        backend.close()


@pytest.fixture
def store(home: Path) -> Iterator[SQLiteV2Store]:
    with _backend(home) as handle:
        yield handle


@contextmanager
def counted(handle: SQLiteV2Store) -> Iterator[list[str]]:
    """The counted statements (no transaction control, no PRAGMA) ``handle``'s holder runs in the block."""
    holder = handle.holder()
    seen: list[str] = []

    def observe(source: _holder.StoreHolder, sql: str, _many: bool) -> None:
        if source is holder:
            seen.append(sql)

    statement_counting.add_statement_observer(observe)
    try:
        yield seen
    finally:
        statement_counting.remove_statement_observer(observe)


def _rows(home: Path) -> list[tuple]:
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        return conn.execute("SELECT rowid, key, value, updated_at FROM state_meta ORDER BY rowid").fetchall()
    finally:
        conn.close()


def _add_chain(conn: Any, ids: list[str]) -> None:
    """A sqlite-v2 compression chain, oldest first; the last session is live."""
    conn.execute("INSERT INTO principals(id, kind, created_at) VALUES ('p', 'person', 1)")
    last = len(ids) - 1
    conn.executemany(
        "INSERT INTO sessions(id, owner_principal_id, created_via, created_at, ended_at, end_reason) "
        "VALUES (?, 'p', 'cli', ?, ?, ?)",
        [(sid, i, None if i == last else i, None if i == last else "compression") for i, sid in enumerate(ids)])
    conn.executemany(
        "INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES (?, 'continuation', ?, ?)",
        [(ids[i], ids[i - 1], i) for i in range(1, len(ids))])


# ------------------------------------------------------------------ wiring

def test_both_modules_are_implemented_and_wired(store: SQLiteV2Store):
    assert not getattr(state_meta, "__stub__", False) and not getattr(health, "__stub__", False)
    assert isinstance(store.state_meta, state_meta.SQLiteV2StateMetaRepository)
    assert isinstance(store.state_meta, StateMetaRepository)
    assert isinstance(store.health, StorageHealth) and isinstance(store.health, _registry.V2StorageHealth)


# ------------------------------------------------------------------ state_meta

def test_get_set_upsert_and_opaque_values(store: SQLiteV2Store, home: Path):
    meta = store.state_meta
    assert meta.get("missing") is None
    meta.set("loop:s1", '{"n": 1, "path": "/tmp/%_x"}')
    meta.set("empty", "")
    assert meta.get("loop:s1") == '{"n": 1, "path": "/tmp/%_x"}' and meta.get("empty") == ""
    meta.set("loop:s1", "second")
    assert meta.get("loop:s1") == "second"
    assert [(key, value) for _, key, value, _ in _rows(home)] == [("loop:s1", "second"), ("empty", "")]


def test_keys_are_literal_and_utf8_round_trips(store: SQLiteV2Store):
    meta = store.state_meta
    meta.set("k_1", "underscore")
    meta.set("k%1", "percent")
    meta.set("\u00e9t\u00e9", "\U0001f600")
    assert meta.get("k_1") == "underscore" and meta.get("k%1") == "percent" and meta.get("k11") is None
    assert meta.get("\u00e9t\u00e9") == "\U0001f600" and meta.get("\u00c9t\u00e9") is None
    assert meta.get("K_1") is None                          # get matches exactly; only list_prefix folds case


def test_an_upsert_touches_updated_at(store: SQLiteV2Store, home: Path):
    store.state_meta.set("k", "1")
    (_, _, _, first), = _rows(home)
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        conn.execute("UPDATE state_meta SET updated_at = 1.0")   # a value the touch trigger must overwrite
        conn.commit()
    finally:
        conn.close()
    store.state_meta.set("k", "2")
    (_, _, value, touched), = _rows(home)
    assert value == "2" and touched >= first and touched != 1.0


@pytest.mark.parametrize("verb, args", [
    ("get", ("",)), ("set", ("", "x")), ("replace", ("", "a", "b")), ("list_prefix", ("",)),
])
def test_an_empty_key_or_prefix_is_a_caller_error_before_any_store_access(home: Path, verb: str, args: tuple):
    with _backend(home) as handle:
        with pytest.raises(ValueError) as exc:
            getattr(handle.state_meta, verb)(*args)
        assert not isinstance(exc.value, PersistenceError)
    assert not (home / "state.db").exists()


def test_list_prefix_reads_matches_in_first_stored_order(store: SQLiteV2Store):
    meta = store.state_meta
    for key, value in (("loop:s2", "b"), ("loop:s1", "a"), ("loops:x", "no"), ("goal:s1", "g"), ("loop:s10", "c")):
        meta.set(key, value)
    assert meta.list_prefix("loop:") == (StateMetaEntry("loop:s2", "b"), StateMetaEntry("loop:s1", "a"),
                                         StateMetaEntry("loop:s10", "c"))
    meta.set("loop:s1", "a2")                                # an upsert keeps the key's place
    assert [e.value for e in meta.list_prefix("loop:")] == ["b", "a2", "c"]
    assert meta.replace("loop:s2", "b", "b2")                # so does a replace
    assert [e.key for e in meta.list_prefix("loop:")] == ["loop:s2", "loop:s1", "loop:s10"]
    assert meta.list_prefix("nothing:") == ()


def test_list_prefix_wildcards_and_escapes_are_literal_and_only_ascii_folds(store: SQLiteV2Store):
    meta = store.state_meta
    for key in ("a_b", "axb", "50%", "500", "c\\d", "c\\\\d", "cxd", "Loop:s1", "loop:s1",
                "\u00c9t\u00e9:1", "\u00e9t\u00e9:1"):
        meta.set(key, key)
    assert [e.key for e in meta.list_prefix("a_")] == ["a_b"]
    assert [e.key for e in meta.list_prefix("A_")] == ["a_b"]
    assert [e.key for e in meta.list_prefix("50%")] == ["50%"]
    assert [e.key for e in meta.list_prefix("c\\")] == ["c\\d", "c\\\\d"]
    assert [e.key for e in meta.list_prefix("c\\\\")] == ["c\\\\d"]
    assert [e.key for e in meta.list_prefix("LOOP:")] == ["Loop:s1", "loop:s1"]
    assert [e.key for e in meta.list_prefix("\u00e9T\u00e9:")] == ["\u00e9t\u00e9:1"]
    assert meta.list_prefix("\u00c9T\u00c9:") == ()


def test_replace_is_a_compare_and_set(store: SQLiteV2Store):
    meta = store.state_meta
    assert meta.replace("claim", "a", "b") is False and meta.get("claim") is None
    meta.set("claim", "a")
    assert meta.replace("claim", "a", "b") is True and meta.get("claim") == "b"
    assert meta.replace("claim", "a", "c") is False and meta.get("claim") == "b"
    assert meta.replace("claim", "b", "b") is True           # an unchanged value still matched the expectation


def test_racing_replaces_from_one_expected_value_have_exactly_one_winner(home: Path):
    scope = persistence_assembly.profile_scope(home=home)
    backends = [SQLiteV2Backend({scope.hermes_home_key: home / "state.db"}) for _ in range(8)]
    try:
        handles = [backend.open(scope) for backend in backends]
        handles[0].state_meta.set("claim", "free")
        barrier = threading.Barrier(len(handles))
        results: dict[int, bool] = {}

        def contend(index: int) -> None:
            barrier.wait()
            results[index] = handles[index].state_meta.replace("claim", "free", f"owner-{index}")

        threads = [threading.Thread(target=contend, args=(i,)) for i in range(len(handles))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        winners = [index for index, won in results.items() if won]
        assert len(results) == len(handles) and len(winners) == 1
        assert handles[0].state_meta.get("claim") == f"owner-{winners[0]}"
    finally:
        for backend in backends:
            backend.close()


def test_a_read_only_handle_reads_and_refuses_writes_typed(home: Path):
    with _backend(home) as writer:
        writer.state_meta.set("loop:a", "1")
        with _backend(home, read_only=True) as reader:
            assert reader.state_meta.get("loop:a") == "1"
            assert reader.state_meta.list_prefix("loop:") == (StateMetaEntry("loop:a", "1"),)
            with pytest.raises(PermanentStoreError):
                reader.state_meta.set("loop:a", "2")
            with pytest.raises(PermanentStoreError):
                reader.state_meta.replace("loop:a", "1", "2")
            with pytest.raises(ValueError):
                reader.state_meta.replace("", "1", "2")
        assert writer.state_meta.get("loop:a") == "1"


def test_a_reader_sees_a_value_another_handle_just_committed(home: Path):
    with _backend(home) as first, _backend(home, read_only=True) as reader:
        first.state_meta.set("k", "1")
        assert reader.state_meta.get("k") == "1"
        first.state_meta.set("k", "2")
        assert reader.state_meta.get("k") == "2"


@pytest.mark.parametrize("provider", [SQLiteBackend, SQLiteV2Backend])
def test_a_write_creates_a_custom_home_but_never_a_missing_named_profile(
        tmp_path: Path, provider: Any):
    profiles = get_hermes_home() / "profiles"
    absent, existing, custom = profiles / "absent", profiles / "existing", tmp_path / "custom" / "home"
    existing.mkdir(parents=True)

    def saved(home: Path) -> str | None:
        scope = persistence_assembly.profile_scope(home=home)
        with closing(provider({scope.hermes_home_key: home / "state.db"})) as backend:
            meta = backend.open(scope).state_meta
            meta.set("k", "v")
            return meta.get("k")

    with pytest.raises(FileNotFoundError, match="Named profile home does not exist"):
        saved(absent)
    assert not absent.exists()
    assert saved(existing) == saved(custom) == "v"


# ------------------------------------------------------------------ one statement per verb

@pytest.mark.parametrize("verb, args", [
    ("get", ("k",)), ("get", ("absent",)), ("set", ("k", "v2")), ("set", ("new", "v")),
    ("replace", ("k", "v", "w")), ("replace", ("k", "stale", "w")), ("list_prefix", ("k",)),
])
def test_every_state_meta_verb_runs_one_registered_statement(store: SQLiteV2Store, verb: str, args: tuple):
    store.state_meta.set("k", "v")
    with counted(store) as seen:
        getattr(store.state_meta, verb)(*args)
    assert len(seen) == 1, seen
    assert sql_registry.is_registered(seen[0])


def test_list_prefix_stays_one_statement_however_many_keys_match(store: SQLiteV2Store):
    for index in range(50):
        store.state_meta.set(f"loop:{index}", str(index))
    with counted(store) as seen:
        entries = store.state_meta.list_prefix("loop:")
    assert len(entries) == 50 and len(seen) == 1


# ------------------------------------------------------------------ declared access paths

def test_the_statements_are_declared_by_the_state_meta_module():
    for name in STATEMENTS:
        statement = sql_registry.get(name)
        assert statement.module == state_meta.__name__ and statement.cls == "maintenance"
    listing = sql_registry.get("state_meta.list_prefix")
    assert listing.reason and listing.expect == "USING INDEX sqlite_autoindex_state_meta_1 (key>? AND key<?)"


def test_keyed_verbs_and_the_listing_seek_the_unique_key_index(store: SQLiteV2Store, home: Path):
    store.ready()
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        def plan(name: str) -> str:
            statement = sql_registry.get(name)
            params = (None,) * statement.sql.count("?")
            return " | ".join(row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + statement.sql, params))

        for name in ("state_meta.get", "state_meta.replace"):
            assert "USING INDEX sqlite_autoindex_state_meta_1 (key=?)" in plan(name), plan(name)
        listing = plan("state_meta.list_prefix")
        # Each case-spelling range seeks the key index; only the matched rows sort into rowid order.
        assert listing == ("SCAN r VIRTUAL TABLE INDEX 1: | SEARCH s USING INDEX sqlite_autoindex_state_meta_1 "
                           "(key>? AND key<?) | USE TEMP B-TREE FOR ORDER BY"), listing
    finally:
        conn.close()


# ------------------------------------------------------------------ health on a handle

def test_health_probes_without_creating_and_reports_a_written_store_ok(home: Path):
    with _backend(home, read_only=True) as reader:
        probe = reader.health.probe()
        assert (probe.status, probe.detail) == ("ok", "not initialized")
        assert reader.health.storage_state() is StorageState.OK
    assert not (home / "state.db").exists()
    with _backend(home) as writer:
        writer.state_meta.set("k", "v")
        assert (writer.health.probe().status, writer.health.probe().detail) == ("ok", None)
        with _backend(home, read_only=True) as reader:
            assert reader.health.probe().status == "ok"


def test_health_reports_a_damaged_store_corrupt_and_stays_latched(home: Path):
    with _backend(home) as writer:
        writer.ready()
    # The writer skips the checkpoint on close, so page 1 must leave the WAL before the header is damaged.
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    with open(home / "state.db", "r+b") as f:
        f.write(b"not a database" * 8)
    with _backend(home, read_only=True) as reader:
        probe = reader.health.probe()
        assert (probe.status, probe.detail) == ("degraded", "corrupt")
        assert reader.health.storage_state() is StorageState.CORRUPT
        assert reader.health.probe().detail == "corrupt"


def test_usage_queued_before_close_is_written_by_close(tmp_path: Path):
    holder = _holder.StoreHolder(tmp_path / "state.db")
    with holder.write_txn() as conn:
        conn.execute("INSERT INTO principals(id, kind, created_at) VALUES ('p', 'person', 1)")
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) "
                     "VALUES ('s', 'p', 'cli', 1)")
    holder.usage_buffer.enqueue({"session_id": "s", "at": 1.0, "input_tokens": 7})
    holder.close()
    with sqlite3.connect(tmp_path / "state.db") as conn:
        assert conn.execute("SELECT input_tokens FROM usage").fetchall() == [(7,)]
    conn.close()


# ------------------------------------------------------------------ lineage walks

def test_a_long_chain_keeps_one_key_and_shows_its_live_lease(store: SQLiteV2Store):
    ids = [f"s{i}" for i in range(200)]
    now = time.time()
    with store.holder().write_txn() as conn:
        _add_chain(conn, ids)
        conn.execute("INSERT INTO leases(session_id, resource, holder, acquired_at, expires_at) "
                     "VALUES ('s0', 'turn', 'someone', ?, ?)", (now, now + 300))
    with store.holder().read() as conn:
        assert {
            "key": _shared.conversation_key(conn, "s199"),
            "refusal": _shared.idle_refusal(conn, ["s199"]),
            "lineage": list(_lineage.lineage_session_ids(conn, "s199")),
            "relatives": _shared.compression_relatives(conn, ["s199"]),
        } == {"key": "s0", "refusal": "session_busy", "lineage": ids, "relatives": set(ids)}


def test_a_capped_walk_stops_after_1000_steps(store: SQLiteV2Store):
    ids = [f"s{i}" for i in range(1002)]
    with store.holder().write_txn() as conn:
        _add_chain(conn, ids)
    with store.holder().read() as conn:
        assert list(_lineage.lineage_session_ids(conn, "s1001")) == ids[1:]
        assert list(_lineage.lineage_session_ids(conn, "s0")) == ids[:-1]
        assert _shared.compression_relatives(conn, ["s999"]) == set(ids)
        with pytest.raises(PersistenceError, match="storage_unavailable"):
            _shared.compression_relatives(conn, ["s1000"])


def test_a_cycle_of_continuations_ends_every_walk(store: SQLiteV2Store):
    with store.holder().write_txn() as conn:
        _add_chain(conn, ["a", "b"])
        conn.execute("UPDATE sessions SET ended_at = 1, end_reason = 'compression' WHERE id = 'b'")
        conn.execute("INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES ('a', 'continuation', 'b', 2)")
    with store.holder().read() as conn:
        assert _shared.conversation_key(conn, "a") == "b"
        assert _lineage.lineage_session_ids(conn, "a") == ("b", "a")
        assert _shared.compression_relatives(conn, ["a"]) == {"a", "b"}


# ------------------------------------------------------------------ the usage buffer

def test_a_rejected_usage_row_costs_only_itself(store: Any):
    holder = store.holder()
    with holder.write_txn() as conn:
        _add_chain(conn, ["s"])
    for tokens in (7, 1.5, 9):  # the STRICT INTEGER column refuses 1.5
        holder.usage_buffer.enqueue({"session_id": "s", "at": 1.0, "input_tokens": tokens})
    with holder.write_txn(flush_usage=True) as conn:
        conn.execute("INSERT INTO state_meta(key, value) VALUES ('unrelated', 'saved')")
    assert store.state_meta.get("unrelated") == "saved"
    with holder.read() as conn:
        assert {7, 9} <= {row[0] for row in conn.execute("SELECT input_tokens FROM usage")}


# ------------------------------------------------------------------ a SQLite build without a search feature

@pytest.fixture
def projections_schema(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], None]]:
    """Set the projections.db schema text the provider reads, as another SQLite build would judge it."""
    declared = projections.SQL

    def use(sql: str) -> None:
        monkeypatch.setattr(projections, "SQL", sql)
        for cached in (_ddl.statements, _ddl.tables, _ddl._indexes, _ddl._unsupported, _ddl._reference):
            cached.cache_clear()
    yield use
    use(declared)


@pytest.mark.parametrize("feature, lacking, left", [
    ("USING fts5", "USING fts5_missing", set()), ("'trigram'", "'trigram_missing'", {"search_msg"}),
])
def test_a_build_without_a_search_feature_opens_and_a_capable_one_adds_the_index(
        home: Path, projections_schema: Callable[[str], None], feature: str, lacking: str, left: set[str]):
    def indexes() -> set[str]:
        with closing(sqlite3.connect(home / "projections.db")) as conn:
            return {name for name, in conn.execute("SELECT name FROM sqlite_master WHERE sql LIKE 'CREATE VIRTUAL%'")}

    def assert_no_drift() -> None:
        _holder.StoreHolder(home / "state.db", read_only=True, check_drift=True).close()

    declared = projections.SQL
    projections_schema(declared.replace(feature, lacking))
    with closing(_holder.StoreHolder(home / "state.db")) as holder:
        with holder.write_txn() as conn:
            conn.execute("INSERT INTO state_meta(key, value) VALUES ('k', 'v')")
        with holder.write_txn(file="projections") as conn:
            conn.execute("UPDATE search_state SET indexed_through_msg = 5")
    assert indexes() == left
    assert_no_drift()

    projections_schema(declared)
    assert_no_drift()
    with closing(_holder.StoreHolder(home / "state.db")) as holder, holder.read() as conn:
        assert conn.execute("SELECT value FROM state_meta WHERE key = 'k'").fetchone() == ("v",)
        assert conn.execute("SELECT deferred_total, deferred_indexed FROM pj.projection_state").fetchone() == (5, 0)
    assert indexes() == {"search_msg", "search_trigram"}


# ------------------------------------------------------------------ a registry sweep

def test_a_sweep_waits_for_a_holder_still_closing(home: Path, monkeypatch: pytest.MonkeyPatch):
    """Hold the last release inside ``holder.close`` and sweep meanwhile; a sweep that waits is let go after a second."""
    holder = _registry.acquire(home / "state.db")
    closing_now, let_go, close = threading.Event(), threading.Event(), holder.close
    seen: list[bool] = []

    def slow_close() -> None:
        closing_now.set()
        let_go.wait(30)
        close()

    def sweep() -> None:
        _registry.close_all_under(home)
        seen.append(holder.closed)

    monkeypatch.setattr(holder, "close", slow_close)
    releasing = threading.Thread(target=_registry.release, args=(holder,))
    sweeping = threading.Thread(target=sweep)
    releasing.start()
    try:
        assert closing_now.wait(30)
        sweeping.start()
        sweeping.join(1.0)
    finally:
        let_go.set()
    releasing.join(30)
    sweeping.join(30)
    assert seen == [True]


# ------------------------------------------------------------------ a damaged state_meta page

def test_a_damaged_state_meta_page_latches_the_store(home: Path):
    """``state_meta``'s root page is overwritten under an open store; the schema stays readable."""
    with _backend(home) as handle:
        store: Any = handle
        store.state_meta.set("k", "v")
        with closing(sqlite3.connect(home / "state.db")) as conn:
            assert conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
            page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = 'state_meta'").fetchone()[0]
            size = conn.execute("PRAGMA page_size").fetchone()[0]
        with open(home / "state.db", "r+b") as file:
            file.seek((page - 1) * size)
            file.write(b"\xff" * size)
        with pytest.raises(CorruptStoreError):
            store.state_meta.get_many(("k",))
        assert store.health.storage_state() is StorageState.CORRUPT


# ------------------------------------------------------------------ append-only rows

@pytest.mark.parametrize("update", [
    *(f"UPDATE parts SET format = 'redacted', body = NULL, {change}" for change in (
        "id = 99", "audience = 'model'", "call_id = 'other'", "call_seq = 9", "tool_name = 'other'",
        "effect = 'none'")),
    "UPDATE peer_boundaries SET session_id = NULL, end_reason = 'other'",
    "UPDATE peer_boundaries SET session_id = NULL, at = 9.0",
])
def test_a_redaction_changes_no_other_field(store: SQLiteV2Store, update: str):
    with store.holder().write_txn() as conn:
        _add_chain(conn, ["s"])
        conn.execute("INSERT INTO messages(id, session_id, seq, kind, role, created_at) "
                     "VALUES (1, 's', 1, 'message', 'tool', 1.0)")
        conn.execute("INSERT INTO parts(id, message_id, ordinal, kind, format, call_id, call_seq, tool_name, effect, "
                     "body) VALUES (1, 1, 0, 'tool_result', 'text', 'c', 1, 'terminal', 'committed', 'secret')")
        conn.execute("INSERT INTO peer_boundaries(source, session_key, generation, session_id, end_reason, at) "
                     "VALUES ('cli', 'key', 1, 's', 'reset', 1.0)")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute(update)


# ------------------------------------------------------------------ session deletion

def test_deleting_a_session_deletes_its_runtime_row_only(store: SQLiteV2Store):
    with store.holder().write_txn() as conn:
        _add_chain(conn, ["gone", "kept"])
        conn.executemany("INSERT INTO session_runtime(session_id, compaction_cooldown_until, compaction_error, "
                         "viewer_closed_at, viewer_close_record, updated_at) VALUES (?, 9.0, 'error', 1.0, '{}', 1.0)",
                         [("gone",), ("kept",)])
        conn.execute("DELETE FROM sessions WHERE id = 'gone'")
        assert conn.execute("SELECT session_id FROM session_runtime").fetchall() == [("kept",)]


# ------------------------------------------------------------------ the process's budget of open readers

@pytest.fixture
def ten_stores(tmp_path: Path) -> Iterator[list[_holder.StoreHolder]]:
    with ExitStack() as opened:
        yield [opened.enter_context(closing(_holder.StoreHolder(tmp_path / str(n) / "state.db"))) for n in range(10)]


def _set_soft_nofile(monkeypatch: pytest.MonkeyPatch, soft: int) -> None:
    import resource

    monkeypatch.setattr(resource, "getrlimit", lambda _which: (soft, resource.RLIM_INFINITY))


def _open_readers(stores: list[_holder.StoreHolder]) -> list[int]:
    return [len(store._readers) for store in stores]


@pytest.mark.platforms("posix")
def test_readers_of_many_stores_share_one_process_budget(
        ten_stores: list[_holder.StoreHolder], monkeypatch: pytest.MonkeyPatch):
    _set_soft_nofile(monkeypatch, 384)                       # an eighth of it is eight readers of six descriptors
    for store in ten_stores:
        with store.read() as conn:
            conn.execute("SELECT 1")
    assert _open_readers(ten_stores) == [0, 0] + [1] * 8     # the stores read longest ago gave theirs up

    served = []

    def read_when_one_returns() -> None:
        with ten_stores[8].read(patience_s=30) as conn:
            served.append(conn.execute("SELECT 1").fetchone())

    with ExitStack() as lent:
        first = lent.enter_context(ExitStack())
        first.enter_context(ten_stores[0].read(patience_s=0))
        for store in ten_stores[1:8]:
            lent.enter_context(store.read(patience_s=0))
        with pytest.raises(sqlite3.OperationalError, match="database is locked"), ten_stores[8].read(patience_s=0):
            pass
        path = ten_stores[8].db_path
        with pytest.raises(sqlite3.OperationalError, match="process read budget exhausted"):
            _holder.StoreHolder(path, read_only=True, read_patience_s=0)
        with _backend(path.parent) as writer:                # a long read's side reader is outside the budget
            writer.ready()
            with long_read.side_reader(path, lambda: _backend(path.parent, read_only=True), lambda r: r) as side:
                assert side is not None
                with side.holder().read(patience_s=0) as conn:
                    assert conn.execute("SELECT 1").fetchone() == (1,)
        assert sum(_open_readers(ten_stores)) == 8
        waiting = threading.Thread(target=read_when_one_returns)
        waiting.start()
        first.close()
        waiting.join(30)
        assert served == [(1,)] and sum(_open_readers(ten_stores)) == 8

    _set_soft_nofile(monkeypatch, 480)                       # raised while the process runs: room for ten
    for store in ten_stores:
        with store.read():
            pass
    assert _open_readers(ten_stores) == [1] * 10


@pytest.mark.platforms("posix")
def test_reads_go_on_with_two_readers_when_no_descriptor_is_spare(
        ten_stores: list[_holder.StoreHolder], monkeypatch: pytest.MonkeyPatch):
    _set_soft_nofile(monkeypatch, 4096)
    for store in ten_stores:
        with store.read():
            pass
    assert _open_readers(ten_stores) == [1] * 10
    _set_soft_nofile(monkeypatch, 64)
    for store in ten_stores:
        with store.read(patience_s=0) as outer, store.read(patience_s=0) as inner:
            assert outer.execute("SELECT 1").fetchone() == inner.execute("SELECT 1").fetchone() == (1,)
        assert sum(_open_readers(ten_stores)) == 2


@pytest.mark.platforms("posix")
def test_the_health_probe_reads_a_healthy_store_while_every_reader_is_lent(
        ten_stores: list[_holder.StoreHolder], monkeypatch: pytest.MonkeyPatch):
    _set_soft_nofile(monkeypatch, 384)                       # room for eight readers
    opened: list[sqlite3.Connection] = []
    with ExitStack() as lent:
        for store in ten_stores[:8]:
            lent.enter_context(store.read(patience_s=0))
        _holder.add_connection_hook(opened.append)
        lent.callback(_holder.remove_connection_hook, opened.append)
        probe = _registry.probe_store(ten_stores[8].db_path)
    assert (probe.status, probe.detail) == ("ok", None)
    (reader,) = opened
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        reader.execute("SELECT 1")


def test_two_health_probes_at_once_open_one_reader_outside_the_budget_at_a_time(
        ten_stores: list[_holder.StoreHolder], monkeypatch: pytest.MonkeyPatch):
    """Each reader outside the budget stays open for a moment, so that a second one would overlap it."""
    opened: list[_holder.StoreHolder] = []
    live: set[_holder.StoreHolder] = set()
    overlapped = threading.Event()

    class Watched(_holder.StoreHolder):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if not self._budgeted:
                opened.append(self)
                live.add(self)
                if len(live) > 1:
                    overlapped.set()
                overlapped.wait(0.25)

        def close(self) -> None:
            super().close()
            live.discard(self)

    monkeypatch.setattr(_registry, "StoreHolder", Watched)
    with ThreadPoolExecutor(2) as pool:
        probes = list(pool.map(_registry.probe_store, [store.db_path for store in ten_stores[:2]]))
    assert [(probe.status, probe.detail) for probe in probes] == [("ok", None)] * 2
    assert opened and not live and not overlapped.is_set()


# ------------------------------------------------------------------ production connections

def test_a_write_and_a_read_run_on_the_production_connections(store: Any, monkeypatch: pytest.MonkeyPatch):
    """Every other test here lends the counting ``TrackedConnection``; this one runs with the seam unset."""
    monkeypatch.setattr(_holder, "_lend_factory", None)
    committed: list[str] = []
    with store.holder().write_txn() as conn:
        assert type(conn) is _holder._LentConnection
        conn.execute("INSERT INTO state_meta(key, value) VALUES ('a', '1')")
        written = conn.execute("SELECT value FROM state_meta WHERE key = 'a'")
        assert type(written) is _holder._LentCursor and written.fetchone() == ("1",)
        conn.executemany("INSERT INTO state_meta(key, value) VALUES (?, ?)", iter([("b", "2"), ("c", "3")]))
        with pytest.raises(AttributeError):
            conn.commit()
        conn.after_commit(lambda: committed.append("ran"))
    assert type(conn) is _holder._WriteConnection and committed == ["ran"]
    assert store.state_meta.get_many(("a", "b", "c")) == ("1", "2", "3")
