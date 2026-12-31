"""``open_long_read`` serves a long read of a writable store from a side read-only handle on the store's file, so the
read never waits on the writer mutex, and falls back to the store's own handle where a side reader is unsafe (a
DELETE-journal store, a file replaced since its holder opened it or while the side reader opened, too few spare descriptors for it and every side
reader still opening, four side readers already open on the file) or cannot open, in which case its slot frees before
the fallback read. Its side reader never runs the schema-drift probe and never records a failed open as the store's
init error, and a closed handle gets no side reader."""

from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import os
import sqlite3
import threading

import hermes_yaml as yaml
import pytest

import persistence_assembly
import storage_user_copy
from hermes_cli.sqlite_safe_read import has_live_connection
from persistence.conversation.sessions import SessionQuery, SessionWindow
from persistence.core.errors import PersistenceError
from persistence.sqlite import _registry
from persistence.sqlite._state import readpool
from persistence_assembly import open_long_read, open_persistence, profile_scope
from tests.fixtures.storage_holder import (
    count_reader_opens,
    holder_type,
    long_reads_held,
    raw_holder,
    while_writer_mutex_held,
)
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def store(tmp_path, monkeypatch):
    db = _open_store(tmp_path, monkeypatch)
    try:
        yield db
    finally:
        db.close()


def _open_store(tmp_path, monkeypatch, *, journal_mode=None):
    home = tmp_path / "hermes-home"
    home.mkdir()
    if journal_mode is not None:
        (home / "config.yaml").write_text(yaml.safe_dump({"database": {"journal_mode": journal_mode}}),
                                          encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    db = open_persistence(profile_scope(home=home), eager=True)
    seed_session(db, "s1", "cli")
    return db


@pytest.mark.requires_wal
def test_a_long_read_does_not_wait_for_the_held_writer_mutex(store, monkeypatch):
    def long_read():
        with open_long_read(store) as reader:
            assert reader is not store
            assert reader.sessions.first_session_started_at() is not None

    while_writer_mutex_held(store, monkeypatch, long_read)


@pytest.mark.requires_wal
def test_low_descriptor_headroom_yields_the_store_without_opening_a_reader(store, monkeypatch):
    opens = count_reader_opens(monkeypatch)
    monkeypatch.setattr(readpool, "_fd_usage_cache", (0.0, None))
    monkeypatch.setattr(readpool, "_open_fd_count", lambda: 100)
    monkeypatch.setattr(readpool, "_reclaim_idle_read_conn_anywhere", lambda: False)

    # One descriptor above the read pool's reserve: enough for the pool, not for a side reader's spare.
    monkeypatch.setattr(readpool, "_fd_soft_limit", lambda: 100 + readpool._FD_HEADROOM_RESERVE + 1)
    assert readpool._fd_headroom_ok(fresh=True)
    with open_long_read(store) as reader:
        assert reader is store
        assert reader.sessions.first_session_started_at() is not None
    assert opens == []

    monkeypatch.setattr(readpool, "_fd_soft_limit", lambda: 100 + readpool._FD_HEADROOM_RESERVE + 2)
    with open_long_read(store) as reader:
        assert reader is not store
    assert len(opens) == 1
    assert long_reads_held(store) == 0


def test_a_delete_journal_store_yields_the_store(tmp_path, monkeypatch):
    db = _open_store(tmp_path, monkeypatch, journal_mode="delete")
    try:
        assert raw_holder(db)._wal_active is False
        opens = count_reader_opens(monkeypatch)
        with open_long_read(db) as reader:
            assert reader is db
            assert reader.sessions.first_session_started_at() is not None
        assert opens == []
    finally:
        db.close()


@pytest.mark.requires_wal
def test_a_fifth_concurrent_long_read_yields_the_store_until_a_slot_frees(store):
    first = contextlib.ExitStack()
    with contextlib.ExitStack() as others:
        readers = [first.enter_context(open_long_read(store))]
        readers += [others.enter_context(open_long_read(store)) for _ in range(3)]
        assert all(reader is not store for reader in readers)
        assert len({id(reader) for reader in readers}) == 4
        with open_long_read(store) as fifth:
            assert fifth is store
        first.close()
        with open_long_read(store) as again:
            assert again is not store
    assert long_reads_held(store) == 0


@pytest.mark.requires_wal
def test_a_failed_side_reader_open_yields_the_store_and_keeps_the_last_init_error(store, monkeypatch):
    monkeypatch.setattr(storage_user_copy, "_last_init_error", "earlier: the real cause")

    def fail_connect(self, timeout):
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(holder_type(), "_connect_read_only", fail_connect)
    with open_long_read(store) as reader:
        assert reader is store
        assert reader.sessions.first_session_started_at() is not None
    assert storage_user_copy.get_last_init_error() == "earlier: the real cause"
    assert long_reads_held(store) == 0

    # Control: a default reader's failed open does record it.
    path = persistence_assembly.store_location(store.scope)
    assert path is not None
    with pytest.raises(PersistenceError), persistence_assembly.open_persistence_reader(path) as default_reader:
        default_reader.ready()
    assert "unable to open database file" in (storage_user_copy.get_last_init_error() or "")


@pytest.mark.requires_wal
def test_a_long_read_skips_the_schema_drift_probe(store, monkeypatch):
    from persistence.sqlite import _holder

    probes = []
    real_probe = _holder.declared_schema_drift
    monkeypatch.setattr(_holder, "declared_schema_drift", lambda *a, **k: probes.append(a) or real_probe(*a, **k))
    with open_long_read(store) as reader:
        assert reader is not store
        assert reader.sessions.first_session_started_at() is not None
    assert probes == []


@pytest.mark.requires_wal
def test_an_error_raised_in_the_long_read_body_propagates_and_frees_the_reader_and_slot(store, monkeypatch):
    opens = count_reader_opens(monkeypatch)
    with pytest.raises(sqlite3.OperationalError, match="caller body failed"), open_long_read(store) as reader:
        assert reader is not store
        side = raw_holder(reader)
        raise sqlite3.OperationalError("caller body failed")
    assert len(opens) == 1
    assert side._conn is None
    assert long_reads_held(store) == 0


@pytest.mark.requires_wal
def test_a_burst_of_long_reads_never_opens_side_readers_into_the_descriptor_reserve(store, monkeypatch):
    base, open_readers, peaks, refusals, lock = 100, [], [], [], threading.Lock()
    rest_refused = threading.Event()
    real_open, real_admit = persistence_assembly.open_persistence_reader, readpool._PathReadBudget.admit_long_read

    def counted_admit(budget):
        admitted = real_admit(budget)
        if not admitted:
            with lock:
                refusals.append(budget)
                if len(refusals) == 3:
                    rest_refused.set()
        return admitted

    @contextlib.contextmanager
    def slow_counted_open(*args, **kwargs):
        rest_refused.wait(10)  # the rest of the burst asks for a slot while this reader is still opening
        with real_open(*args, **kwargs) as reader:
            with lock:
                open_readers.append(reader)
                peaks.append(len(open_readers))
            try:
                yield reader
            finally:
                with lock:
                    open_readers.remove(reader)

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", slow_counted_open)
    monkeypatch.setattr(readpool._PathReadBudget, "admit_long_read", counted_admit)
    monkeypatch.setattr(readpool, "_open_fd_count", lambda: base + readpool._LONG_READ_FDS * len(open_readers))
    soft = base + readpool._FD_HEADROOM_RESERVE + readpool._LONG_READ_FDS
    monkeypatch.setattr(readpool, "_fd_soft_limit", lambda: soft)
    monkeypatch.setattr(readpool, "_reclaim_idle_read_conn_anywhere", lambda: False)

    inside, sides, errors = threading.Barrier(4, timeout=10), [], []

    def long_read():
        try:
            with open_long_read(store) as reader:
                with lock:
                    sides.append(reader is not store)
                inside.wait()
        except BaseException as exc:  # surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=long_read) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert errors == []
    assert sorted(sides) == [False, False, False, True]
    assert max(peaks) == 1 and len(refusals) == 3
    assert soft - (base + readpool._LONG_READ_FDS * max(peaks)) >= readpool._FD_HEADROOM_RESERVE
    assert long_reads_held(store) == 0
    assert readpool._long_reads_opening == 0


@pytest.mark.requires_wal
def test_a_failed_side_reader_open_frees_its_slot_before_the_fallback_read(store, monkeypatch):
    real_connect = holder_type()._connect_read_only
    failures = [sqlite3.OperationalError("unable to open database file")]

    def fail_once(self, timeout):
        if failures:
            raise failures.pop()
        return real_connect(self, timeout)

    monkeypatch.setattr(holder_type(), "_connect_read_only", fail_once)
    with open_long_read(store) as fallback:
        assert fallback is store
        assert failures == []
        assert long_reads_held(store) == 0
        with contextlib.ExitStack() as others:
            readers = [others.enter_context(open_long_read(store)) for _ in range(4)]
            assert all(reader is not store for reader in readers)
            assert long_reads_held(store) == 4
        assert fallback.sessions.first_session_started_at() is not None
    assert long_reads_held(store) == 0


@pytest.mark.requires_wal
def test_a_closed_handle_gets_no_side_reader_while_a_peer_holds_the_store_open(tmp_path, monkeypatch):
    db = _open_store(tmp_path, monkeypatch)
    peer = open_persistence(db.scope, eager=True)
    try:
        path = persistence_assembly.store_location(db.scope)
        assert path is not None
        opens = count_reader_opens(monkeypatch)
        db.close()
        assert _registry.wal_active(path)
        with pytest.raises(RuntimeError, match="used after close"):
            db.ready()
        with pytest.raises(RuntimeError, match="used after close"), open_long_read(db):
            pass
        assert opens == []
    finally:
        peer.close()


@pytest.mark.requires_wal
@pytest.mark.platforms("posix")
def test_a_store_file_replaced_by_a_delete_journal_file_gets_no_side_reader(store, tmp_path, monkeypatch):
    path = persistence_assembly.store_location(store.scope)
    assert path is not None and _registry.wal_active(path)
    replacement = tmp_path / "replacement.db"
    conn = sqlite3.connect(replacement)
    try:
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete"
        conn.execute("CREATE TABLE t (x)")
        conn.commit()
    finally:
        conn.close()
    os.replace(replacement, path)

    opens = count_reader_opens(monkeypatch)
    assert not _registry.wal_active(path)
    with open_long_read(store) as reader:
        assert reader is store
    assert opens == []


@pytest.mark.requires_wal
@pytest.mark.platforms("posix")
def test_a_store_file_replaced_while_the_side_reader_opens_yields_the_store(store, tmp_path, monkeypatch):
    path = persistence_assembly.store_location(store.scope)
    assert path is not None and _registry.wal_active(path)
    other_home = tmp_path / "other-home"
    other_home.mkdir()
    other = open_persistence(profile_scope(home=other_home), eager=True)
    seed_session(other, "other", "cli")
    other.close()
    holder = raw_holder(store)
    with holder._lock:
        assert holder._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0

    opens = count_reader_opens(monkeypatch)
    counting_open, side_readers = persistence_assembly.open_persistence_reader, []
    holder_cls = type(holder)
    real_record = holder_cls._record_db_file_identity
    restored = False

    def record_after_restore(self):
        nonlocal restored
        if self.read_only and not restored and (tmp_path / "original.db").exists():
            os.replace(tmp_path / "original.db", path)
            restored = True
        return real_record(self)

    monkeypatch.setattr(holder_cls, "_record_db_file_identity", record_after_restore)

    @contextlib.contextmanager
    def open_while_replaced(*args, **kwargs):
        os.link(path, tmp_path / "original.db")
        os.replace(other_home / "state.db", path)
        with counting_open(*args, **kwargs) as reader:
            reader.ready()
            side_readers.append(reader)
            yield reader

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", open_while_replaced)
    with open_long_read(store) as reader:
        assert restored
        assert _registry.wal_active(path)
        assert reader is store
        assert long_reads_held(store) == 0
        assert reader.sessions.get("s1") is not None
        assert reader.sessions.get("other") is None
    assert len(opens) == 1 and len(side_readers) == 1
    with pytest.raises(RuntimeError, match="used after close"):
        side_readers[0].require_open()
    assert long_reads_held(store) == 0
    assert readpool._long_reads_opening == 0


@pytest.mark.requires_wal
def test_project_waiter_can_read_before_failed_leader_releases_its_slot(store):
    started, release = threading.Event(), threading.Event()
    query, window = SessionQuery(), SessionWindow(limit=10)
    scans = []

    def read(*, fail=False):
        with open_long_read(store, patience_s=0.05) as reader:
            assert reader is not store

            def scan():
                if fail:
                    started.set()
                    assert release.wait(30)
                    raise ValueError("interrupted scan")
                rows = reader.sessions.list_project_sessions(query, window, include_preview=False)
                scans.append(rows)
                return rows

            return persistence_assembly.reuse_project_rows(reader, (query, window), scan)

    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(copy_context().run, read, fail=True)
        try:
            assert started.wait(10)
            result = pool.submit(copy_context().run, read).result(timeout=10)
            assert [r["id"] for r in result] == ["s1"]
            assert long_reads_held(store) == 1
        finally:
            release.set()
        with pytest.raises(ValueError, match="interrupted scan"):
            leader.result()
    assert long_reads_held(store) == 0
    # The timed-out reader did not publish over the leader. A fresh scan can now be shared.
    assert read() == read() == result
    assert len(scans) == 2


def test_profile_observers_are_bounded_and_release_read_permits(tmp_path, request):
    request.addfinalizer(lambda: persistence_assembly.close_stores_under(tmp_path))
    query, window = SessionQuery(), SessionWindow(limit=10)

    def read(home):
        with persistence_assembly.open_persistence_reader(home / "state.db") as reader:
            reader.ready()
            holder = raw_holder(reader)
            assert holder.read_only
            rows = persistence_assembly.reuse_project_rows(
                reader, (query, window),
                lambda: reader.sessions.list_project_sessions(query, window, include_preview=False),
            )
            assert [r["id"] for r in rows] == [home.name]
            return holder._read_budget

    def available(budget):
        permits = 0
        try:
            while budget.permits.acquire(blocking=False):
                permits += 1
            return permits
        finally:
            for _ in range(permits):
                budget.permits.release()

    homes = [tmp_path / f"reader-{i}" for i in range(6)]
    budgets = []
    for home in homes:
        home.mkdir()
        with open_persistence(profile_scope(home=home)) as db:
            seed_session(db, home.name, "desktop")
        budgets.append(read(home))
    # Earlier profiles were evicted, recent profiles keep one observer each across RPCs.
    capacity = readpool._READ_POOL_MAX
    assert available(budgets[0]) == capacity
    assert not has_live_connection(homes[0] / "state.db")
    assert available(budgets[-1]) == capacity - 1
    assert read(homes[-1]) is budgets[-1]
    assert available(budgets[-1]) == capacity - 1
    persistence_assembly.close_stores_under(homes[-1])
    assert available(budgets[-1]) == capacity
    assert available(budgets[-2]) == capacity - 1
    assert not has_live_connection(homes[-1] / "state.db")
    assert has_live_connection(homes[-2] / "state.db")
    persistence_assembly.close_all_stores()
    assert all(available(budget) == capacity for budget in budgets)
    assert not any(has_live_connection(home / "state.db") for home in homes)


def test_profile_observer_rejects_a_swap_restored_before_stat(tmp_path, request, monkeypatch):
    request.addfinalizer(lambda: persistence_assembly.close_stores_under(tmp_path))
    home, replacement = tmp_path / "original", tmp_path / "temporary"
    for target in (home, replacement):
        target.mkdir()
        with open_persistence(profile_scope(home=target)) as db:
            seed_session(db, target.name, "desktop")

    query, window = SessionQuery(), SessionWindow(limit=10)
    with persistence_assembly.open_persistence_reader(home / "state.db") as reader:
        reader.ready()
        holder = raw_holder(reader)
        connect = holder._connect_read_only
        opened = []

        def open_during_swap(timeout):
            # Only the observer open sees the replacement. Windows cannot rename an
            # open database, so switch the lookup during the real SQLite open instead.
            with monkeypatch.context() as swap:
                swap.setattr(holder, "db_path", replacement / "state.db")
                conn = connect(timeout=timeout)
            opened.append(conn)
            return conn

        monkeypatch.setattr(holder, "_connect_read_only", open_during_swap)
        rows = persistence_assembly.reuse_project_rows(
            reader, (query, window),
            lambda: reader.sessions.list_project_sessions(query, window, include_preview=False),
        )
        assert [row["id"] for row in rows] == ["original"]
        assert opened
        with pytest.raises(sqlite3.ProgrammingError):
            opened[0].execute("SELECT 1")
    assert not has_live_connection(replacement / "state.db")


@pytest.mark.platforms("posix")
def test_secondary_project_listing_does_not_follow_a_replaced_file(tmp_path, request):
    """POSIX can replace an open database. An observer of the old inode cannot validate the new listing."""
    request.addfinalizer(lambda: persistence_assembly.close_stores_under(tmp_path))
    home, replacement = tmp_path / "first", tmp_path / "second"
    for target in (home, replacement):
        target.mkdir()
        (target / "config.yaml").write_text("database:\n  journal_mode: delete\n", encoding="utf-8")
        with open_persistence(profile_scope(home=target)) as db:
            seed_session(db, target.name, "desktop")

    def listing():
        query, window = SessionQuery(), SessionWindow(limit=10)
        with persistence_assembly.open_persistence_reader(home / "state.db") as reader:
            reader.ready()
            return persistence_assembly.reuse_project_rows(
                reader, (query, window),
                lambda: reader.sessions.list_project_sessions(query, window, include_preview=False),
            )

    assert [row["id"] for row in listing()] == ["first"]
    os.replace(replacement / "state.db", home / "state.db")
    assert [row["id"] for row in listing()] == ["second"]
