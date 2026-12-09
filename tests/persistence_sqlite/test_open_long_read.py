"""``open_long_read`` serves a long read of a writable store from a side read-only handle on the store's file, so the
read never waits on the writer mutex, and falls back to the store's own handle where a side reader is unsafe (a
DELETE-journal store, too few spare descriptors, four side readers already open on the file) or cannot open. Its
side reader never runs the schema-drift probe and never records a failed open as the store's init error."""

from __future__ import annotations

import contextlib
import sqlite3
import threading

import hermes_yaml as yaml
import pytest

import persistence_assembly
import storage_user_copy
from persistence.core.errors import PersistenceError
from persistence.sqlite._state import readpool
from persistence_assembly import open_long_read, open_persistence, profile_scope
from tests.fixtures.storage_holder import holder_type, raw_holder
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


def _long_reads_held(db) -> int:
    path = persistence_assembly.store_location(db.scope)
    assert path is not None
    return readpool._read_budget_for(path).long_reads()


def _count_reader_opens(monkeypatch):
    opens = []
    real = persistence_assembly.open_persistence_reader

    def counting(*args, **kwargs):
        opens.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", counting)
    return opens


@pytest.mark.requires_wal
def test_a_long_read_does_not_wait_for_the_held_writer_mutex(store, monkeypatch):
    holder = raw_holder(store)
    monkeypatch.setattr(holder, "_checkout_read_conn", lambda: None)
    held, read_done, timed_out = threading.Event(), threading.Event(), threading.Event()

    def hold_writer():
        with holder._lock:
            held.set()
            if not read_done.wait(10):
                timed_out.set()

    writer = threading.Thread(target=hold_writer, daemon=True)
    writer.start()
    try:
        assert held.wait(10)
        with open_long_read(store) as reader:
            assert reader is not store
            assert reader.sessions.first_session_started_at() is not None
    finally:
        read_done.set()
        writer.join(10)
    assert not timed_out.is_set(), "the long read waited for the writer mutex"


@pytest.mark.requires_wal
def test_low_descriptor_headroom_yields_the_store_without_opening_a_reader(store, monkeypatch):
    opens = _count_reader_opens(monkeypatch)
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
    assert _long_reads_held(store) == 0


def test_a_delete_journal_store_yields_the_store(tmp_path, monkeypatch):
    db = _open_store(tmp_path, monkeypatch, journal_mode="delete")
    try:
        assert raw_holder(db)._wal_active is False
        opens = _count_reader_opens(monkeypatch)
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
    assert _long_reads_held(store) == 0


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
    assert _long_reads_held(store) == 0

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
        side = raw_holder(reader)
        assert side._check_drift is False
        assert side._record_init_error is False
    assert probes == []


@pytest.mark.requires_wal
def test_an_error_raised_in_the_long_read_body_propagates_and_frees_the_reader_and_slot(store, monkeypatch):
    opens = _count_reader_opens(monkeypatch)
    with pytest.raises(sqlite3.OperationalError, match="caller body failed"), open_long_read(store) as reader:
        assert reader is not store
        side = raw_holder(reader)
        raise sqlite3.OperationalError("caller body failed")
    assert len(opens) == 1
    assert side._conn is None
    assert _long_reads_held(store) == 0
