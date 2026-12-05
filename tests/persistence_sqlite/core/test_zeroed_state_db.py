"""#68474 hardening: zeroed state.db detection + quarantine."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from persistence.sqlite._state import dbfile as dbfile_module
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import create_session


def test_is_zeroed_state_db_and_quarantine(tmp_path):
    db = tmp_path / "state.db"
    db.write_bytes(bytes(1024))
    assert dbfile_module.is_zeroed_state_db(db) is True

    q = dbfile_module.quarantine_invalid_state_db(db)
    assert q is not None
    assert q.exists()
    assert not db.exists()
    assert q.read_bytes() == bytes(1024)


def test_the_backend_and_the_backup_share_one_zeroed_file_detector():
    import hermes_cli.backup
    import sqlite_support

    assert dbfile_module.is_zeroed_sqlite_file is hermes_cli.backup.is_zeroed_sqlite_file
    assert hermes_cli.backup.is_zeroed_sqlite_file is sqlite_support.is_zeroed_sqlite_file


@pytest.mark.skipif(not hasattr(__import__("os"), "mkfifo"), reason="POSIX only")
def test_is_zeroed_never_probes_special_files(tmp_path):
    """A FIFO at the state.db path must be rejected without any blocking read.

    Opening a FIFO for reading blocks until a writer appears; the zeroed
    probe must classify on file type alone (#98017 review, P2).
    """
    import os

    from hermes_cli.backup import is_zeroed_sqlite_file

    fifo = tmp_path / "state.db"
    os.mkfifo(fifo)
    # Would hang forever before the regular-file guard if either probe
    # attempted open()+read on the FIFO.
    assert is_zeroed_sqlite_file(fifo) is False
    assert dbfile_module.is_zeroed_state_db(fifo) is False


def test_holder_opens_fresh_after_zeroed_quarantine(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = tmp_path / "state.db"
    db.write_bytes(bytes(4096))

    store = StoreHolder(db)
    try:
        # Fresh DB should open and accept schema
        assert db.exists()
        assert not dbfile_module.is_zeroed_state_db(db)
        # Quarantine retained
        backups = list(tmp_path.glob("state.db.zeroed-*.bak"))
        assert len(backups) == 1
        assert backups[0].stat().st_size == 4096
    finally:
        store.close()


def test_holder_quarantines_page_zero_clobber_before_open(tmp_path, monkeypatch):
    """#102198: preserve a non-SQLite page 0 instead of opening degraded."""
    import sqlite3

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = tmp_path / "state.db"
    clobbered = (b"bg_032237_0e4ce7A" * 256)[:4096]
    db.write_bytes(clobbered)
    (tmp_path / "state.db-wal").write_bytes(b"wal evidence")
    (tmp_path / "state.db-shm").write_bytes(b"shm evidence")

    assert dbfile_module.has_invalid_sqlite_header_preopen(db) is True
    assert dbfile_module.is_zeroed_state_db(db) is False

    store = StoreHolder(db)
    try:
        backups = list(tmp_path.glob("state.db.notadb-*.bak"))
        assert len(backups) == 1
        assert backups[0].read_bytes() == clobbered
        assert Path(str(backups[0]) + "-wal").read_bytes() == b"wal evidence"
        assert Path(str(backups[0]) + "-shm").read_bytes() == b"shm evidence"
        assert db.read_bytes().startswith(b"SQLite format 3\x00")
        create_session(store, "after-quarantine", "test")
    finally:
        store.close()

    conn = sqlite3.connect(str(db))
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        conn.close()


def test_is_zeroed_state_db_zero_byte_quarantine(tmp_path, monkeypatch):
    """#97568: a 0-byte file must be detected as zeroed and quarantined."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = tmp_path / "state.db"
    db.write_bytes(b"")  # 0-byte truncated file
    assert dbfile_module.is_zeroed_state_db(db) is True

    store = StoreHolder(db)
    try:
        # Fresh DB should open and accept schema
        assert db.exists()
        assert not dbfile_module.is_zeroed_state_db(db)
        # Quarantine retained for the 0-byte file
        backups = list(tmp_path.glob("state.db.zeroed-*.bak"))
        assert len(backups) == 1
        assert backups[0].stat().st_size == 0
        # Check store provenance was recorded in state_meta
        row_instance = store._conn.execute(
            "SELECT value FROM state_meta WHERE key = 'store_instance_id'"
        ).fetchone()
        row_created = store._conn.execute(
            "SELECT value FROM state_meta WHERE key = 'store_created_at_utc'"
        ).fetchone()
        assert row_instance is not None and row_instance[0]
        assert row_created is not None and row_created[0]
    finally:
        store.close()


def test_concurrent_quarantine_no_clobber(tmp_path):
    """#68805: two concurrent startups must not race on quarantine.

    Without the cross-process lock, the second process could move its
    newly-created empty DB over the first process's quarantine backup,
    erasing the original damaged-file evidence. With the lock, the
    second process re-checks under the lock, finds the file no longer
    zeroed (or gone), and returns without clobbering.
    """
    import threading
    import sqlite3

    db = tmp_path / "state.db"
    db.write_bytes(bytes(4096))  # zeroed (all-NUL) 4 KB file

    results: list = [None, None]
    errors: list = [None, None]

    def worker(idx):
        try:
            # Each worker opens its own store holder on the same path.
            # The first one quarantines the zeroed file and creates a
            # fresh DB. The second one should find a valid DB (or no
            # file) under the lock and NOT clobber the quarantine.
            store = StoreHolder(db)
            try:
                results[idx] = "ok"
            finally:
                store.close()
        except Exception as exc:
            errors[idx] = exc

    t1 = threading.Thread(target=worker, args=(0,))
    t2 = threading.Thread(target=worker, args=(1,))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    # Both workers should complete without error
    assert errors[0] is None, f"Worker 0 raised: {errors[0]}"
    assert errors[1] is None, f"Worker 1 raised: {errors[1]}"

    # The quarantine backup must survive: exactly one .bak file with
    # the original 4096 zeroed bytes.
    backups = list(tmp_path.glob("state.db.zeroed-*.bak"))
    assert len(backups) >= 1, "At least one quarantine backup must exist"
    for bak in backups:
        assert bak.stat().st_size == 4096, (
            f"Quarantine backup {bak} was clobbered: "
            f"expected 4096 bytes, got {bak.stat().st_size}"
        )

    # The live state.db must be a valid (non-zeroed) SQLite database
    assert db.exists()
    assert not dbfile_module.is_zeroed_state_db(db)
    conn = sqlite3.connect(str(db))
    conn.execute("SELECT 1")
    conn.close()


def test_quarantine_fails_closed_when_lock_held(tmp_path):
    """#68805 review: when the cross-process lock cannot be acquired within
    the timeout, quarantine must FAIL CLOSED: return None without moving
    the file. A fail-open fallback would let a slow/paused startup that
    still owns the lock race with the fallback's re-check + rename.
    """
    import platform
    import threading

    db = tmp_path / "state.db"
    db.write_bytes(bytes(4096))  # zeroed (all-NUL) 4 KB file

    lock_path = db.with_name(db.name + ".quarantine.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    # Hold the cross-process lock from a background thread so the main
    # thread's quarantine attempt cannot acquire it.
    lock_held = threading.Event()
    release_lock = threading.Event()

    def hold_lock():
        handle = lock_path.open("a+b")
        try:
            if platform.system() == "Windows":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_held.set()
            release_lock.wait(timeout=15)
            if platform.system() == "Windows":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            lock_held.clear()
        finally:
            handle.close()

    holder = threading.Thread(target=hold_lock)
    holder.start()
    assert lock_held.wait(timeout=5), "Background thread failed to acquire lock"

    # Reduce the quarantine lock timeout to keep the test fast. We patch
    # the deadline by calling quarantine directly: it uses a 5s timeout,
    # but we only need to verify it returns None without moving the file.
    result = dbfile_module.quarantine_invalid_state_db(db)

    # Must fail closed: return None without moving the zeroed file
    assert result is None, (
        f"quarantine_invalid_state_db returned {result}: expected None "
        f"(fail-closed when lock is held)"
    )
    assert db.exists(), "Zeroed state.db was moved despite lock being held"
    assert dbfile_module.is_zeroed_state_db(db), "File should still be zeroed (not moved)"

    # Release the lock so the background thread can exit cleanly
    release_lock.set()
    holder.join(timeout=5)


def test_concurrent_openers_zero_byte_startup_serialization(tmp_path, monkeypatch):
    """#97580: Verify that two concurrent store holder openers on a non-existent
    database serialize through the startup lock, avoid racing on the initial
    0-byte creation window, and do not falsely quarantine each other's live file.
    """
    import threading

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = tmp_path / "state.db"

    errors = [None, None]
    results = [None, None]

    def worker(idx):
        try:
            store = StoreHolder(db)
            try:
                # Confirm schema is active
                row = store._conn.execute("SELECT 1").fetchone()
                assert row[0] == 1
                results[idx] = "ok"
            finally:
                store.close()
        except Exception as exc:
            errors[idx] = exc

    t1 = threading.Thread(target=worker, args=(0,))
    t2 = threading.Thread(target=worker, args=(1,))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert errors[0] is None, f"Opener 0 failed: {errors[0]}"
    assert errors[1] is None, f"Opener 1 failed: {errors[1]}"
    assert results[0] == "ok"
    assert results[1] == "ok"

    # No spurious quarantine backups should have been created
    backups = list(tmp_path.glob("state.db.zeroed-*.bak"))
    assert len(backups) == 0, f"Expected 0 quarantine backups, got: {backups}"
    assert db.exists()
    assert not dbfile_module.is_zeroed_state_db(db)


def test_live_connection_0_byte_not_quarantined_in_process(tmp_path, monkeypatch):
    """#97580: A live 0-byte connection tracked in this process must not be
    quarantined by is_zeroed_state_db / a store holder open.
    """
    from hermes_cli.sqlite_safe_read import connect_tracked

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = tmp_path / "state.db"

    # Create a live tracked 0-byte connection
    conn = connect_tracked(str(db))
    try:
        assert db.exists() and db.stat().st_size == 0
        # is_zeroed_state_db must recognize the live connection and refuse to declare it zeroed
        assert dbfile_module.is_zeroed_state_db(db) is False

        # A store holder open must not quarantine this live file
        store = StoreHolder(db)
        try:
            backups = list(tmp_path.glob("state.db.zeroed-*.bak"))
            assert len(backups) == 0, f"Spurious quarantine occurred: {backups}"
        finally:
            store.close()

        # The original connection can still write safely
        conn.execute("CREATE TABLE live_check (id INTEGER)")
        conn.commit()
    finally:
        conn.close()


def _fast_lock_windows(monkeypatch, on_holder_miss=None):
    """Patch both lock namespaces to short timeouts + count acquisitions.

    Production code reads quarantine_cross_process_lock from two module
    globals (the holder re-imports it alongside dbfile's own uses), so both
    bindings must be patched for the counts to be complete. A caller-supplied
    ``timeout`` is preserved so the production probe can still go non-blocking.
    ``on_holder_miss`` fires once the holder-namespace lock wait has timed out,
    so a test's lock owner can act on that condition instead of a timer.
    Returns ``calls`` recording per-namespace lock attempts.
    """
    import contextlib

    from persistence.sqlite import _holder as holder_mod

    calls = {"holder": 0, "dbfile": 0}

    def _wrap(module_ns, key, on_miss=None):
        orig = getattr(module_ns, key)
        bucket = "holder" if module_ns is holder_mod else "dbfile"

        @contextlib.contextmanager
        def _patched(path, timeout=0.3):
            calls[bucket] += 1
            with orig(path, timeout=timeout) as acquired:
                if not acquired and on_miss is not None:
                    on_miss()
                yield acquired

        monkeypatch.setattr(module_ns, key, _patched)

    _wrap(holder_mod, "quarantine_cross_process_lock", on_holder_miss)
    _wrap(dbfile_module, "quarantine_cross_process_lock")
    # raising=False: on unfixed base code the constant does not exist yet,
    # so the red-run failure must come from behavior assertions, not setup.
    monkeypatch.setattr(holder_mod, "_QUARANTINE_CONTENTION_WAIT_S", 0.3, raising=False)
    return calls


def _hold_quarantine_lock(db, hold_started, release):
    """Background holder: takes the quarantine lock and holds it until ``release`` is set."""
    import fcntl

    lock_path = db.with_name(db.name + ".quarantine.lock")
    handle = lock_path.open("a+b")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    hold_started.set()
    release.wait(timeout=15)
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    handle.close()


def _start_lock_holder(db):
    """Thread holding state.db.quarantine.lock until the returned ``release`` Event is set."""
    import threading

    hold_started = threading.Event()
    release = threading.Event()
    holder = threading.Thread(
        target=_hold_quarantine_lock, args=(db, hold_started, release), daemon=True)
    holder.start()
    assert hold_started.wait(timeout=5), "holder failed to take the lock"
    return holder, release


def _stop_lock_holder(holder, release):
    release.set()
    holder.join(timeout=5)


@pytest.mark.platforms("posix")
def test_quarantine_lock_contention_single_wait_and_honest_error(tmp_path, monkeypatch):
    """#126773: a loser that misses the startup quarantine lock must not
    re-enter the quarantine path (a second full lock wait), and any failure
    must name lock contention — not "could not be moved aside"."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    calls = _fast_lock_windows(monkeypatch)

    db = tmp_path / "state.db"
    db.write_bytes(bytes(4096))

    # The owner never delivers a fresh db within the window: the loser must
    # give up with the contention error after ONE lock wait + ONE poll window.
    holder, release = _start_lock_holder(db)
    started = time.monotonic()
    try:
        with pytest.raises(sqlite3.DatabaseError) as excinfo:
            StoreHolder(db)
        elapsed = time.monotonic() - started
        # Old code: outer 5s lock wait + a SECOND 5s wait inside
        # quarantine_invalid_state_db (>10s). Fixed: one lock wait + one
        # bounded poll for the winner's fresh db.
        assert elapsed < 3.0, (
            f"startup took {elapsed:.1f}s — the second quarantine lock wait "
            f"is back (lock calls: {calls})")
        # Exactly ONE lock acquisition (the startup lock); the quarantine
        # path is never entered on contention.
        assert calls["holder"] == 1 and calls["dbfile"] == 0, calls
        # The error names the real cause:
        msg = str(excinfo.value)
        assert "held by another process" in msg, msg
        assert "could not be moved aside" not in msg, msg
    finally:
        _stop_lock_holder(holder, release)


@pytest.mark.platforms("posix")
def test_quarantine_lock_contention_winner_delivers_connects_clean(tmp_path, monkeypatch):
    """#126773 normal case: when the lock owner quarantines the invalid file
    and lays down a fresh db, the waiting loser connects cleanly instead of
    failing or quarantining itself."""
    import fcntl
    import threading

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    db = tmp_path / "state.db"
    db.write_bytes(bytes(4096))

    loser_missed_lock = threading.Event()
    winner_errors = []

    def winner():
        # The owner acts only once the loser has timed out on the startup lock
        # (signalled by the patched lock), so no timer is needed to order them.
        try:
            lock_path = db.with_name(db.name + ".quarantine.lock")
            handle = lock_path.open("a+b")
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            hold_started.set()
            if not loser_missed_lock.wait(timeout=5):
                winner_errors.append("loser never timed out on the startup lock")
                return
            db.rename(db.with_name("state.db.winner-sim.bak"))
            fresh = sqlite3.connect(db)
            fresh.execute("CREATE TABLE marker (x INTEGER)")
            fresh.commit()
            fresh.close()
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
        except Exception as exc:  # surfaced to the main thread below
            winner_errors.append(repr(exc))
        finally:
            release.set()

    calls = _fast_lock_windows(monkeypatch, on_holder_miss=loser_missed_lock.set)
    hold_started = threading.Event()
    release = threading.Event()
    holder = threading.Thread(target=winner, daemon=True)
    holder.start()
    assert hold_started.wait(timeout=5), "winner failed to take the lock"

    started = time.monotonic()
    store = StoreHolder(db)
    elapsed = time.monotonic() - started
    try:
        assert release.wait(timeout=5), "winner thread did not finish"
        holder.join(timeout=5)
        assert not winner_errors, winner_errors
        assert elapsed < 3.0, f"loser waited {elapsed:.1f}s — double wait is back"
        assert calls["holder"] == 1 and calls["dbfile"] == 0, calls
        assert not list(tmp_path.glob("state.db.zeroed-*.bak")), (
            "loser quarantined the file itself instead of waiting for the winner")
        assert db.exists()
    finally:
        _stop_lock_holder(holder, release)
        store.close()


@pytest.mark.platforms("posix")
def test_quarantine_error_names_contention_vs_move_failure(tmp_path, monkeypatch):
    """#126773: _handle_quarantine_if_invalid distinguishes a held lock (probe
    fails -> contention message) from a genuine rename failure (lock free ->
    the original "could not be moved aside" message)."""
    from persistence.sqlite import _holder as holder_mod

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _fast_lock_windows(monkeypatch)

    db = tmp_path / "state.db"
    db.write_bytes(bytes(4096))

    store = StoreHolder.__new__(StoreHolder)
    store.db_path = db

    # (a) lock held elsewhere -> contention message.
    holder, release = _start_lock_holder(db)
    try:
        with pytest.raises(sqlite3.DatabaseError) as excinfo:
            store._handle_quarantine_if_invalid(already_locked=False)
        assert "held by another process" in str(excinfo.value), str(excinfo.value)
    finally:
        _stop_lock_holder(holder, release)

    # (b) lock free but quarantine reports no path -> rename failure message.
    monkeypatch.setattr(holder_mod, "quarantine_invalid_state_db", lambda *a, **k: None)
    with pytest.raises(sqlite3.DatabaseError) as excinfo2:
        store._handle_quarantine_if_invalid(already_locked=False)
    assert "could not be moved aside" in str(excinfo2.value), str(excinfo2.value)
