"""``persistence.core.io_guard``: storage I/O under an in-memory-only lock is reported.

The owner loop takes ``SessionEvents.lock`` and ``SessionStore._lock`` blocking, so a holder that waits
on SQLite stalls every session (the liveness watchdog then restarts the gateway).
"""
import logging
import threading

import pytest

from persistence.core import io_guard
from persistence.core.io_guard import MemoryLock, StorageIOUnderMemoryLock, check_storage_io, held_sections


def _read_under(lock):
    with lock:
        check_storage_io("read")


def test_storage_io_under_a_memory_lock_raises_in_the_test_suite(monkeypatch):
    monkeypatch.setattr(io_guard, "_mode", "raise")
    with pytest.raises(StorageIOUnderMemoryLock, match=r"session_events .*test_io_guard.py:_read_under"):
        _read_under(MemoryLock("session_events", threading.RLock()))


def test_the_section_is_the_frame_that_took_the_lock_and_ends_with_it(monkeypatch):
    monkeypatch.setattr(io_guard, "_mode", "raise")
    lock = MemoryLock("session_events", threading.RLock())
    with lock:
        with lock:
            assert len(held_sections()) == 2
        assert held_sections() == (
            "session_events tests/persistence_sqlite/test_io_guard.py:"
            "test_the_section_is_the_frame_that_took_the_lock_and_ends_with_it",)
    assert held_sections() == ()
    check_storage_io("read")  # nothing held: no report


def test_an_allowlisted_section_is_known_debt(monkeypatch):
    monkeypatch.setattr(io_guard, "_mode", "raise")
    monkeypatch.setattr(io_guard, "allowlist", lambda: frozenset(
        {"session_store tests/persistence_sqlite/test_io_guard.py:_read_under"}))
    _read_under(MemoryLock("session_store"))


def test_outside_the_suite_each_section_warns_once(monkeypatch, caplog):
    monkeypatch.setattr(io_guard, "_mode", "warn")
    monkeypatch.setattr(io_guard, "_warned", set())
    lock = MemoryLock("session_events", threading.RLock())
    with caplog.at_level(logging.WARNING, logger="persistence.core.io_guard"):
        _read_under(lock)
        _read_under(lock)
    assert sum("storage read while holding" in r.getMessage() for r in caplog.records) == 1


def test_another_threads_lock_is_not_this_threads(monkeypatch):
    monkeypatch.setattr(io_guard, "_mode", "raise")
    lock, held, done = MemoryLock("session_events", threading.RLock()), threading.Event(), threading.Event()

    def hold():
        with lock:
            held.set()
            done.wait(5)
    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert held.wait(5)
        check_storage_io("write")
    finally:
        done.set()
        holder.join(5)


def test_a_sqlite_read_under_the_session_stream_lock_is_caught(tmp_path, monkeypatch):
    """The real wiring: ``SessionEvents.lock`` is a memory lock and the store's read entry checks it."""
    monkeypatch.setattr(io_guard, "_mode", "raise")
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_events import SessionEvents
    persistence = SessionStore(tmp_path / "sessions", GatewayConfig()).persistence
    events = SessionEvents()
    with events.lock, pytest.raises(StorageIOUnderMemoryLock):
        persistence.sessions.get("missing")
    assert persistence.sessions.get("missing") is None  # no lock held: a plain read


def test_allowlist_contains_no_session_events_entries():
    """The stream-lock ratchet: every SessionEvents.lock site is fixed and none may be re-allowlisted."""
    offenders = [entry for entry in io_guard.allowlist() if entry.startswith("session_events ")]
    assert offenders == []


def test_allowlist_contains_no_production_session_store_entries():
    """The routing-lock ratchet: every production SessionStore._lock site is fixed; only test helpers stay listed."""
    offenders = [entry for entry in io_guard.allowlist()
                 if entry.startswith("session_store ") and not entry.split(" ", 1)[1].startswith("tests/")]
    assert offenders == []


def test_out_of_order_release_tracks_by_lock_identity_and_preserves_tracking_on_failed_release():
    outer = MemoryLock("session_events", threading.RLock())
    inner = MemoryLock("session_events", threading.RLock())

    def acquire_outer():
        outer.acquire()

    def acquire_inner():
        inner.acquire()

    acquire_outer()
    try:
        acquire_inner()
        try:
            outer.release()  # out-of-order release of distinct same-name lock
            assert held_sections() == (
                "session_events tests/persistence_sqlite/test_io_guard.py:"
                "test_out_of_order_release_tracks_by_lock_identity_and_preserves_tracking_on_failed_release"
                ".<locals>.acquire_inner",)
            with pytest.raises(RuntimeError):
                outer.release()  # double-release fails without corrupting inner's tracking
            assert len(held_sections()) == 1
        finally:
            inner.release()
    finally:
        assert held_sections() == ()


def test_nested_unlisted_sections_each_warn_once(monkeypatch, caplog):
    monkeypatch.setattr(io_guard, "_mode", "warn")
    monkeypatch.setattr(io_guard, "_warned", set())
    outer = MemoryLock("session_events", threading.RLock())
    inner = MemoryLock("session_store", threading.RLock())

    def inner_read():
        with inner:
            check_storage_io("read")

    with caplog.at_level(logging.WARNING, logger="persistence.core.io_guard"):
        with outer:
            check_storage_io("read")  # warns for outer
            inner_read()  # inner is unseen, so it must still warn
            inner_read()  # both seen now: no third warning
    assert sum("storage read while holding" in r.getMessage() for r in caplog.records) == 2
