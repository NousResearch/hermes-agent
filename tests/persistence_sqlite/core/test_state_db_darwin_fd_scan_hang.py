"""A kernel-blocked vnode must not wedge Hermes startup (#113187).

``_iter_darwin_fd_targets`` calls ``proc_pidfdinfo`` for every descriptor of
every process. If any process holds a descriptor whose vnode lookup blocks in
the kernel (e.g. uninterruptible I/O on a dead network share), that call never
returns -- and it used to run synchronously on the state.db connect path, so
one stuck unrelated process froze every Hermes start indefinitely.

``_iter_darwin_sidecar_holders`` must therefore bound the whole pass with a
wall-clock deadline (a per-iteration check cannot fire while blocked inside a
single call) and fail open with a warning. libproc is faked throughout, so
these run on every platform.
"""

from __future__ import annotations

import ctypes
import logging
import os
import struct
import threading
import time

import pytest

from persistence.sqlite._state import darwinfds
from persistence.sqlite._state.darwinfds import (
    _DARWIN_FD_INO_OFFSET,
    _DARWIN_FD_PATH_OFFSET,
    _DARWIN_FD_DEV_OFFSET,
    _DARWIN_FD_RECORD_SIZE,
)
from persistence.sqlite._state.dbfile import _iter_darwin_sidecar_holders

# Far below the 5s production budget so the suite stays fast; far above zero
# so scheduling jitter cannot flake it.
BUDGET = 1.0
# Guard so a regression (scan blocks again) fails instead of hanging the suite.
HANG_GUARD = 30.0


class _HungLibproc:
    """One pid, one fd, whose vnode lookup blocks until the test releases it."""

    def __init__(self, release):
        self.release = release

    def proc_pidinfo(self, pid, flavor, arg, buf, size):
        payload = struct.pack("<iI", 7, 1)
        ctypes.memmove(buf, payload, len(payload))
        return len(payload)

    def proc_pidfdinfo(self, pid, fd, flavor, record, size):
        self.release.wait()
        return 0


class _HealthyLibproc:
    """One pid, one vnode fd naming ``target`` with the given identity."""

    def __init__(self, target, identity):
        self._target = target
        self._identity = identity

    def proc_pidinfo(self, pid, flavor, arg, buf, size):
        payload = struct.pack("<iI", 7, 1)
        ctypes.memmove(buf, payload, len(payload))
        return len(payload)

    def proc_pidfdinfo(self, pid, fd, flavor, record, size):
        blob = bytearray(_DARWIN_FD_RECORD_SIZE)
        struct.pack_into("<I", blob, _DARWIN_FD_DEV_OFFSET, self._identity[0])
        struct.pack_into("<Q", blob, _DARWIN_FD_INO_OFFSET, self._identity[1])
        encoded = self._target.encode("utf-8")
        blob[_DARWIN_FD_PATH_OFFSET:_DARWIN_FD_PATH_OFFSET + len(encoded)] = encoded
        ctypes.memmove(record, bytes(blob), len(blob))
        return 1


def _run_guarded(func, *args):
    """Run ``func`` so a hang fails the test instead of hanging the suite."""
    outcome = []
    worker = threading.Thread(target=lambda: outcome.append(func(*args)), daemon=True)
    started = time.monotonic()
    worker.start()
    worker.join(HANG_GUARD)
    return worker, time.monotonic() - started, outcome


@pytest.fixture(autouse=True)
def _fresh_scan_state(monkeypatch):
    """Each test starts with no walk in flight, no retry window and a short budget."""
    monkeypatch.setattr(darwinfds, "_DARWIN_FD_SCAN_FLIGHT", None, raising=False)
    monkeypatch.setattr(darwinfds, "_DARWIN_FD_SCAN_NEXT_RETRY", 0.0)
    monkeypatch.setattr(darwinfds, "_DARWIN_FD_SCAN_TIMEOUT_SECONDS", BUDGET)


def _join_flight():
    flight = getattr(darwinfds, "_DARWIN_FD_SCAN_FLIGHT", None)
    if flight is not None:
        flight.thread.join(2.0)


def test_hung_vnode_scan_fails_open_within_budget(monkeypatch, tmp_path, caplog):
    release = threading.Event()
    monkeypatch.setattr(darwinfds, "_darwin_libproc", lambda: _HungLibproc(release))
    monkeypatch.setattr(darwinfds, "_darwin_all_pids", lambda _lib: [4242])
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            worker, elapsed, outcome = _run_guarded(
                _iter_darwin_sidecar_holders, tmp_path / "state.db"
            )
        assert not worker.is_alive(), "scan blocked past the hang guard: no deadline"
        assert elapsed < HANG_GUARD
        assert outcome == [[]], "a timed-out scan must fail open (no holders, no refusal)"
        assert any(
            "timed out" in record.getMessage() for record in caplog.records
        ), "deadline expiry must log a visible warning"
    finally:
        release.set()
        _join_flight()


def test_healthy_scan_still_reports_holder(monkeypatch, tmp_path, caplog):
    """The timeout wrapper must not swallow a fast, successful scan."""
    watched = os.path.realpath(os.path.join(os.fspath(tmp_path), "state.db-wal"))
    # The watched path names nothing: stat fails, so the fd's identity is
    # judged a retired generation and the holder is reported.
    lib = _HealthyLibproc(watched, (0xDEAD, 0xBEEF))
    monkeypatch.setattr(darwinfds, "_darwin_libproc", lambda: lib)
    monkeypatch.setattr(darwinfds, "_darwin_all_pids", lambda _lib: [4242])
    with caplog.at_level(logging.WARNING, logger="hermes_state"):
        worker, elapsed, outcome = _run_guarded(
            _iter_darwin_sidecar_holders, tmp_path / "state.db"
        )
    assert not worker.is_alive()
    assert elapsed < BUDGET, "a fast scan must not wait out the budget"
    assert outcome == [[(4242, watched)]]
    assert not any(
        "timed out" in record.getMessage() for record in caplog.records
    ), "a successful scan must not log a timeout warning"


def test_fail_open_window_expires_instead_of_disabling_the_scan(monkeypatch, tmp_path):
    """The timeout cache delays the next walk; it must not disable the guard.

    #153123 trades a repeated walk for a short fail-open window. A caller outside
    that window has to walk again, or a store that briefly looked unjudgeable
    would never be checked for an orphaned WAL generation again.
    """
    walks = []
    monkeypatch.setattr(darwinfds, "_iter_darwin_fd_targets", lambda: walks.append(True) or iter(())
    )
    monkeypatch.setattr(darwinfds, "_DARWIN_FD_SCAN_NEXT_RETRY", time.monotonic() + 60.0)
    assert _iter_darwin_sidecar_holders(tmp_path / "state.db") == []
    assert walks == [], "a caller inside the fail-open window must not walk libproc"

    monkeypatch.setattr(darwinfds, "_DARWIN_FD_SCAN_NEXT_RETRY", 0.0)
    assert _iter_darwin_sidecar_holders(tmp_path / "state.db") == []
    assert walks == [True], "an expired window must let the guard walk again"


def test_concurrent_caller_gets_the_shared_walk_verdict(monkeypatch, tmp_path):
    """A caller that arrives mid-walk must still see a holder of its own store.

    One walk serves both callers: the second does not start another walk, and it
    does not fail open while the first walk is healthy. Failing open here would let
    the open mint a replacement WAL beside a live holder of the retired one.
    """
    victim = tmp_path / "victim" / "state.db"
    victim.parent.mkdir()
    orphan = os.path.realpath(os.path.abspath(victim)) + "-wal"  # unlinked: no file at the path
    other = tmp_path / "other" / "state.db"
    other.parent.mkdir()
    entered = threading.Event()
    release = threading.Event()
    walks = []

    def walk():
        walks.append(True)
        entered.set()
        release.wait()
        yield 4242, 7, orphan, (0xDEAD, 0xBEEF)

    monkeypatch.setattr(darwinfds, "_iter_darwin_fd_targets", walk)
    # The recheck after the walk finds the descriptor still open on the same vnode.
    monkeypatch.setattr(darwinfds, "_darwin_libproc", lambda: _HealthyLibproc(orphan, (0xDEAD, 0xBEEF)))
    results = {}
    first = threading.Thread(
        target=lambda: results.__setitem__("other", _iter_darwin_sidecar_holders(other)), daemon=True
    )
    second = threading.Thread(
        target=lambda: results.__setitem__("victim", _iter_darwin_sidecar_holders(victim)), daemon=True
    )
    first.start()
    try:
        assert entered.wait(2.0), "the walk never started"
        second.start()
        second.join(0.2)
        assert second.is_alive(), "a caller arriving mid-walk failed open instead of waiting for it"
        release.set()
        first.join(2.0)
        second.join(2.0)
        assert walks == [True], "a concurrent caller started a second walk"
        assert results == {"other": [], "victim": [(4242, orphan)]}
    finally:
        release.set()
        _join_flight()


def test_holder_that_closed_after_the_walk_read_it_is_not_reported(monkeypatch, tmp_path):
    """A live WAL read mid-walk must not turn into a refusal once its holder closes cleanly.

    SQLite deletes the sidecars when the last connection closes, so by the time the walk ends the
    watched path is gone and the old record looks like a retired generation. The holder no longer
    has the descriptor, so the open must go ahead.
    """
    db = tmp_path / "state.db"
    wal = os.path.realpath(os.path.abspath(db)) + "-wal"  # gone: the holder closed and SQLite removed it
    monkeypatch.setattr(darwinfds, "_iter_darwin_fd_targets", lambda: iter([(4242, 7, wal, (0xDEAD, 0xBEEF))]))

    class _ClosedLibproc:
        def proc_pidfdinfo(self, pid, fd, flavor, record, size):
            return 0  # the descriptor is no longer open

    monkeypatch.setattr(darwinfds, "_darwin_libproc", lambda: _ClosedLibproc())
    assert _iter_darwin_sidecar_holders(db) == []


def test_stuck_scan_is_single_flight_across_callers(monkeypatch, tmp_path, caplog):
    """Regression for #153123: a timed-out scan cannot multiply libproc workers."""
    entered = threading.Event()
    release = threading.Event()
    scans = []

    def blocked_scan():
        scans.append(True)
        entered.set()
        release.wait()
        return iter(())

    monkeypatch.setattr(darwinfds, "_iter_darwin_fd_targets", blocked_scan)
    results = []
    path = tmp_path / "state.db"

    def call():
        results.append(_iter_darwin_sidecar_holders(path))

    first = threading.Thread(target=call, daemon=True)
    second = threading.Thread(target=call, daemon=True)
    first.start()
    try:
        assert entered.wait(2.0), "first libproc scan never started"
        second.start()
        first.join(BUDGET + 2.0)
        second.join(BUDGET + 2.0)
        assert not first.is_alive() and not second.is_alive(), "a caller exceeded its budget"
        assert len(scans) == 1, "a concurrent caller started another libproc worker"
        assert results == [[], []], "callers sharing a stuck scan must fail open at their budget"

        # Past the retry window, the overrun walk is still alive: later callers fail open at
        # once, start nothing, and say so in the log.
        monkeypatch.setattr(darwinfds, "_DARWIN_FD_SCAN_NEXT_RETRY", 0.0)
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            started = time.monotonic()
            assert _iter_darwin_sidecar_holders(path) == []
            assert time.monotonic() - started < BUDGET
        assert len(scans) == 1, "only one libproc worker may remain in flight"
        assert any("skipped" in record.getMessage() for record in caplog.records), (
            "a skipped scan must log that the guard did not run"
        )

        # Once the overrun walk ends, the next caller walks again.
        release.set()
        _join_flight()
        assert _iter_darwin_sidecar_holders(path) == []
        assert len(scans) == 2, "a finished walk must not keep the guard disabled"
    finally:
        release.set()
        _join_flight()


def test_fork_child_starts_without_the_parents_walk(monkeypatch):
    """A forked child has no walk thread; a lock held at fork must not wedge its first scan."""
    held = threading.Lock()
    held.acquire()
    monkeypatch.setattr(darwinfds, "_DARWIN_FD_SCAN_LOCK", held)
    monkeypatch.setattr(darwinfds, "_DARWIN_FD_SCAN_FLIGHT", object())
    monkeypatch.setattr(darwinfds, "_DARWIN_FD_SCAN_NEXT_RETRY", time.monotonic() + 60.0)
    darwinfds._reset_darwin_fd_scan_after_fork()
    assert darwinfds._DARWIN_FD_SCAN_FLIGHT is None
    assert darwinfds._DARWIN_FD_SCAN_NEXT_RETRY == 0.0
    assert darwinfds._DARWIN_FD_SCAN_LOCK.acquire(blocking=False)
    darwinfds._DARWIN_FD_SCAN_LOCK.release()
