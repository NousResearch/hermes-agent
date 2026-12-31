"""A kernel-blocked vnode must not wedge Hermes startup (#113187).

``iter_darwin_fd_targets`` calls ``proc_pidfdinfo`` for every descriptor of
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

# Below the 5s production budget so the suite stays fast. Wall-clock asserts keep at least 2s of
# room either side of it (tests/AGENTS.md), so a busy runner cannot fail correct code.
BUDGET = 3.0
FAST = 2.0  # a call that did not wait out BUDGET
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
def _fresh_scan(monkeypatch):
    """Each test gets its own scan state (no walk in flight, no retry window) and a short budget."""
    monkeypatch.setattr(darwinfds, "_SCAN", darwinfds._DarwinHolderScan())
    monkeypatch.setattr(darwinfds, "_DARWIN_FD_SCAN_TIMEOUT_SECONDS", BUDGET)


def _join_walk():
    walk = darwinfds._SCAN.current
    if walk is not None:
        walk.thread.join(BUDGET)


def _orphan_wal(tmp_path, name):
    """A profile's state.db plus the realpath of its -wal, which names nothing: a retired generation."""
    db = tmp_path / name / "state.db"
    db.parent.mkdir()
    return db, os.path.realpath(os.path.abspath(db)) + "-wal"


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
        _join_walk()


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
    assert elapsed < FAST, "a fast scan must not wait out the budget"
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
    monkeypatch.setattr(
        darwinfds, "iter_darwin_fd_targets", lambda: walks.append(True) or iter(())
    )
    darwinfds._SCAN.next_retry = time.monotonic() + 60.0
    assert _iter_darwin_sidecar_holders(tmp_path / "state.db") == []
    assert walks == [], "a caller inside the fail-open window must not walk libproc"

    darwinfds._SCAN.next_retry = 0.0
    assert _iter_darwin_sidecar_holders(tmp_path / "state.db") == []
    assert walks == [True], "an expired window must let the guard walk again"


def test_caller_arriving_mid_walk_is_judged_by_a_fresh_walk(monkeypatch, tmp_path):
    """A caller that arrives while a walk runs must not trust descriptors read before it arrived.

    The holder of the victim's retired WAL appears only after the first walk has passed it, so only
    a fresh walk that starts after the victim arrived can see it. One walk runs at a time.
    """
    victim, orphan = _orphan_wal(tmp_path, "victim")
    other = tmp_path / "other" / "state.db"
    other.parent.mkdir()
    entered = threading.Event()
    release = threading.Event()
    walks, live, peak = [], [0], [0]
    lock = threading.Lock()

    def walk():
        with lock:
            walks.append(True)
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        try:
            if len(walks) == 1:
                entered.set()
                release.wait()
            else:
                yield 4242, 7, orphan, (0xDEAD, 0xBEEF)
        finally:
            with lock:
                live[0] -= 1

    monkeypatch.setattr(darwinfds, "iter_darwin_fd_targets", walk)
    results = {}
    first = threading.Thread(
        target=lambda: results.__setitem__("other", _iter_darwin_sidecar_holders(other)), daemon=True
    )
    second = threading.Thread(
        target=lambda: results.__setitem__("victim", _iter_darwin_sidecar_holders(victim)), daemon=True
    )
    first.start()
    try:
        assert entered.wait(FAST), "the first walk never started"
        second.start()
        second.join(0.2)
        assert second.is_alive(), "a caller arriving mid-walk failed open instead of waiting"
        release.set()
        first.join(BUDGET + FAST)
        second.join(BUDGET + FAST)
        assert results == {"other": [], "victim": [(4242, orphan)]}
        assert len(walks) == 2, "the late caller must get a walk that started after it arrived"
        assert peak[0] == 1, "two libproc walks ran at once"
    finally:
        release.set()
        _join_walk()


def test_holder_seen_mid_walk_refuses_without_waiting_for_the_next_walk(monkeypatch, tmp_path):
    """A late caller is judged from the rest of the walk it joined: a holder it sees there refuses
    at once, so a slow host does not turn a real holder into a fail-open."""
    victim, orphan = _orphan_wal(tmp_path, "victim")
    other = tmp_path / "other" / "state.db"
    other.parent.mkdir()
    entered = threading.Event()
    release = threading.Event()
    walks = []

    def walk():
        walks.append(True)
        entered.set()
        release.wait()
        yield 4242, 7, orphan, (0xDEAD, 0xBEEF)  # read after the victim arrived

    monkeypatch.setattr(darwinfds, "iter_darwin_fd_targets", walk)
    results = {}
    first = threading.Thread(
        target=lambda: results.__setitem__("other", _iter_darwin_sidecar_holders(other)), daemon=True
    )
    second = threading.Thread(
        target=lambda: results.__setitem__("victim", _iter_darwin_sidecar_holders(victim)), daemon=True
    )
    first.start()
    try:
        assert entered.wait(FAST), "the first walk never started"
        second.start()
        second.join(0.2)
        release.set()
        first.join(BUDGET + FAST)
        second.join(BUDGET + FAST)
        assert results == {"other": [], "victim": [(4242, orphan)]}
        assert walks == [True], "a holder seen mid-walk must not wait for another walk"
    finally:
        release.set()
        _join_walk()


def test_holder_found_before_the_budget_runs_out_still_refuses(monkeypatch, tmp_path):
    """A walk that finds the holder and then hangs on a later descriptor must not turn into a fail-open."""
    db, orphan = _orphan_wal(tmp_path, "p")
    release = threading.Event()

    def walk():
        yield 4242, 7, orphan, (0xDEAD, 0xBEEF)
        release.wait()  # a later descriptor blocks in the kernel

    monkeypatch.setattr(darwinfds, "iter_darwin_fd_targets", walk)
    try:
        started = time.monotonic()
        assert _iter_darwin_sidecar_holders(db) == [(4242, orphan)]
        assert time.monotonic() - started < BUDGET + FAST
    finally:
        release.set()
        _join_walk()


def test_holder_found_before_the_walk_fails_still_refuses(monkeypatch, tmp_path):
    """A walk that finds the holder and then fails on a later descriptor must not turn into a fail-open."""
    db, orphan = _orphan_wal(tmp_path, "p")

    def walk():
        yield 4242, 7, orphan, (0xDEAD, 0xBEEF)
        raise OSError("a later descriptor failed")

    monkeypatch.setattr(darwinfds, "iter_darwin_fd_targets", walk)
    assert _iter_darwin_sidecar_holders(db) == [(4242, orphan)]


def test_blocked_judgement_stays_inside_the_budget(monkeypatch, tmp_path, caplog):
    """The identity check runs on the walk thread: a judgement that blocks cannot hang the caller."""
    db, orphan = _orphan_wal(tmp_path, "p")
    monkeypatch.setattr(darwinfds, "iter_darwin_fd_targets", lambda: iter([(4242, 7, orphan, (0xDEAD, 0xBEEF))]))
    release = threading.Event()

    def blocked_judge(identity, literal):
        release.wait()
        return True

    try:
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            started = time.monotonic()
            assert darwinfds.scan_sidecar_holders(db, {orphan.casefold(): orphan}, blocked_judge) == []
            assert time.monotonic() - started < BUDGET + FAST
        assert any("timed out" in record.getMessage() for record in caplog.records)
    finally:
        release.set()
        _join_walk()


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

    monkeypatch.setattr(darwinfds, "iter_darwin_fd_targets", blocked_scan)
    results = []
    path = tmp_path / "state.db"

    def call():
        results.append(_iter_darwin_sidecar_holders(path))

    first = threading.Thread(target=call, daemon=True)
    second = threading.Thread(target=call, daemon=True)
    first.start()
    try:
        assert entered.wait(FAST), "first libproc scan never started"
        second.start()
        first.join(BUDGET + FAST)
        second.join(BUDGET + FAST)
        assert not first.is_alive() and not second.is_alive(), "a caller exceeded its budget"
        assert len(scans) == 1, "a concurrent caller started another libproc worker"
        assert results == [[], []], "callers behind a stuck scan must fail open at their budget"

        # Past the retry window, the overrun walk is still alive: later callers fail open at
        # once, start nothing, and say so in the log.
        darwinfds._SCAN.next_retry = 0.0
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            started = time.monotonic()
            assert _iter_darwin_sidecar_holders(path) == []
            assert time.monotonic() - started < FAST
        assert len(scans) == 1, "only one libproc worker may remain in flight"
        assert any("skipped" in record.getMessage() for record in caplog.records), (
            "a skipped scan must log that the guard did not run"
        )

        # Once the overrun walk ends, the next caller walks again.
        release.set()
        _join_walk()
        assert _iter_darwin_sidecar_holders(path) == []
        assert len(scans) == 2, "a finished walk must not keep the guard disabled"
    finally:
        release.set()
        _join_walk()


def test_walk_that_cannot_start_does_not_disable_the_guard(monkeypatch, tmp_path):
    """A walk thread that fails to start (thread exhaustion) fails that open, never later ones."""
    real_pass = darwinfds._ScanPass

    class _Unstartable(real_pass):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

            def refuse():
                raise RuntimeError("can't start new thread")

            self.thread.start = refuse

    walks = []
    monkeypatch.setattr(darwinfds, "iter_darwin_fd_targets", lambda: walks.append(True) or iter(()))
    monkeypatch.setattr(darwinfds, "_ScanPass", _Unstartable)
    started = time.monotonic()
    with pytest.raises(RuntimeError):  # the public entry point turns this into a fail-open
        _iter_darwin_sidecar_holders(tmp_path / "state.db")
    assert time.monotonic() - started < FAST
    monkeypatch.setattr(darwinfds, "_ScanPass", real_pass)
    assert _iter_darwin_sidecar_holders(tmp_path / "state.db") == []
    assert walks == [True], "the next caller must walk normally"


def test_caller_timing_out_behind_a_slow_walk_does_not_disable_the_fresh_one():
    """A caller that gives up while its walk is younger than the budget (it spent its budget queued behind a
    slow walk) leaves without marking that walk overrun; one that gives up on a walk older than the budget
    does mark it, so later opens skip it."""
    scan = darwinfds._SCAN
    for age, overrun in ((BUDGET - FAST, False), (BUDGET + FAST, True)):
        request = darwinfds._ScanRequest({}, lambda identity, literal: False)
        walk = darwinfds._ScanPass(scan, [])
        walk.started = time.monotonic() - age
        scan.current, scan.queued, scan.next_retry = walk, [request], 0.0
        assert scan._give_up(request) is False
        assert scan.queued == [], "a caller that gives up leaves the queue"
        assert walk.expired is overrun, f"a walk {age:.0f} s old marked overrun={walk.expired}"
        assert (scan.next_retry > 0.0) is overrun
    scan.current = None


def test_fork_child_starts_without_the_parents_walk():
    """A forked child has no walk thread; a lock held at fork must not wedge its first scan."""
    scan = darwinfds._SCAN
    scan.lock.acquire()
    scan.current = object()
    scan.queued.append(object())
    scan.next_retry = time.monotonic() + 60.0
    scan._reset()  # what os.register_at_fork(after_in_child=...) runs in the child
    assert scan.current is None and scan.queued == [] and scan.next_retry == 0.0
    assert scan.lock.acquire(blocking=False)
    scan.lock.release()


class _MixedLibproc:
    """One pid whose fd listing mixes a vnode with a socket, a pipe and a kqueue."""

    # (fd, proc_fdtype): PROX_FDTYPE_VNODE=1, SOCKET=2, PIPE=6, KQUEUE=5.
    LISTING = [(3, 2), (4, 6), (7, 1), (9, 5)]

    def __init__(self, target, identity):
        self._vnode = _HealthyLibproc(target, identity)
        self.looked_up = []

    def proc_pidinfo(self, pid, flavor, arg, buf, size):
        payload = b"".join(struct.pack("<iI", fd, fdtype) for fd, fdtype in self.LISTING)
        ctypes.memmove(buf, payload, len(payload))
        return len(payload)

    def proc_pidfdinfo(self, pid, fd, flavor, record, size):
        self.looked_up.append(fd)
        return self._vnode.proc_pidfdinfo(pid, fd, flavor, record, size)


def test_walk_looks_up_only_vnode_descriptors(monkeypatch):
    """Sockets, pipes and kqueues cannot be a sidecar: the walk must not pay a proc_pidfdinfo for them."""
    lib = _MixedLibproc("/tmp/profile/state.db-wal", (0xDEAD, 0xBEEF))
    monkeypatch.setattr(darwinfds, "_darwin_libproc", lambda: lib)
    monkeypatch.setattr(darwinfds, "_darwin_all_pids", lambda _lib: [4242])

    targets = list(darwinfds.iter_darwin_fd_targets())

    assert lib.looked_up == [7]
    assert targets == [(4242, 7, "/tmp/profile/state.db-wal", (0xDEAD, 0xBEEF))]
