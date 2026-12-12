"""``hermes_cli.profile_scan_pool`` — the process pool behind the profile fan-out (8909).

Threading is GIL-capped (~2.5 cores at any thread count; wiki
gateway-session-list-gil-bound-2026-12-11 control): the same handler reads 0.18-0.26 s
per call across 6 PROCESSES and 2.13 s across 8 threads. So per-profile store reads
run on processes and the parent merges serialized results.

Pinned contracts:
* ``spawn`` mp context — sqlite connections are NEVER inherited by fork (card rule);
* batch-before-collect: every miss of one fan-out is submitted before any result is
  awaited, so one cold scan is parallel inside itself;
* the pool can never turn a readable store into an error: kill switch, executor
  construction failure, broken pool, per-entry timeout and submit failure all yield
  ``None`` (caller-fallback) markers instead;
* a broken executor is dropped and rebuilt for the NEXT call (this call falls back);
* knobs are read at call time so the test seam is a module attribute, not env archaeology.
"""

from __future__ import annotations

import pickle
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool

import pytest

from hermes_cli import profile_scan_pool as pool


class _StubFuture:
    """Future stand-in recording the collect side of the parent's call order."""

    def __init__(self, value=None, raises=None, order=None, label="result"):
        self._value, self._raises = value, raises
        self._order, self._label = order, label

    def result(self, timeout=None):
        if self._order is not None:
            self._order.append(self._label)
        if self._raises is not None:
            raise self._raises
        return self._value


class _FakeExecutor:
    def __init__(self, futures, order=None):
        self._futures, self._order = futures, order if order is not None else []
        self.submits: list[tuple] = []
        self.shutdowns: list[bool] = []

    def submit(self, fn, *args):
        self._order.append("submit")
        self.submits.append((fn, args))
        return self._futures[len(self.submits) - 1]

    def shutdown(self, wait=True, **kwargs):
        self.shutdowns.append(wait)


_REQ = {"profile_name": "p", "home": "/nonexistent-home", "scoped": {},
        "count_query": {}, "per_profile": 20, "order": "recent", "full": False}


@pytest.fixture(autouse=True)
def _pool_off_by_default(monkeypatch):
    """No test spawns real worker processes unless it opts in explicitly."""
    monkeypatch.setattr(pool, "_KILL_SWITCH", False)


# ---------------------------------------------------------------------------
# Kill switch + construction failure: fall back, never spawn
# ---------------------------------------------------------------------------

def test_kill_switch_marks_every_entry_fallback_without_touching_the_factory(monkeypatch):
    def _boom():
        raise AssertionError("executor factory must not be reached with the kill switch off")

    monkeypatch.setattr(pool, "_make_executor", _boom)
    assert pool.enabled() is False
    assert pool.scan_slices([_REQ, _REQ]) == [None, None]


def test_executor_construction_failure_falls_back(monkeypatch):
    monkeypatch.setattr(pool, "_KILL_SWITCH", True)
    created: list[int] = []

    def _fail():
        created.append(1)
        raise OSError("no process pipe on this box")

    monkeypatch.setattr(pool, "_make_executor", _fail)
    assert pool.scan_slices([_REQ]) == [None]
    assert len(created) == 1
    # Every later call retries construction (transient fd exhaustion must not
    # permanently disable the pool for the process's lifetime).
    assert pool.scan_slices([_REQ]) == [None]
    assert len(created) == 2


# ---------------------------------------------------------------------------
# Dispatch shape: batch before collect, results parallel to requests
# ---------------------------------------------------------------------------

def test_all_misses_are_submitted_before_any_result_is_awaited(monkeypatch):
    order: list[str] = []
    ex = _FakeExecutor([_StubFuture(value={"status": "ok"}, order=order) for _ in range(3)],
                       order=order)
    monkeypatch.setattr(pool, "_KILL_SWITCH", True)
    monkeypatch.setattr(pool, "_get_executor", lambda: ex)
    outcomes = pool.scan_slices([_REQ, _REQ, _REQ])
    assert order == ["submit", "submit", "submit", "result", "result", "result"]
    assert outcomes == [{"status": "ok"}] * 3
    assert [a[0] for a in ex.submits] == [pool._worker_entry] * 3
    assert [a[1][0] for a in ex.submits] == [_REQ, _REQ, _REQ]


# ---------------------------------------------------------------------------
# Failure taxonomy: per-entry timeout falls back alone; a broken pool falls
# everything back AND is dropped so the next call rebuilds.
# ---------------------------------------------------------------------------

def test_per_entry_timeout_falls_back_only_for_that_entry(monkeypatch):
    futures = [
        _StubFuture(raises=TimeoutError()),
        _StubFuture(value={"status": "ok"}),
    ]
    monkeypatch.setattr(pool, "_KILL_SWITCH", True)
    monkeypatch.setattr(pool, "_get_executor", lambda: _FakeExecutor(futures))
    assert pool.scan_slices([_REQ, _REQ]) == [None, {"status": "ok"}]


def test_broken_pool_falls_back_everything_and_is_dropped(monkeypatch):
    broken = BrokenProcessPool("worker died mid-scan")

    def _submit_broken(fn, *args):
        raise broken

    ex = _FakeExecutor([])
    ex.submit = _submit_broken
    made: list[_FakeExecutor] = []

    def _factory():
        made.append(ex)
        return ex

    monkeypatch.setattr(pool, "_KILL_SWITCH", True)
    monkeypatch.setattr(pool, "_make_executor", _factory)
    pool._executor = None
    assert pool.scan_slices([_REQ, _REQ]) == [None, None]
    # Dropped: a rebuilt call gets a fresh executor instead of the poisoned one.
    assert pool._executor is None
    good = _FakeExecutor([_StubFuture(value={"status": "ok"}), _StubFuture(value={"status": "ok"})])

    def _factory2():
        return good

    monkeypatch.setattr(pool, "_make_executor", _factory2)
    assert pool.scan_slices([_REQ, _REQ]) == [{"status": "ok"}] * 2
    assert made == [ex]  # the broken executor was used exactly once


def test_result_side_broken_pool_marks_remaining_entries_fallback(monkeypatch):
    futures = [
        _StubFuture(value={"status": "ok"}),
        _StubFuture(raises=BrokenProcessPool("died")),
        _StubFuture(value={"status": "ok"}),  # never collected: the pool is gone
    ]
    ex = _FakeExecutor(futures)
    monkeypatch.setattr(pool, "_KILL_SWITCH", True)
    monkeypatch.setattr(pool, "_get_executor", lambda: ex)
    pool._executor = ex
    assert pool.scan_slices([_REQ, _REQ, _REQ]) == [{"status": "ok"}, None, None]
    assert pool._executor is None


# ---------------------------------------------------------------------------
# Shape of the pool itself
# ---------------------------------------------------------------------------

def test_pool_uses_spawn_context_bounded_size(monkeypatch):
    # The card's NEVER rule: no fork inheritance of sqlite handles. spawn workers
    # import fresh and open their own read connections per request.
    seen: dict = {}

    class _RecordingExecutor:
        def __init__(self, *, max_workers, mp_context, **kwargs):
            seen["max_workers"] = max_workers
            seen["start_method"] = mp_context.get_start_method()

        def submit(self, fn, *a):  # pragma: no cover - never called here
            raise AssertionError

        def shutdown(self, wait=True, **kwargs):  # pragma: no cover
            pass

    monkeypatch.setattr(pool, "_POOL_SIZE", 5)
    monkeypatch.setattr(pool, "ProcessPoolExecutor", _RecordingExecutor, raising=False)
    ex = pool._make_executor()
    try:
        assert seen == {"max_workers": 5, "start_method": "spawn"}
        assert ex is not None
    finally:
        ex.shutdown(wait=False)


def test_default_size_is_bounded_by_cores():
    # Sized to the process model (one worker per profile store), capped so a small
    # box never sees a swarm of interpreters.
    import os
    assert 1 <= pool._DEFAULT_POOL_SIZE <= min(16, os.cpu_count() or 1)


def test_worker_entry_delegates_to_the_single_read_truth(monkeypatch):
    from hermes_cli.web_routers import profiles as profiles_routes
    calls: list[dict] = []

    def _fake(name, home, *, scoped, count_query, per_profile, order, full):
        calls.append({"name": name, "home": str(home)})
        return {"status": "ok", "rows": [], "total": 0}

    monkeypatch.setattr(profiles_routes, "_slice_read_uncached", _fake)
    out = pool._worker_entry({**_REQ, "home": "/tmp/somewhere"})
    assert out == {"status": "ok", "rows": [], "total": 0}
    assert calls == [{"name": "p", "home": "/tmp/somewhere"}]


def test_worker_entry_converts_crashes_to_error_status(monkeypatch):
    from hermes_cli.web_routers import profiles as profiles_routes

    def _boom(name, home, *, scoped, count_query, per_profile, order, full):
        raise RuntimeError("sqlite said no")

    monkeypatch.setattr(profiles_routes, "_slice_read_uncached", _boom)
    out = pool._worker_entry(_REQ)
    assert out == {"status": "error", "error": "sqlite said no"}


def test_requests_are_picklable_plain_values():
    # Crosses a process boundary: the request (and its defaults here) must not
    # carry closures, Paths or store handles.
    payload = pickle.dumps(_REQ)
    assert pickle.loads(payload) == _REQ
