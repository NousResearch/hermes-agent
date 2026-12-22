"""Concurrent ``projects.tree`` builds: identical requests share a build that starts after they
arrive, never one already reading, and a small cap bounds builds across profiles."""

from __future__ import annotations

import sys
import threading

import pytest

from tests.waiting import wait_until
from tui_gateway import server

# Safety timeout for anything a test holds open: well past wait_until's deadline, so a held build or
# worker can never time out and let a wrong outcome through before an assertion gives up.
_HOLD = 60

# Everything a test holds open, released and joined at teardown even when the test fails, so a failure
# never leaves builds holding slots into the next test.
_HELD_BUILDS: list[_Builds] = []
_THREADS: list[threading.Thread] = []


def _parked(thread: threading.Thread) -> bool:
    """True once ``thread`` is blocked waiting (on a future, an event, or a semaphore)."""
    frame = sys._current_frames().get(thread.ident)
    return frame is not None and frame.f_code.co_name in {"wait", "acquire"} \
        and frame.f_code.co_filename.endswith("threading.py")


class _Builds:
    """A build function whose runs are numbered and held open until released."""

    def __init__(self):
        self.started: list[int] = []
        self.gates: dict[int, threading.Event] = {}
        self.running = self.peak = 0
        self.fail: dict[int, BaseException] = {}
        self.opened = False
        self._lock = threading.Lock()
        _HELD_BUILDS.append(self)

    def __call__(self):
        with self._lock:
            n = len(self.started) + 1
            self.started.append(n)
            gate = self.gates.setdefault(n, threading.Event())
            if self.opened:
                gate.set()
            self.running += 1
            self.peak = max(self.peak, self.running)
        try:
            assert gate.wait(_HOLD), f"build {n} never released"
            if n in self.fail:
                raise self.fail[n]
            return f"tree-{n}"
        finally:
            with self._lock:
                self.running -= 1

    def release(self, n: int) -> None:
        with self._lock:
            self.gates.setdefault(n, threading.Event()).set()

    def open_all(self) -> None:
        with self._lock:
            self.opened = True
            for gate in self.gates.values():
                gate.set()


def _request(key, build, results: dict, name: str) -> threading.Thread:
    def run():
        try:
            results[name] = server._coalesced_tree_build(key, build)
        except Exception as exc:
            results[name] = exc
    thread = threading.Thread(target=run, name=name, daemon=True)
    _THREADS.append(thread)
    thread.start()
    return thread


@pytest.fixture(autouse=True)
def _clean_slots():
    yield
    for builds in _HELD_BUILDS:
        builds.open_all()
    for thread in _THREADS:
        thread.join(_HOLD)
    _HELD_BUILDS.clear()
    _THREADS.clear()
    assert server._TREE_BUILDS == {}


def test_requests_during_a_build_share_one_follow_up_built_after_them():
    builds, results = _Builds(), {}
    first = _request(("home", "p"), builds, results, "first")
    wait_until(lambda: builds.started == [1])

    late = [_request(("home", "p"), builds, results, f"late{i}") for i in range(3)]
    wait_until(lambda: all(_parked(t) for t in late))
    builds.release(1)
    wait_until(lambda: builds.started == [1, 2])
    builds.release(2)
    for t in [first, *late]:
        t.join(10)

    assert builds.started == [1, 2]
    assert results == {"first": "tree-1", "late0": "tree-2", "late1": "tree-2", "late2": "tree-2"}


def test_different_profiles_or_arguments_never_share():
    builds, results = _Builds(), {}
    builds.release(1)
    builds.release(2)
    threads = [_request(("home-a", "p"), builds, results, "a"),
               _request(("home-b", "p"), builds, results, "b")]
    for t in threads:
        t.join(10)
    assert sorted(results.values()) == ["tree-1", "tree-2"]


def test_a_failed_build_reaches_its_sharers_and_the_next_request_rebuilds():
    cap = server._TREE_BUILD_CAP
    builds, results = _Builds(), {}
    # Other profiles hold every build slot, so the identical requests below all share one queued build.
    others = [_request((f"other-{i}", "p"), builds, results, f"other{i}") for i in range(cap)]
    wait_until(lambda: len(builds.started) == cap)
    sharers = [_request(("home", "p"), builds, results, f"sharer{i}") for i in range(3)]
    wait_until(lambda: all(_parked(t) for t in sharers))

    failing = cap + 1
    builds.fail[failing] = RuntimeError("store busy")
    builds.release(1)
    wait_until(lambda: len(builds.started) == failing)
    builds.release(failing)
    for t in sharers:
        t.join(10)

    assert builds.started == list(range(1, failing + 1))
    errors = [results[f"sharer{i}"] for i in range(3)]
    assert all(isinstance(e, RuntimeError) for e in errors) and len({id(e) for e in errors}) == 1
    for n in range(2, cap + 1):
        builds.release(n)
    for t in others:
        t.join(10)
    builds.release(failing + 1)
    assert server._coalesced_tree_build(("home", "p"), builds) == f"tree-{failing + 1}"


class _HoldCleanupAfterWake:
    """``_TREE_BUILD_LOCK`` stand-in that, for the first build's thread, holds back any lock taken
    after its build already woke its waiters until the follow-up build has started: the handoff
    interleaving where a cleanup that runs after the wake erases the follow-up's slot."""

    def __init__(self, first_future, second_started: threading.Event):
        self._lock = threading.Lock()
        self._first, self._second_started = first_future, second_started

    def __enter__(self):
        if threading.current_thread().name == "first" and self._first and self._first[0].done():
            self._second_started.wait(_HOLD)
        self._lock.acquire()
        return self

    def __exit__(self, *exc):
        self._lock.release()


def test_a_follow_up_build_keeps_its_slot_when_the_previous_build_hands_over(monkeypatch):
    key, builds, results = ("home", "p"), _Builds(), {}
    first_future: list = []
    second_started = threading.Event()
    monkeypatch.setattr(server, "_TREE_BUILD_LOCK", _HoldCleanupAfterWake(first_future, second_started))

    def build():
        if not first_future:
            first_future.append(server._TREE_BUILDS[key]["running"])
        else:
            second_started.set()
        return builds()

    first = _request(key, build, results, "first")
    wait_until(lambda: builds.started == [1])
    second = _request(key, build, results, "second")
    wait_until(lambda: _parked(second))
    builds.release(1)
    wait_until(lambda: builds.started == [1, 2])
    first.join(10)

    # The follow-up is still running: an identical request must queue behind it, not build alongside.
    third = _request(key, build, results, "third")
    wait_until(lambda: _parked(third))
    assert builds.started == [1, 2]
    builds.release(2)
    wait_until(lambda: builds.started == [1, 2, 3])
    builds.release(3)
    for t in (second, third):
        t.join(10)

    assert builds.peak == 1
    assert results == {"first": "tree-1", "second": "tree-2", "third": "tree-3"}


def test_paged_tree_shares_queued_builds_by_normalized_pins(monkeypatch):
    from tui_gateway import project_tree_paging as paging

    calls, replies = [], []

    def build(*args, **kwargs):
        calls.append(kwargs["pinned_ids"])
        return {"projects": [], "scoped_session_ids": []}, None

    def request(pins):
        params = {"per_project_limit": 25, "pinned_ids": pins}
        replies.append(paging.handle_projects_tree_paged(1, params, None))

    monkeypatch.setattr(paging, "build_paged_tree", build)
    monkeypatch.setattr(server, "_TREE_BUILD_SLOTS", threading.Semaphore(0))
    threads = [threading.Thread(target=request, args=(pins,)) for pins in (["a", "b"], ["b", "a"], ["a"])]
    try:
        for thread in threads:
            thread.start()
        wait_until(lambda: all(_parked(t) or not t.is_alive() for t in threads))
        assert not calls
    finally:
        server._TREE_BUILD_SLOTS.release(len(threads))
        for thread in threads:
            thread.join(10)
    assert len(replies) == 3 and len(calls) == 2


def test_builds_across_profiles_are_capped():
    cap = server._TREE_BUILD_CAP
    builds, results = _Builds(), {}
    threads = [_request((f"home-{i}", "p"), builds, results, str(i)) for i in range(cap + 3)]
    wait_until(lambda: len(builds.started) == cap and all(_parked(t) for t in threads))
    for n in range(1, cap + 4):
        builds.release(n)
    for t in threads:
        t.join(10)

    assert builds.peak == cap
    assert sorted(results.values()) == sorted(f"tree-{n}" for n in range(1, cap + 4))


class _Transport:
    def __init__(self):
        self.frames: list[dict] = []

    def write(self, frame):
        self.frames.append(frame)
        return True


def test_tree_requests_and_other_long_requests_never_wait_on_each_others_workers(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    free_shared, free_tree = threading.Event(), threading.Event()
    def answer(rid, params):
        return {"jsonrpc": "2.0", "id": rid, "result": {}}

    monkeypatch.setitem(server._methods, "projects.tree", answer)
    monkeypatch.setitem(server._methods, "test.long", answer)
    monkeypatch.setattr(server, "_LONG_HANDLERS", {"projects.tree", "test.long"})
    with ThreadPoolExecutor(max_workers=1) as shared, ThreadPoolExecutor(max_workers=1) as tree:
        monkeypatch.setattr(server, "_pool", shared)
        monkeypatch.setattr(server, "_tree_pool", tree)

        try:
            # Every shared worker busy: a tree request still answers.
            shared.submit(free_shared.wait, _HOLD)
            transport = _Transport()
            assert server.dispatch({"id": "t1", "method": "projects.tree", "params": {}}, transport) is None
            wait_until(lambda: [f["id"] for f in transport.frames] == ["t1"])
            free_shared.set()

            # Every tree worker busy: other long requests still answer.
            tree.submit(free_tree.wait, _HOLD)
            assert server.dispatch({"id": "l1", "method": "test.long", "params": {}}, transport) is None
            wait_until(lambda: [f["id"] for f in transport.frames] == ["t1", "l1"])
        finally:
            free_shared.set()
            free_tree.set()
