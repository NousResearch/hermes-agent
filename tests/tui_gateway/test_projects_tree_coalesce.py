"""Concurrent ``projects.tree`` builds: identical requests share a build that starts after they
arrive, never one already reading, and a small cap bounds builds across profiles."""

from __future__ import annotations

import sys
import threading

import pytest

from tests.waiting import wait_until
from tui_gateway import server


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
        self._lock = threading.Lock()

    def __call__(self):
        with self._lock:
            n = len(self.started) + 1
            self.started.append(n)
            gate = self.gates.setdefault(n, threading.Event())
            self.running += 1
            self.peak = max(self.peak, self.running)
        try:
            assert gate.wait(10), f"build {n} never released"
            if isinstance(fail := getattr(self, "fail", None), BaseException) and n == 1:
                raise fail
            return f"tree-{n}"
        finally:
            with self._lock:
                self.running -= 1

    def release(self, n: int) -> None:
        with self._lock:
            self.gates.setdefault(n, threading.Event()).set()


def _request(key, build, results: dict, name: str) -> threading.Thread:
    def run():
        try:
            results[name] = server._coalesced_tree_build(key, build)
        except Exception as exc:
            results[name] = exc
    thread = threading.Thread(target=run, name=name, daemon=True)
    thread.start()
    return thread


@pytest.fixture(autouse=True)
def _clean_slots():
    yield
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
    builds, results = _Builds(), {}
    builds.fail = RuntimeError("store busy")
    first = _request(("home", "p"), builds, results, "first")
    wait_until(lambda: builds.started == [1])
    builds.release(1)
    first.join(10)

    assert isinstance(results["first"], RuntimeError)
    builds.release(2)
    assert server._coalesced_tree_build(("home", "p"), builds) == "tree-2"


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
