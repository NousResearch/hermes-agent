"""``list_profiles_cached()``. single-flight plus a short TTL for polled roster callers.

``profiles.list`` runs on every client's 5s roster poll, and each pass resolves gateway
liveness for EVERY profile home (flock + /proc identity per home). Measured on the
2026-12-04 serve box that walk cost ~365-420 ms over 14 homes, uncached, so three
concurrent clients alone kept the 8-worker RPC pool saturated (deployed 050da3090a49).
The cached wrapper must therefore: collapse concurrent callers into ONE walk, serve
inside the TTL without walking, expire, be bypassable with ttl<=0, hand callers a list
they may sort/filter without poisoning the cache, and be droppable when a mutation
(create/delete/rename/meta write) makes the last walk stale.

The fake walk stays patched onto the ``hermes_cli.profiles`` facade: that is the seam
production code reaches through (``roster_cache._walk`` late-imports the facade).
"""
from __future__ import annotations

import threading
import time

import pytest

from hermes_cli import profiles as profiles_mod
from hermes_cli.profiles import roster_cache
from tests.waiting import wait_until


class _Clock:
    """Monotonic clock the test advances by hand — TTL expiry without wall-clock waits."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture(autouse=True)
def _clean_list_cache():
    roster_cache.invalidate_profile_list_cache()
    yield
    roster_cache.invalidate_profile_list_cache()


class _FakeList:
    """Counts underlying walks; blocks each walk on a gate the test controls."""

    def __init__(self):
        self.calls: list[bool] = []
        self.entered = threading.Event()
        self.gate = threading.Event()

    def __call__(self, *, lazy_skill_count: bool = False):
        self.calls.append(lazy_skill_count)
        self.entered.set()
        self.gate.wait(5)
        return [f"row{len(self.calls)}"]


def test_concurrent_callers_trigger_one_walk(monkeypatch):
    fake = _FakeList()
    monkeypatch.setattr(profiles_mod, "list_profiles", fake)

    results: list = []
    go = lambda: results.append(roster_cache.list_profiles_cached(ttl=5.0))

    t1 = threading.Thread(target=go)
    t2 = threading.Thread(target=go)
    t1.start()
    assert fake.entered.wait(5)  # t1 owns the walk; t2 arrives into a busy cache
    t2.start()
    fake.gate.set()
    t1.join(5)
    t2.join(5)
    assert not t1.is_alive() and not t2.is_alive()

    # Exactly one walk, always lazy for polled callers. A cache that let t2 start its
    # own walk would show two entries here no matter how the threads were scheduled.
    assert fake.calls == [True]
    assert results == [["row1"], ["row1"]]


def test_second_call_inside_the_ttl_does_not_walk(monkeypatch):
    fake = _FakeList()
    fake.gate.set()
    monkeypatch.setattr(profiles_mod, "list_profiles", fake)

    first = roster_cache.list_profiles_cached(ttl=30.0)
    second = roster_cache.list_profiles_cached(ttl=30.0)

    assert fake.calls == [True]
    assert first == second == ["row1"]


def test_the_ttl_expires(monkeypatch):
    """Expiry is driven by a fake clock, not by sleeping: the TTL contract is about
    monotonic time, so the test advances exactly that. Since t_defe0b51 an expired entry
    SERVES its previous value immediately and the re-walk runs on a background thread —
    a polled caller never pays the walk."""
    fake = _FakeList()
    fake.gate.set()
    monkeypatch.setattr(profiles_mod, "list_profiles", fake)
    clock = _Clock()
    monkeypatch.setattr(roster_cache, "time", clock)

    roster_cache.list_profiles_cached(ttl=0.05)     # walks, caches until t=0.05
    roster_cache.list_profiles_cached(ttl=0.05)     # inside the TTL: no walk
    assert len(fake.calls) == 1
    clock.advance(0.06)                             # past the deadline
    third = roster_cache.list_profiles_cached(ttl=0.05)

    assert third == ["row1"], "an expired poll was made to wait on the re-walk"
    assert wait_until(lambda: len(fake.calls) == 2, what="background re-walk"), \
        "expiry must still re-walk, off the request path"
    assert wait_until(lambda: roster_cache.list_profiles_cached(ttl=60.0) == ["row2"],
                      what="background re-walk landing")


def test_an_expired_cache_serves_while_a_slow_walk_runs(monkeypatch):
    """The acceptance shape: the walk went slow (cold multi-GB stores). Expired polls are
    answered from the previous roster in microseconds, not by waiting for the walk."""
    fake = _FakeList()
    fake.gate.set()
    monkeypatch.setattr(profiles_mod, "list_profiles", fake)
    clock = _Clock()
    monkeypatch.setattr(roster_cache, "time", clock)

    assert roster_cache.list_profiles_cached(ttl=10.0) == ["row1"]  # cold walk, inline
    fake.gate.clear()                                               # the next walk goes slow
    clock.advance(11.0)                                             # TTL expired

    t0 = time.monotonic()
    assert roster_cache.list_profiles_cached(ttl=10.0) == ["row1"]  # stale, served at once
    assert time.monotonic() - t0 < 0.5, "the poll paid for the slow walk"
    assert wait_until(lambda: len(fake.calls) == 2, what="background walk started")

    fake.gate.set()
    assert wait_until(lambda: roster_cache.list_profiles_cached(ttl=60.0) == ["row2"],
                      what="background walk landing")


def test_expired_readers_share_one_background_walk(monkeypatch):
    """A whole poll cycle's worth of expired readers kicks exactly ONE re-walk; the rest are
    served the previous roster without blocking."""
    fake = _FakeList()
    fake.gate.set()
    monkeypatch.setattr(profiles_mod, "list_profiles", fake)
    clock = _Clock()
    monkeypatch.setattr(roster_cache, "time", clock)

    roster_cache.list_profiles_cached(ttl=10.0)
    fake.gate.clear()
    clock.advance(11.0)
    assert roster_cache.list_profiles_cached(ttl=10.0) == ["row1"]  # expired reader kicked the walk
    assert wait_until(lambda: len(fake.calls) == 2)

    answers: list = []
    threads = [threading.Thread(target=lambda: answers.append(
        roster_cache.list_profiles_cached(ttl=10.0))) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)

    assert answers == [["row1"]] * 5
    # HX013-safe quiescence (replaces a sleep(0.2) guess): the kick decision is SYNCHRONOUS
    # under the cache lock — an expired reader kicks only while `busy` is False — and walk #2
    # claimed busy on the first kick and holds it until it lands. All five readers are joined
    # while busy is still True, so none of them can have kicked a duplicate walk; the landing
    # below then proves the one walk was enough (a third call would push the count to 3).
    assert roster_cache._PROFILE_LIST_CACHE["busy"] is True
    fake.gate.set()
    assert wait_until(lambda: roster_cache.list_profiles_cached(ttl=60.0) == ["row2"],
                      what="the one shared walk landing")
    assert len(fake.calls) == 2, "expired readers kicked duplicate background walks"


def test_a_failed_background_walk_keeps_serving_and_retries(monkeypatch):
    """A raising background walk must not poison the cache or strand the single-flight:
    readers keep getting the previous roster, and a later expired read re-kicks."""

    class _Flaky(_FakeList):
        def __call__(self, *, lazy_skill_count: bool = False):
            self.calls.append(lazy_skill_count)
            if len(self.calls) == 2:  # the background walk raises
                raise RuntimeError("walk hit a cold multi-GB store and died")
            self.entered.set()
            self.gate.wait(5)
            return ["row1"] if len(self.calls) == 1 else ["row2"]  # the retry yields row2

    fake = _Flaky()
    fake.gate.set()
    monkeypatch.setattr(profiles_mod, "list_profiles", fake)
    clock = _Clock()
    monkeypatch.setattr(roster_cache, "time", clock)

    assert roster_cache.list_profiles_cached(ttl=10.0) == ["row1"]
    clock.advance(11.0)
    assert roster_cache.list_profiles_cached(ttl=10.0) == ["row1"]  # background walk raised
    assert wait_until(lambda: roster_cache.list_profiles_cached(ttl=60.0) == ["row2"],
                      what="re-kick after a failed background walk")


def test_a_failed_refresh_spawn_serves_stale_and_leaves_no_stranded_claim(monkeypatch):
    """D1 (review round 1): the expired-kick committed ``busy`` and launched the walk thread
    UNGUARDED, so one ``Thread.start()`` failure (``can't start new thread`` under thread/memory
    pressure) left ``busy`` True with no thread behind it — the roster then never refreshed
    again, and after the next mutation invalidation every cold poll blocked forever on
    ``_PROFILE_LIST_COND`` (8 blocked polls stop the RPC pool: the Dec-4 incident made
    permanent), while the poll that kicked FAILED instead of serving stale. A failed kick must
    serve the previous roster, release the claim, stay recoverable after an invalidation, and
    re-kick once threads can spawn again."""
    from agent import memory_provider

    fake = _FakeList()
    fake.gate.set()
    monkeypatch.setattr(profiles_mod, "list_profiles", fake)
    clock = _Clock()
    monkeypatch.setattr(roster_cache, "time", clock)
    real_spawn = memory_provider.spawn_context_thread

    def _boom(*args, **kwargs):
        raise RuntimeError("can't start new thread (test)")

    assert roster_cache.list_profiles_cached(ttl=10.0) == ["row1"]  # cold walk, inline
    monkeypatch.setattr(memory_provider, "spawn_context_thread", _boom)
    clock.advance(11.0)  # expired: this poll tries to kick the background re-walk

    assert roster_cache.list_profiles_cached(ttl=10.0) == ["row1"]  # kick failed; stale SERVED
    assert roster_cache._PROFILE_LIST_CACHE["busy"] is False, "the failed kick stranded the claim"

    # The wedge probe (probe A5): after a mutation invalidation the next poll walks on its own
    # thread. With the flag stranded it parked in _PROFILE_LIST_COND.wait() — no timeout, no
    # notifier — forever.
    roster_cache.invalidate_profile_list_cache()
    assert roster_cache.list_profiles_cached(ttl=10.0) == ["row2"]

    # Recovery (probe A3): once launches work, an expired poll re-kicks and the roster moves.
    monkeypatch.setattr(memory_provider, "spawn_context_thread", real_spawn)
    clock.advance(11.0)
    assert roster_cache.list_profiles_cached(ttl=10.0) == ["row2"]  # stale again; kick #2 lands
    assert wait_until(lambda: roster_cache.list_profiles_cached(ttl=60.0) == ["row3"],
                      what="the re-kicked walk after a failed spawn")


def test_ttl_zero_bypasses_entirely(monkeypatch):
    fake = _FakeList()
    fake.gate.set()
    monkeypatch.setattr(profiles_mod, "list_profiles", fake)

    for _ in range(3):
        roster_cache.list_profiles_cached(ttl=0)

    assert len(fake.calls) == 3


def test_invalidation_drops_the_entry(monkeypatch):
    fake = _FakeList()
    fake.gate.set()
    monkeypatch.setattr(profiles_mod, "list_profiles", fake)

    roster_cache.list_profiles_cached(ttl=60.0)
    roster_cache.invalidate_profile_list_cache()
    roster_cache.list_profiles_cached(ttl=60.0)

    assert len(fake.calls) == 2


def test_callers_get_a_list_they_may_mutate(monkeypatch):
    fake = _FakeList()
    fake.gate.set()
    monkeypatch.setattr(profiles_mod, "list_profiles", fake)

    first: list = roster_cache.list_profiles_cached(ttl=60.0)
    first.append("injected")
    first.clear()

    assert roster_cache.list_profiles_cached(ttl=60.0) == ["row1"]


def test_a_mutation_during_a_walk_is_not_answered_with_a_recached_stale_row(monkeypatch):
    """create/delete/rename can land WHILE a walk is in flight. The walking caller may
    be answered from its own result, but the cache must not re-store a roster that a
    mutation already declared stale — the next caller must re-walk."""
    fake = _FakeList()
    monkeypatch.setattr(profiles_mod, "list_profiles", fake)

    results: list = []
    t1 = threading.Thread(target=lambda: results.append(
        roster_cache.list_profiles_cached(ttl=60.0)))
    t1.start()
    assert fake.entered.wait(5)          # walk in flight
    roster_cache.invalidate_profile_list_cache()  # mutation lands mid-walk
    fake.gate.set()
    t1.join(5)

    assert results == [["row1"]]          # walking caller still answered
    assert roster_cache.list_profiles_cached(ttl=60.0) == ["row2"]  # re-walked, not stale
    assert len(fake.calls) == 2
