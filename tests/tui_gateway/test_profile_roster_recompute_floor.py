"""The roster session-field cache has a recompute FLOOR and single-flight (t_6b58ad7b).

On the 2026-12-04 serve box an active gateway keeps every ``state.db``/WAL in constant
motion, so the ``(mtime_ns, size)`` signature never settled and EVERY 5s roster poll on
EVERY connection recomputed every profile's session fields (a fresh sqlite open plus a
probe per profile). ``profiles.list`` ate ~39% of serve's CPU, starved the 8-worker RPC
pool, and session resume timed out. The cache therefore changes contract. A change becomes
visible within the floor instead of on the very next poll, and concurrent recomputes of
one profile collapse into one. These tests pin the new semantics.
"""
from __future__ import annotations

import os
import threading
import time

import pytest

import tui_gateway.server as srv
from persistence_assembly import open_persistence, profile_scope
from tui_gateway import profile_roster_cache as cache
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import wait_until


@pytest.fixture(autouse=True)
def _clean_cache():
    cache.invalidate()
    yield
    cache.invalidate()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    # build_alias_map() scans Path.home()/.local/bin for `hermes*` wrappers — a dev box
    # has a node shim there whose realpath lands inside ~/.hermes, and the real-home
    # guard refuses to READ it (PATH dirs are exempt for metadata stats only). Aliases
    # are meaningless under a tmp HERMES_HOME; point the scan at an empty dir.
    monkeypatch.setattr("hermes_cli.profiles._get_wrapper_dir", lambda: tmp_path / "wrappers")
    (tmp_path / "profiles" / "bob").mkdir(parents=True)
    return tmp_path


def _seed(profile_dir, session_id: str, title: str, text: str = "hello") -> None:
    with open_persistence(profile_scope(home=profile_dir)) as db:
        seed_session(db, session_id, "cli", title=title)
        seed_messages(db, session_id, {"role": "user", "content": text})


def _row(name):
    rows = srv._methods["profiles.list"](1, {})["result"]["profiles"]
    return next(p for p in rows if p["name"] == name)


def _settle(profile_dir, age_ns: int = 60 * 1_000_000_000) -> None:
    now = time.time_ns() - age_ns
    for name in ("state.db", "state.db-wal"):
        (profile_dir / name).write_bytes(b"\0" * 4096)
        os.utime(profile_dir / name, ns=(now, now))


def _expire_entries() -> None:
    """Open the stale-serving window WITHOUT a wall-clock sleep (HX013): the floor reads each
    entry's own monotonic stamp (t_6b58ad7b), so back-dating the stamps is exactly what crossing
    the floor does — deterministically, with no race against a loaded runner."""
    past = time.monotonic() - 60.0
    stale: list[dict] = [cache._SESSION_CACHE, cache._READER_SESSION_CACHE, cache._UI_META_CACHE]
    for entry_map in stale:
        for key, (sig, fields, _at) in list(entry_map.items()):
            entry_map[key] = (sig, fields, past)


def _watch_refreshes(monkeypatch):
    """Track every kicked background refresh: ``kicked`` counts threads that started,
    ``settled`` counts threads that RETURNED (the lock-holder cached or refused; the losers
    bounced on the non-blocking lock). A test waits on ``settled`` instead of sleeping a
    guess about when the refresh thread finished storing."""
    kicked, settled = [], []
    real = cache._refresh_value

    def spy(*args, **kwargs):
        kicked.append(1)
        try:
            return real(*args, **kwargs)
        finally:
            settled.append(1)

    monkeypatch.setattr(cache, "_refresh_value", spy)  # looked up at kick time
    return kicked, settled


# ---------------------------------------------------------------------------
# floor. a churning store recomputes at most once per floor
# ---------------------------------------------------------------------------

def test_a_churning_store_is_recomputed_at_most_once_per_floor(tmp_path, monkeypatch):
    """A new-but-untrustworthy signature (a store that keeps moving) inside the floor
    must serve the previous value instead of re-reading — that re-read was the fire."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 5.0)
    calls = []

    def compute():
        calls.append(1)
        return {"n": len(calls)}

    assert cache.cached_session_fields(tmp_path, compute, signature=("a",)) == {"n": 1}
    assert cache.cached_session_fields(tmp_path, compute, signature=("b",)) == {"n": 1}
    assert len(calls) == 1


def test_an_expired_floor_recomputes_even_with_the_same_signature(tmp_path, monkeypatch):
    """The floor bounds staleness; it never extends the signature cache's life. With the
    floor at zero, a settled store still serves on signature equality, a moved store recomputes."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.0)
    calls = []

    def compute():
        calls.append(1)
        return {"n": len(calls)}

    cache.cached_session_fields(tmp_path, compute, signature=("a",))
    cache.cached_session_fields(tmp_path, compute, signature=("a",))
    cache.cached_session_fields(tmp_path, compute, signature=("b",))
    assert len(calls) == 2


def test_invalidate_overrides_the_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 60.0)
    calls = []

    def compute():
        calls.append(1)
        return {"n": len(calls)}

    cache.cached_session_fields(tmp_path, compute, signature=("a",))
    cache.invalidate()
    assert cache.cached_session_fields(tmp_path, compute, signature=("a",)) == {"n": 2}


def test_a_volatile_store_signature_is_served_for_the_floor_only(tmp_path, monkeypatch):
    """A store written this very tick cannot be signature-matched, but its value is still
    usable for the floor window. Past the floor the PREVIOUS value keeps serving while a
    background recompute runs (t_defe0b51): the poll never pays the store read itself."""
    (tmp_path / "state.db").write_bytes(b"\0" * 4096)  # mtime = now, so racy
    assert cache.store_signature(tmp_path) == cache.VOLATILE

    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 30.0)
    calls = []

    def compute():
        calls.append(1)
        return {"n": len(calls)}

    cache.cached_session_fields(tmp_path, compute)
    cache.cached_session_fields(tmp_path, compute)
    assert len(calls) == 1

    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.05)
    _expire_entries()  # past the floor by stamp (HX013); floor <= 0 would still mean no stale serving
    # Past the floor: served the previous value at once, refresh runs off the request path.
    assert cache.cached_session_fields(tmp_path, compute) == {"n": 1}
    wait_until(lambda: cache.cached_session_fields(tmp_path, compute)["n"] >= 2,
               what="background refresh of a volatile store")


def test_a_stale_hit_never_waits_on_a_slow_recompute(tmp_path, monkeypatch):
    """The t_defe0b51 acceptance shape: a hot store whose recompute takes seconds. Once an entry
    exists, the polling reader is answered from it IMMEDIATELY — before the slow recompute
    finishes — because the recompute runs on a background thread."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.05)
    (tmp_path / "state.db").write_bytes(b"\0" * 4096)  # VOLATILE: churns on every tick
    started, gate = threading.Event(), threading.Event()
    calls = []

    def compute():
        calls.append(1)
        if len(calls) > 1:  # the store read went slow (cold page cache, WAL replay)
            started.set()
            gate.wait(5)
        return {"n": len(calls)}

    assert cache.cached_session_fields(tmp_path, compute) == {"n": 1}  # cold: computes inline

    _expire_entries()  # past the tiny floor by stamp (HX013): the stale-serving window is open
    t0 = time.monotonic()
    assert cache.cached_session_fields(tmp_path, compute) == {"n": 1}  # stale, served at once
    assert time.monotonic() - t0 < 0.5, "the reader paid for the slow recompute"
    assert started.wait(5), "no background refresh was kicked"
    assert len(calls) == 2
    gate.set()


def test_concurrent_stale_readers_trigger_one_refresh(tmp_path, monkeypatch):
    """Single-flight holds off-path too: a whole roster poll's worth of stale readers collapses
    into ONE background recompute; the rest are served the previous value."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.05)
    (tmp_path / "state.db").write_bytes(b"\0" * 4096)
    started, gate = threading.Event(), threading.Event()
    kicked, settled = _watch_refreshes(monkeypatch)
    calls = []

    def compute():
        calls.append(1)
        if len(calls) > 1:
            started.set()
            gate.wait(5)
        return {"n": len(calls)}

    cache.cached_session_fields(tmp_path, compute)  # cold: computed inline, no kick (no entry existed)
    _expire_entries()  # past the tiny floor by stamp (HX013): stale serving is live
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(
        cache.cached_session_fields(tmp_path, compute))) for _ in range(6)]
    for t in threads:
        t.start()
    assert started.wait(5)
    for t in threads:
        t.join(5)
    gate.set()

    assert answers == [{"n": 1}] * 6, "a stale reader was made to wait for / pay the recompute"
    # Every kicked refresh has RETURNED — the winner cached, five losers bounced on the
    # non-blocking lock — so the compute count is CLOSED, not sleeping a guess: a late
    # second acquire (the shape the old sleep(0.2) raced) must land calls==3 before
    # settled==6 can hold. Six kicks, one recompute.
    assert wait_until(lambda: len(kicked) == 6 and len(settled) == 6,
                      what="all six kicked refreshes to settle")
    assert len(calls) == 2, "concurrent stale readers each started their own recompute"


def test_a_failing_refresh_keeps_serving_the_previous_value(tmp_path, monkeypatch):
    """A background recompute that raises must not poison the cache: readers keep getting the
    last good fields, and a later call retries."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.05)
    (tmp_path / "state.db").write_bytes(b"\0" * 4096)
    calls = []

    def compute():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("store unreadable mid-churn")
        return {"n": len(calls)}

    assert cache.cached_session_fields(tmp_path, compute) == {"n": 1}
    _expire_entries()  # past the tiny floor by stamp (HX013)
    assert cache.cached_session_fields(tmp_path, compute) == {"n": 1}  # stale served; refresh #2 raises
    assert wait_until(lambda: cache.cached_session_fields(tmp_path, compute)["n"] >= 3,
                      what="retry after a failed background refresh")  # kick #3 succeeds


def test_an_invalidate_during_a_refresh_is_not_overwritten_by_it(tmp_path, monkeypatch):
    """t_bd031f52 seam race: a background refresh that read the store BEFORE a mutation (and
    would store AFTER the targeted invalidate) must not re-cache its pre-write fields."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.05)
    (tmp_path / "state.db").write_bytes(b"\0" * 4096)
    started, gate = threading.Event(), threading.Event()
    _kicked, settled = _watch_refreshes(monkeypatch)
    calls = []

    def compute():
        calls.append(1)
        if len(calls) > 1:
            started.set()
            gate.wait(5)
        return {"n": len(calls)}

    cache.cached_session_fields(tmp_path, compute)          # seed entry
    _expire_entries()  # past the tiny floor by stamp (HX013)
    assert cache.cached_session_fields(tmp_path, compute) == {"n": 1}  # kicks refresh (reads pre-write)
    assert started.wait(5)
    cache.invalidate(tmp_path)                              # the seam: mutation lands mid-refresh
    gate.set()
    # Deterministic where the old sleep(0.1) guessed: the refresh thread has RETURNED —
    # its generation check and cache-write attempt are both behind it — before the next
    # read runs. (wait_until(len(calls)==2 only proves compute started, not that the
    # storing phase finished: the very race this test pins.)
    assert wait_until(lambda: len(settled) == 1, what="the mid-refresh thread to settle")
    # Without the generation guard the dropped entry would be back (pre-write n=2) and this VOLATILE
    # read would serve it; with the guard the entry stays gone and the read recomputes synchronously.
    assert cache.cached_session_fields(tmp_path, compute) == {"n": 3}, \
        "a pre-write background refresh re-cached its stale fields over an invalidation"


def test_a_refresh_spawn_that_fails_serves_stale(tmp_path, monkeypatch):
    """D2 (review round 1): _schedule_refresh launched its thread UNGUARDED on the request
    path, so a Thread.start() failure under thread pressure raised out of the poll instead of
    serving stale (probe B1). There is no flag to strand here, so no wedge (B2/B3) — but a
    kick that cannot kick must degrade exactly like the refresh itself degrades: previous
    value now, retry on the next expired read."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.05)
    (tmp_path / "state.db").write_bytes(b"\0" * 4096)  # VOLATILE: churns on every tick
    from agent import memory_provider

    real_spawn = memory_provider.spawn_context_thread
    calls = []

    def compute():
        calls.append(1)
        return {"n": len(calls)}

    def _boom(*args, **kwargs):
        raise RuntimeError("can't start new thread (test)")

    assert cache.cached_session_fields(tmp_path, compute) == {"n": 1}  # cold: inline compute
    _expire_entries()  # past the tiny floor by stamp (HX013): the stale-serving window is open
    monkeypatch.setattr(memory_provider, "spawn_context_thread", _boom)

    assert cache.cached_session_fields(tmp_path, compute) == {"n": 1}  # poll survives, stale served
    assert len(calls) == 1, "a failed kick somehow recomputed on the request path"

    monkeypatch.setattr(memory_provider, "spawn_context_thread", real_spawn)
    assert wait_until(lambda: cache.cached_session_fields(tmp_path, compute)["n"] >= 2,
                      what="re-kick after a failed refresh spawn")


def test_an_invalidate_between_the_guard_check_and_the_store_is_undone(tmp_path, monkeypatch):
    """D3 (review round 1): the refresh's generation CHECK and its cache STORE are not atomic
    against invalidate() (a different lock). The shipped sibling test lands the invalidation
    BEFORE the check; this one lands it strictly INSIDE the window. The copier is evaluated
    after the check and before the assignment, so invalidating from inside it fires exactly
    there (no production delay-injection needed). The pre-write entry the seam just dropped as
    stale must not survive the refresh: without the post-store re-check it reappears with
    pre-write fields, hiding this process's write behind the floor — the exact claim the module
    docstring makes absolute."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.05)
    (tmp_path / "state.db").write_bytes(b"\0" * 4096)  # VOLATILE for the whole test
    _kicked, settled = _watch_refreshes(monkeypatch)
    calls = []

    def compute():
        calls.append(1)
        return {"n": len(calls)}

    key = str(tmp_path)
    fired = []

    def copier(fields):
        if len(calls) > 1:  # only the BACKGROUND refresh's copy fires the mutation seam
            cache.invalidate(tmp_path)
            fired.append(1)
        return dict(fields)

    # _cached directly: the public helper hard-codes copier=dict, and the copier is the seam
    # that runs strictly between the generation check and the store.
    args = (cache._SESSION_CACHE, key, cache.VOLATILE, compute, copier)
    kwargs = {"floor": 0.05, "sig_fn": lambda: cache.store_signature(tmp_path)}
    assert cache._cached(*args, **kwargs) == {"n": 1}  # cold: inline compute (copier no-op)
    _expire_entries()
    assert cache._cached(*args, **kwargs) == {"n": 1}  # VOLATILE past floor: stale served, kicked
    assert wait_until(lambda: len(settled) == 1, what="the background refresh to settle")
    assert fired, "test premise: the copier seam never ran inside the background refresh"
    assert key not in cache._SESSION_CACHE, \
        "a pre-write refresh re-cached over an invalidate() that landed between check and store"
    # And the drop forces a fresh synchronous recompute (the seam contract's next-poll promise).
    assert cache._cached(*args, **kwargs) == {"n": 3}


def test_no_store_never_caches_and_picks_a_new_file_up(tmp_path, monkeypatch):
    """Preserved from the old contract. With nothing to key on the cache must not hold
    the value, or a store created later would stay invisible."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 60.0)
    calls = []

    def compute():
        calls.append(1)
        return {"n": len(calls)}

    cache.cached_session_fields(tmp_path, compute)
    assert cache.cached_session_fields(tmp_path, compute) == {"n": 2}


# ---------------------------------------------------------------------------
# single-flight. concurrent callers compute once
# ---------------------------------------------------------------------------

def test_concurrent_recomputes_collapse_into_one(tmp_path, monkeypatch):
    """floor 0 forces a compute attempt per call, isolating the flight. While one thread
    computes, the others must WAIT on it and reuse the result, not race it."""
    _settle(tmp_path)
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 0.0)
    gate = threading.Event()
    entered = threading.Event()
    calls = []
    results = []
    attempts = []

    def compute():
        calls.append(1)
        entered.set()
        gate.wait(5)
        return {"n": len(calls)}

    def go():
        attempts.append(1)  # crossed into the cache; blocked callers never reach compute
        results.append(cache.cached_session_fields(tmp_path, compute))

    workers = [threading.Thread(target=go) for _ in range(3)]
    for w in workers:
        w.start()
    # Condition-based (HX013): wait until all three callers have entered the cache.
    # One is computing (entered); the others are parked on the flight lock, so a
    # racy second compute would already have appended to `calls`.
    wait_until(lambda: len(attempts) == 3 and entered.is_set(),
               what="all three callers to reach the cache")
    assert len(calls) == 1
    gate.set()
    for w in workers:
        w.join(5)

    assert len(calls) == 1
    assert results == [{"n": 1}] * 3


# ---------------------------------------------------------------------------
# handler level. the accepted staleness window, and no store-file side effects
# ---------------------------------------------------------------------------

def test_a_write_inside_the_floor_shows_up_after_it(home, monkeypatch):
    """The accepted cost of the floor. the roster may paint a preview up to one floor old.
    A profile write must become visible once the floor passes (or on invalidate())."""
    monkeypatch.setattr(cache, "_MIN_RECOMPUTE_SECONDS", 60.0)
    bob = home / "profiles" / "bob"
    _seed(bob, "20261204_000001_a", "first chat")
    assert _row("bob")["last_session"]["title"] == "first chat"

    _seed(bob, "20261204_000002_b", "second chat")
    assert _row("bob")["last_session"]["title"] == "first chat"  # inside the floor

    cache.invalidate()
    assert _row("bob")["last_session"]["title"] == "second chat"


def test_polling_a_profile_without_a_store_creates_no_files(home):
    """The roster path opens stores read-only; a missing store must stay missing (an
    empty sidecar here would resurrect the signature churn this cache exists to damp)."""
    bare = home / "profiles" / "bare"
    bare.mkdir()
    (bare / "config.yaml").write_text("model:\n  provider: openai\n", encoding="utf-8")

    assert _row("bare")["last_session"] is None

    assert not (bare / "state.db").exists()
    assert not (bare / "state.db-wal").exists()
    assert not (bare / "state.db-shm").exists()
