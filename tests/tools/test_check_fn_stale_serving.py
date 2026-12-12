"""A sparse-traffic turn must not pay the serial check_fn sweep.

Raw pm agent.log evidence (card t_8afb9945, wiki analysis voice-gap-server-side-2026-12-09):
17 INFO "check_fn ... returned False" lines across 7.7 s inside ONE voice-turn build — the
cache-miss signature of ``_check_fn_cached`` — because voice turns are sparser than the 30 s
TTL, so every turn re-probed every availability check serially on the turn's critical path.
Expired verdicts must serve at once while a background refresh re-probes
(stale-while-revalidate).

Verdicts below seed ``False`` where staleness is the point: a False verdict never earns the
failure-grace serve, so a regression cannot hide behind the grace machinery (measured during
authoring: a True seed + gated probe passes on the old code purely because the probe timeout
becomes a grace-flake True).

Counts reset at ``arm()``: the refresh's OWN re-probe is call #1. Background refresh arrival is
observed via ``wait_until`` (never an immediately-after-read call count: the refresh thread is
started, not joined, so it can legally lag the reading thread by milliseconds).
"""

import queue
import threading
import time

import pytest

from tests.waiting import wait_until
from tools import registry as registry_module
from tools.registry import check_fn_verdict_window, invalidate_check_fn_cache, no_cache_check_fn


class _Clock:
    """Stand-in for the ``time`` module inside tools.registry: tests move ``monotonic`` by hand,
    so TTL/grace/stale-window arithmetic is exact and no test sleeps against a TTL."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _Probe:
    """Counted availability probe whose answer a test can hold open (gate) longer than the
    probe budget: a caller that still probes synchronously takes the full timeout there, while
    a stale-serving caller returns in milliseconds — which is what the elapsed pins below read."""

    def __init__(self, value=False, gated=False):
        self.value, self.gated = value, gated
        self.calls = 0
        self.release = threading.Event()

    def arm(self, value, gated):
        self.calls = 0
        self.release.clear()
        self.value, self.gated = value, gated

    def __call__(self):
        self.calls += 1
        if self.gated:
            self.release.wait(30)
        return self.value


class _PoisonousProbe:
    """Counts calls; once armed raises ``SystemExit`` — a non-``Exception`` BaseException that
    ``_call_check_fn`` deliberately re-raises to its caller, which on the background path means
    onto the refresh drainer's own thread."""

    def __init__(self):
        self.calls = 0
        self.armed = False

    def __call__(self):
        self.calls += 1
        if self.armed:
            raise SystemExit("poisoned probe")
        return False


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(registry_module, "time", fake)
    return fake


@pytest.fixture(autouse=True)
def _clean_check_fn_state():
    invalidate_check_fn_cache()
    yield
    invalidate_check_fn_cache()
    queue_ = getattr(registry_module, "_refresh_queue", None)
    if queue_ is not None:
        while True:
            try:
                queue_.get_nowait()
            except queue.Empty:
                break
    getattr(registry_module, "_check_fn_refreshing", set()).clear()


def _key(fn):
    return (fn, registry_module.check_fn_cache_scope())


def _recorded_verdict(fn, default):
    entry = registry_module._check_fn_cache.get(_key(fn))
    return entry[1] if entry is not None else default


def _call_now(probe):
    """``_check_fn_cached`` plus the REAL seconds it kept the caller waiting."""
    started = time.perf_counter()
    verdict = registry_module._check_fn_cached(probe)
    return verdict, time.perf_counter() - started


def test_expired_verdict_answers_at_once_while_a_background_refresh_reprobes(clock):
    probe = _Probe(value=False)
    assert registry_module._check_fn_cached(probe) is False
    probe.arm(True, gated=True)
    clock.advance(registry_module._CHECK_FN_TTL_SECONDS + 1)

    verdict, waited = _call_now(probe)
    assert waited < 1.0, f"the caller waited {waited:.1f}s on a probe instead of the cached verdict"
    assert verdict is False

    # The re-probe happens off the caller's path: gated, so it blocks until released — the
    # caller above already answered while this one is still stuck inside the probe.
    wait_until(lambda: probe.calls >= 1, what="background re-probe started off the caller's thread")
    probe.release.set()
    probe.gated = False
    wait_until(lambda: _recorded_verdict(probe, False) is True,
               what="background refresh landed the new verdict")
    clock.advance(1.0)  # the refreshed entry is inside the fresh window again
    assert registry_module._check_fn_cached(probe) is True


def test_five_stale_reads_schedule_one_refresh(clock):
    probe = _Probe(value=False)
    assert registry_module._check_fn_cached(probe) is False
    probe.arm(True, gated=True)
    clock.advance(registry_module._CHECK_FN_TTL_SECONDS + 1)

    assert [registry_module._check_fn_cached(probe) for _ in range(5)] == [False] * 5
    wait_until(lambda: probe.calls >= 1, what="the single scheduled refresh started")
    # The in-flight refresh holds the single-flight claim: further stale reads must not pile up.
    assert [registry_module._check_fn_cached(probe) for _ in range(3)] == [False] * 3
    probe.release.set()
    probe.gated = False
    wait_until(lambda: not registry_module._check_fn_refreshing, what="refresh bookkeeping cleared")
    assert probe.calls == 1, "stale reads started more than one refresh for one key"
    clock.advance(1.0)
    assert registry_module._check_fn_cached(probe) is True  # the refresh landed the truth


def test_no_stale_material_the_caller_waits_for_the_truth(clock):
    probe = _Probe(value=True, gated=True)
    out = {}
    caller = threading.Thread(target=lambda: out.setdefault("v", registry_module._check_fn_cached(probe)))
    caller.start()
    assert not caller.join(0.3), "first-ever verdict answered without probing (no stale material exists)"
    probe.release.set()
    caller.join(10)
    assert out["v"] is True and probe.calls == 1


def test_verdict_older_than_the_stale_cap_blocks(clock):
    probe = _Probe(value=False)
    assert registry_module._check_fn_cached(probe) is False
    probe.arm(True, gated=True)
    clock.advance(registry_module._CHECK_FN_STALE_MAX_SECONDS + 1)

    out = {}
    caller = threading.Thread(target=lambda: out.setdefault("v", registry_module._check_fn_cached(probe)))
    caller.start()
    assert not caller.join(0.3), "an over-old verdict was served stale instead of re-probing"
    probe.release.set()
    caller.join(10)
    assert out["v"] is True and probe.calls == 1


def test_stale_serve_bounds_verdict_reuse_by_the_grace_window(clock):
    probe = _Probe(value=False)
    with check_fn_verdict_window() as window:
        assert registry_module._check_fn_cached(probe) is False
    assert window[0] == clock.now + registry_module._CHECK_FN_TTL_SECONDS  # existing fresh semantics

    probe.arm(False, gated=False)
    clock.advance(registry_module._CHECK_FN_TTL_SECONDS + 1)
    with check_fn_verdict_window() as stale_window:
        assert registry_module._check_fn_cached(probe) is False
    assert stale_window[0] <= clock.now + registry_module._CHECK_FN_GRACE_REUSE_SECONDS, \
        "a stale-served verdict may not keep a built tool list alive past one refresh cycle"


def test_invalidate_drops_stale_material(clock):
    probe = _Probe(value=False)
    assert registry_module._check_fn_cached(probe) is False
    invalidate_check_fn_cache()
    probe.arm(True, gated=False)
    clock.advance(registry_module._CHECK_FN_TTL_SECONDS + 1)
    assert registry_module._check_fn_cached(probe) is True


def test_background_flake_restamps_without_moving_last_good(clock):
    probe = _Probe(value=True)
    assert registry_module._check_fn_cached(probe) is True
    key = _key(probe)
    last_good = registry_module._check_fn_last_good[key]

    probe.arm(False, gated=False)
    clock.advance(40.0)  # inside the 60 s failure grace
    assert registry_module._check_fn_cached(probe) is True  # stale True; refresh in background

    wait_until(lambda: registry_module._check_fn_cache[key][0] > last_good,
               what="background flake re-stamped the entry (else every read re-schedules)")
    assert registry_module._check_fn_cache[key][1] is True, \
        "a grace-window flake must not cache the False verdict"
    assert probe.calls == 1
    assert registry_module._check_fn_last_good[key] == last_good, \
        "background flake moved last-good: a dead backend would never be honored"

    clock.advance(31.0)  # restamped entry re-expired; now 71 s past the last real success
    # Grace over: a stale True must NOT serve — the caller re-probes synchronously and the
    # persistent failure is honored on the spot (the pinned bound for advertising a dead backend).
    assert registry_module._check_fn_cached(probe) is False
    assert probe.calls == 2 and _recorded_verdict(probe, True) is False
    assert registry_module._check_fn_last_good.get(key) in (None, last_good)


def test_stale_true_serves_only_inside_the_failure_grace(clock):
    probe = _Probe(value=True)
    assert registry_module._check_fn_cached(probe) is True
    key = _key(probe)
    first_good = registry_module._check_fn_last_good[key]

    clock.advance(registry_module._CHECK_FN_TTL_SECONDS + 1)  # expired, but inside the grace
    probe.arm(True, gated=True)
    verdict, waited = _call_now(probe)
    assert waited < 1.0 and verdict is True, "an in-grace expired True did not serve stale"
    wait_until(lambda: probe.calls >= 1, what="background re-probe of the healthy backend")
    probe.release.set()
    probe.gated = False
    # The healthy re-probe re-lands True and renews last-good, extending how long later stale
    # True reads may serve — the sweep never reaches the caller's path while the backend answers.
    wait_until(lambda: registry_module._check_fn_last_good[key] > first_good,
               what="refresh re-landed the True verdict")

    probe.arm(False, gated=True)
    clock.advance(registry_module._CHECK_FN_FAILURE_GRACE_SECONDS + 1)  # past the renewed grace
    out = {}
    caller = threading.Thread(target=lambda: out.setdefault("v", registry_module._check_fn_cached(probe)))
    caller.start()
    assert not caller.join(0.3), \
        "a True verdict past its failure grace was served stale: a dead backend stays advertised"
    probe.release.set()
    caller.join(10)
    assert out["v"] is False and probe.calls == 1  # the truth, on the caller's path, once


def test_no_cache_probes_never_serve_stale(clock):
    probe = no_cache_check_fn(_Probe(value=True))
    assert registry_module._check_fn_cached(probe) is True
    clock.advance(registry_module._CHECK_FN_STALE_MAX_SECONDS * 2)
    assert registry_module._check_fn_cached(probe) is True
    assert probe.calls == 2 and not registry_module._check_fn_cache


def test_poison_probe_cannot_wedge_the_refresh_drainer(clock):
    """Review round 1 (measured): with only a bare ``finally`` around the drainer's probe call,
    one ``SystemExit``-raising check_fn killed the drainer thread while the alive flag stayed
    True — every later refresh enqueued forever and the 17-probe sweep silently returned
    process-wide. The drainer must outlive its task content."""
    poison, good = _PoisonousProbe(), _Probe(value=False)
    assert registry_module._check_fn_cached(poison) is False  # cold path: truth recorded
    assert registry_module._check_fn_cached(good) is False

    poison.armed = True           # the background re-probe raises SystemExit on the drainer
    good.arm(True, gated=False)   # the healthy key's refresh must still land afterwards
    clock.advance(registry_module._CHECK_FN_TTL_SECONDS + 1)

    # Poison is queued FIRST (FIFO, serialized drainer): it is the item that used to be fatal.
    assert registry_module._check_fn_cached(poison) is False  # stale serve, schedules the poison
    assert registry_module._check_fn_cached(good) is False    # stale serve, schedules the healthy

    wait_until(lambda: _recorded_verdict(good, False) is True,
               what="healthy refresh landed after the poison event — pre-fix: 0 calls in 4 s")
    assert _recorded_verdict(poison, True) is False, \
        "the poisoned refresh must leave the recorded verdict untouched, not corrupt it"
    wait_until(lambda: _key(poison) not in registry_module._check_fn_refreshing,
               what="poison key released its single-flight claim (finally leg runs on the raise)")
    # The alive flag must flip on EVERY thread-exit path: the drainer retired over an empty
    # queue after the poison, it did not die with the flag wedged True.
    wait_until(lambda: not registry_module._refresh_worker_alive,
               what="drainer retired cleanly and flipped its liveness flag")
