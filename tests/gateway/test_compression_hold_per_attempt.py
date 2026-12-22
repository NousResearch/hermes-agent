"""The fresh-turn compression hold charges its budget per compression attempt (lock holder).

A slow (delayed) summary that outlives one full turn-hold must not hold every following turn for
another full budget: the attempt keeps running and commits behind its watermark fence either way.
Only a hold that ran the whole budget behind one known holder charges that attempt.
"""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from gateway import run_compression_hold as hold_mod
from gateway.run_busy import GatewayBusySessionMixin

BUDGET = 0.4


class _Runner:
    """Fake runner whose probe reports the holder the way the real probe does (one read)."""

    def __init__(self, lock, generation=1, report_holder=True):
        self._lock = lock
        self.generation = generation
        self.reads = 0
        self.report_holder = report_holder

    async def _session_has_compression_in_flight(self, _key):
        self.reads += 1
        holder = self._lock["holder"]
        if holder is None:
            return False
        if self.report_holder:
            hold_mod.observe_lock_holder(holder)
        return True

    def _is_session_run_current(self, _key, generation):
        return generation == self.generation

    def _hygiene_turn_hold_budget(self):
        return BUDGET


async def _timed_hold(runner, generation=1):
    t0 = time.monotonic()
    ok = await hold_mod.hold_for_inflight_compression(runner, "k", generation)
    return ok, time.monotonic() - t0


@pytest.mark.asyncio
async def test_second_turn_does_not_wait_again_for_same_attempt():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    ok1, w1 = await _timed_hold(runner)
    reads = runner.reads
    ok2, w2 = await _timed_hold(runner)
    assert ok1 and ok2
    assert w1 >= BUDGET * 0.9
    assert w2 < BUDGET * 0.25, w2
    assert runner.reads - reads == 1  # one lock read decides the carried-over turn
    assert lock["holder"] == "attempt-A"  # the attempt is never cancelled or released by the hold


@pytest.mark.asyncio
async def test_new_attempt_gets_a_full_budget():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    await _timed_hold(runner)
    lock["holder"] = "attempt-B"
    ok, w = await _timed_hold(runner)
    assert ok and w >= BUDGET * 0.9


@pytest.mark.asyncio
async def test_commit_inside_budget_charges_nothing():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)

    async def delayed_summary():
        await asyncio.sleep(BUDGET / 4)
        lock["holder"] = None

    task = asyncio.create_task(delayed_summary())
    ok, w = await _timed_hold(runner)
    await task
    assert ok and w < BUDGET
    assert "k" not in getattr(runner, "_compression_hold_spent", {})
    lock["holder"] = "attempt-A"
    ok, w = await _timed_hold(runner)
    assert ok and w >= BUDGET * 0.9


@pytest.mark.asyncio
async def test_displaced_early_hold_does_not_charge_the_attempt():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)

    async def stop():
        await asyncio.sleep(BUDGET / 4)
        runner.generation = 2

    task = asyncio.create_task(stop())
    ok, _ = await _timed_hold(runner, generation=1)
    await task
    assert ok is False
    assert "k" not in getattr(runner, "_compression_hold_spent", {})
    await asyncio.sleep(BUDGET)  # wall time passing does not count as a spent hold
    ok, w = await _timed_hold(runner, generation=2)
    assert ok and w >= BUDGET * 0.9


@pytest.mark.asyncio
async def test_holder_change_during_hold_charges_nobody():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)

    async def swap():
        await asyncio.sleep(BUDGET / 2)
        lock["holder"] = "attempt-B"

    task = asyncio.create_task(swap())
    await _timed_hold(runner)
    await task
    assert "k" not in getattr(runner, "_compression_hold_spent", {})
    ok, w = await _timed_hold(runner)
    assert ok and w >= BUDGET * 0.9


@pytest.mark.asyncio
async def test_hygiene_turn_hold_expiry_charges_the_attempt():
    lock = {"holder": "hyg-attempt"}
    runner = _Runner(lock)
    hold_mod.note_turn_hold_spent(runner, "k", "hyg-attempt")
    ok, w = await _timed_hold(runner)
    assert ok and w < BUDGET * 0.25


@pytest.mark.asyncio
async def test_unknown_holder_keeps_per_turn_budget():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock, report_holder=False)  # stub/erroring probe: identity unknown
    _, w1 = await _timed_hold(runner)
    _, w2 = await _timed_hold(runner)
    assert w1 >= BUDGET * 0.9 and w2 >= BUDGET * 0.9


@pytest.mark.asyncio
async def test_displacement_during_carried_over_hold_still_drops_turn():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    hold_mod.note_turn_hold_spent(runner, "k", "attempt-A")
    runner.generation = 2
    ok, _ = await _timed_hold(runner, generation=1)
    assert ok is False


class _SessionStore:
    def __init__(self, session_key, session_id):
        self._lock = threading.Lock()
        self._entries = {session_key: SimpleNamespace(session_id=session_id)}

    def _ensure_loaded(self):
        return None


class _RealProbeRunner(GatewayBusySessionMixin):
    """Real ``_session_has_compression_in_flight`` over a real state.db compression lock."""

    def __init__(self, store, session_store):
        self.persistence = store
        self.session_store = session_store
        self.generation = 1

    def _is_session_run_current(self, _key, generation):
        return generation == self.generation

    def _hygiene_turn_hold_budget(self):
        return BUDGET


@pytest.mark.asyncio
async def test_real_lock_delayed_summarizer_waits_once_per_attempt(tmp_path):
    from agent.conversation_compression import _compression_lock_holder
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    store = storage_handle(tmp_path)
    sid = "sess-per-attempt"
    seed_session(store, sid, "telegram")
    runner = _RealProbeRunner(store, _SessionStore("k", sid))
    holder = _compression_lock_holder(object())
    assert store.coordination.try_acquire_compression_lock(session_id=sid, holder=holder, ttl_seconds=60)
    release = threading.Event()

    def delayed_summarizer():  # holds the real lock until the test lets its "summary" finish
        release.wait(10)
        store.coordination.release_compression_lock(session_id=sid, holder=holder)

    worker = threading.Thread(target=delayed_summarizer)
    worker.start()
    try:
        waits = [(await _timed_hold(runner))[1] for _ in range(3)]
        assert waits[0] >= BUDGET * 0.9
        assert waits[1] < BUDGET * 0.25 and waits[2] < BUDGET * 0.25, waits
        assert runner._compression_hold_spent["k"] == holder
    finally:
        release.set()
        worker.join(10)
    ok, w = await _timed_hold(runner)  # lock released: clear at once, ledger dropped
    assert ok and w < BUDGET * 0.25 and "k" not in runner._compression_hold_spent
    holder2 = _compression_lock_holder(object())
    assert holder2 != holder
    assert store.coordination.try_acquire_compression_lock(session_id=sid, holder=holder2, ttl_seconds=60)
    try:
        _, w = await _timed_hold(runner)  # a new attempt: full budget again
        assert w >= BUDGET * 0.9
    finally:
        store.coordination.release_compression_lock(session_id=sid, holder=holder2)
