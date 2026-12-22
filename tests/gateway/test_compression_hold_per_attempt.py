"""The fresh-turn compression hold charges its budget per compression attempt (lock holder).

A slow (delayed) summary that outlives one full turn-hold must not hold every following turn for
another full budget: the attempt keeps running and commits behind its watermark fence either way.
An attempt is charged only for time its holder was observed holding while a turn waited; time before
a read first returned it (a stalled read, a predecessor's hold) is never charged to it.
"""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from gateway import run_compression_hold as hold_mod
from gateway.run_busy import GatewayBusySessionMixin
from tests.waiting import async_wait_until

BUDGET = 0.4


class _Runner:
    """Fake runner whose probe reports the holder the way the real probe does (one read)."""

    def __init__(self, lock, generation=1, report_holder=True, budget=BUDGET):
        self._lock = lock
        self.generation = generation
        self.reads = 0
        self.report_holder = report_holder
        self.budget = budget
        self.stall = None  # optional coroutine factory awaited inside the next read, before it reads

    async def _session_has_compression_in_flight(self, _key):
        self.reads += 1
        if self.stall is not None:
            stall, self.stall = self.stall, None
            await stall()
        holder = self._lock["holder"]
        if holder is None:
            return False
        if self.report_holder:
            hold_mod.observe_lock_holder(holder)
        return True

    def _is_session_run_current(self, _key, generation):
        return generation == self.generation

    def _hygiene_turn_hold_budget(self):
        return self.budget


def _observed(runner, key="k"):
    entry = getattr(runner, "_compression_hold_spent", {}).get(key)
    return None if entry is None else (entry.holder, entry.seconds)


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
    assert w2 < BUDGET * 0.5, w2
    # The first read proves the earlier turn's waited tail; a read or two more covers the earlier
    # turn's own first-read latency, which was never charged.
    assert runner.reads - reads <= 3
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

    async def delayed_summary():  # commits once the hold has seen the lock held
        await async_wait_until(lambda: runner.reads >= 1, what="hold saw the held lock")
        lock["holder"] = None

    task = asyncio.create_task(delayed_summary())
    ok, w = await _timed_hold(runner)
    await task
    assert ok and w < BUDGET
    assert _observed(runner) is None
    lock["holder"] = "attempt-A"
    ok, w = await _timed_hold(runner)
    assert ok and w >= BUDGET * 0.9


@pytest.mark.asyncio
async def test_displaced_early_hold_does_not_charge_the_attempt():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)

    async def stop():  # /stop after the hold has observed the holder across two reads
        await async_wait_until(lambda: runner.reads >= 2, what="hold polled the held lock")
        runner.generation = 2

    task = asyncio.create_task(stop())
    ok, _ = await _timed_hold(runner, generation=1)
    await task
    assert ok is False
    assert _observed(runner) is None
    ok, w = await _timed_hold(runner, generation=2)
    assert ok and w >= BUDGET * 0.9


@pytest.mark.asyncio
async def test_cancelled_hold_charges_nothing():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    task = asyncio.create_task(hold_mod.hold_for_inflight_compression(runner, "k", 1))
    await async_wait_until(lambda: runner.reads >= 2, what="hold polled the held lock")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _observed(runner) is None
    ok, w = await _timed_hold(runner)
    assert ok and w >= BUDGET * 0.9


@pytest.mark.asyncio
async def test_holder_change_during_hold_charges_only_the_new_holder_observed_time():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    swapped = {}

    async def swap():  # hand off once the hold has seen A; its next read sees B
        await async_wait_until(lambda: runner.reads >= 1, what="hold saw the held lock")
        lock["holder"] = "attempt-B"
        swapped["at"] = time.monotonic()

    task = asyncio.create_task(swap())
    await _timed_hold(runner)
    ended = time.monotonic()
    await task
    holder, seconds = _observed(runner)
    assert holder == "attempt-B"  # A's time never transfers to B
    assert seconds <= ended - swapped["at"]  # only time B was actually seen holding


@pytest.mark.asyncio
async def test_delayed_first_read_across_handoff_does_not_charge_new_holder():
    """A hands off to B while the first read stalls; B is first seen just before the budget ends."""
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    seen_b = {}

    async def stalled_read():
        await asyncio.sleep(BUDGET * 0.3)  # health: allow HX013 -- the unobserved interval under A is the behaviour under test
        lock["holder"] = "attempt-B"
        await asyncio.sleep(BUDGET * 0.2)  # health: allow HX013 -- B holds unobserved before the stalled read returns
        seen_b["at"] = time.monotonic()

    runner.stall = stalled_read
    ok1, w1 = await _timed_hold(runner)
    ended = time.monotonic()
    assert ok1 and w1 >= BUDGET * 0.9
    after_first = runner._compression_hold_spent["k"]
    ok2, w2 = await _timed_hold(runner)
    # At most half a budget was observed behind B: its next turn still waits about the other half
    # (on the old charge-at-expiry rule it proceeded at once).
    assert ok2 and w2 >= BUDGET * 0.25, (w1, w2)
    assert after_first.holder == "attempt-B" and after_first.seconds <= ended - seen_b["at"]
    _, total = _observed(runner)
    assert total >= BUDGET
    ok3, w3 = await _timed_hold(runner)
    assert ok3 and w3 < BUDGET * 0.5, w3  # ...after which B's budget is genuinely spent


@pytest.mark.asyncio
async def test_partial_observation_accumulates_across_turns_within_the_per_turn_cap():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)

    async def stalled_read():  # turn 1 first sees A after half its budget
        await asyncio.sleep(BUDGET * 0.5)  # health: allow HX013 -- the stalled first read is the behaviour under test

    runner.stall = stalled_read
    _, w1 = await _timed_hold(runner)
    _, first = _observed(runner)
    assert first <= w1 - BUDGET * 0.5
    _, w2 = await _timed_hold(runner)
    _, total = _observed(runner)
    assert total >= BUDGET  # turn 2 stopped once A's observed total reached the budget
    assert BUDGET * 0.25 <= w2 < BUDGET * 1.5, w2  # about the unobserved rest, never past its own cap


@pytest.mark.asyncio
async def test_budget_edit_applies_to_the_observed_total():
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    await _timed_hold(runner)
    runner.budget = BUDGET * 2  # raised: the attempt owes the extra observed time, not a new budget
    _, w = await _timed_hold(runner)
    assert BUDGET * 0.5 <= w < BUDGET * 1.75, w
    runner.budget = BUDGET / 2  # lowered: already observed past it, proceed at once
    _, w = await _timed_hold(runner)
    assert w < BUDGET * 0.5, w


@pytest.mark.asyncio
async def test_hygiene_turn_hold_charges_only_time_since_lock_acquisition():
    lock = {"holder": "hyg-attempt"}
    runner = _Runner(lock)
    now = time.monotonic()
    hold_mod.note_turn_hold_observed(runner, "k", "hyg-attempt", now - BUDGET, now)
    ok, w = await _timed_hold(runner)
    assert ok and w < BUDGET * 0.5
    # Acquired late in the hygiene wait: only that part is charged, the next turn waits the rest.
    runner2 = _Runner(lock)
    now = time.monotonic()
    hold_mod.note_turn_hold_observed(runner2, "k", "hyg-attempt", now - BUDGET / 4, now)
    ok, w = await _timed_hold(runner2)
    assert ok and BUDGET * 0.5 <= w < BUDGET * 1.5, w
    hold_mod.note_turn_hold_observed(runner2, "x", None, now - 1, now)  # unknown holder
    hold_mod.note_turn_hold_observed(runner2, "x", "h", None, now)  # unknown acquisition time
    hold_mod.note_turn_hold_observed(runner2, "x", "h", True, now)
    assert _observed(runner2, "x") is None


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
    now = time.monotonic()
    hold_mod.note_turn_hold_observed(runner, "k", "attempt-A", now - BUDGET, now)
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


class _StalledCoordination:
    """The real coordination store, with the next holder read stalled inside the probe thread."""

    def __init__(self, real):
        self._real = real
        self.stall = None

    def __getattr__(self, name):
        return getattr(self._real, name)

    def get_compression_lock_holder(self, **kw):
        if self.stall is not None:
            stall, self.stall = self.stall, None
            stall()
        return self._real.get_compression_lock_holder(**kw)


class _StoreView:
    def __init__(self, store, coordination):
        self._store = store
        self.coordination = coordination

    def __getattr__(self, name):
        return getattr(self._store, name)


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
        assert waits[1] < BUDGET * 0.5 and waits[2] < BUDGET * 0.5, waits
        assert runner._compression_hold_spent["k"].holder == holder
    finally:
        release.set()
        worker.join(10)
    ok, w = await _timed_hold(runner)  # lock released: clear at once, ledger dropped
    assert ok and w < BUDGET * 0.5 and "k" not in runner._compression_hold_spent
    holder2 = _compression_lock_holder(object())
    assert holder2 != holder
    assert store.coordination.try_acquire_compression_lock(session_id=sid, holder=holder2, ttl_seconds=60)
    try:
        _, w = await _timed_hold(runner)  # a new attempt: full budget again
        assert w >= BUDGET * 0.9
    finally:
        store.coordination.release_compression_lock(session_id=sid, holder=holder2)


@pytest.mark.asyncio
async def test_real_lock_delayed_first_read_across_handoff(tmp_path):
    """Real state.db lock: A hands off to B while the first holder read stalls in the probe thread."""
    from agent.conversation_compression import _compression_lock_holder
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    store = storage_handle(tmp_path)
    sid = "sess-handoff"
    seed_session(store, sid, "telegram")
    coordination = _StalledCoordination(store.coordination)
    runner = _RealProbeRunner(_StoreView(store, coordination), _SessionStore("k", sid))
    holder_a, holder_b = _compression_lock_holder(object()), _compression_lock_holder(object())
    assert store.coordination.try_acquire_compression_lock(session_id=sid, holder=holder_a, ttl_seconds=60)
    acquired_b = []

    def handoff_during_read():
        time.sleep(BUDGET * 0.3)  # health: allow HX013 -- the unobserved interval under A is the behaviour under test
        store.coordination.release_compression_lock(session_id=sid, holder=holder_a)
        acquired_b.append(
            store.coordination.try_acquire_compression_lock(session_id=sid, holder=holder_b, ttl_seconds=60))
        time.sleep(BUDGET * 0.2)  # health: allow HX013 -- B holds unobserved before the stalled read returns

    coordination.stall = handoff_during_read
    try:
        _, w1 = await _timed_hold(runner)
        assert acquired_b == [True] and w1 >= BUDGET * 0.9
        _, w2 = await _timed_hold(runner)
        assert w2 >= BUDGET * 0.25, (w1, w2)  # no turn had waited a budget behind B before this one
        assert runner._compression_hold_spent["k"].holder == holder_b
        _, w3 = await _timed_hold(runner)
        assert w3 < BUDGET * 0.5, w3
        assert store.coordination.get_compression_lock_holder(session_id=sid) == holder_b
    finally:
        store.coordination.release_compression_lock(session_id=sid, holder=holder_b)


@pytest.mark.asyncio
async def test_ledger_is_capped():
    runner = _Runner({"holder": None})
    now = time.monotonic()
    cap = hold_mod._SPENT_LEDGER_MAX
    for i in range(cap + 5):
        hold_mod.note_turn_hold_observed(runner, f"s{i}", f"h{i}", now - 1, now)
    ledger = runner._compression_hold_spent
    assert len(ledger) == cap
    assert "s0" not in ledger and f"s{cap + 4}" in ledger  # oldest evicted first


def test_real_compress_context_stamps_lock_acquisition_with_its_holder(tmp_path):
    """The hygiene charge's start comes from the real lease: stamped after the durable acquire,
    alongside the exact holder string the lock row carries."""
    import os
    from unittest.mock import patch

    from agent.conversation_compression import compress_context
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    db = storage_handle(tmp_path)
    sid = "sess-stamp"
    seed_session(db, sid, "cli")
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id=sid, skip_context_files=True,
                        skip_memory=True)
    agent._compression_feasibility_checked = True
    agent.compression_in_place = True
    agent._cached_system_prompt = "sys"
    agent.context_compressor.threshold_tokens = 1_000
    seen = {}

    def summarize(messages, **_kwargs):
        seen["row"] = db.coordination.get_compression_lock_holder(session_id=sid)
        seen["holder"] = agent._active_compression_lock_holder
        seen["at"] = agent._active_compression_lock_acquired_at
        seen["now"] = time.monotonic()
        return messages

    agent.context_compressor.compress = summarize
    before = time.monotonic()
    compress_context(agent, [{"role": "user", "content": f"m{i}"} for i in range(20)], "sys",
                     approx_tokens=500_000)
    assert seen["row"] and seen["holder"] == seen["row"]
    assert before <= seen["at"] <= seen["now"]
