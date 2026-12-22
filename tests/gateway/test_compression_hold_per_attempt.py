"""The fresh-turn compression hold charges its budget per compression attempt (lock holder).

A slow (delayed) summary that outlives one full turn-hold must not hold every following turn for
another full budget: the attempt keeps running and commits behind its watermark fence either way.
An attempt is charged only for time its holder was observed holding while a turn waited; time before
a read first returned it (a stalled read, a predecessor's hold) is never charged to it.

Every hold runs on a virtual-time event loop that shares one clock with the hold module: timers fire
as soon as the loop is idle and no worker thread is running, so waits are exact and no test sleeps.
A stalled read is modelled by advancing that clock inside the read.
"""

import asyncio
import math
import selectors
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from agent import compression_lock_attestation as attestation
from gateway import run_compression_hold as hold_mod
from gateway.run_busy import GatewayBusySessionMixin
from tests.module_clock import install_module_clock

BUDGET = 2.0
POLL = hold_mod._POLL_SECONDS


class _VirtualTimeLoop(asyncio.SelectorEventLoop):
    """Loop whose clock is ``clock.now``: idle waits jump the clock; executor jobs block for real."""

    def __init__(self, clock):
        selector = selectors.DefaultSelector()
        real_select = selector.select
        self._clock, self._jobs = clock, 0
        self.executor = ThreadPoolExecutor(max_workers=4)

        def select(timeout=None):
            if timeout == 0 or self._jobs:
                return real_select(timeout if timeout == 0 else None)  # a finished job wakes the loop
            events = real_select(0)
            if not events:
                if timeout is None:
                    raise RuntimeError("virtual loop deadlocked: nothing scheduled, no job running")
                clock.now += timeout
            return events

        selector.select = select
        super().__init__(selector)
        self.set_default_executor(self.executor)

    def time(self):
        return self._clock.now

    def run_in_executor(self, executor, func, *args):
        job = (executor or self.executor).submit(func, *args)
        result = asyncio.wrap_future(job, loop=self)  # delivers the result before the count drops
        self._jobs += 1
        # Ends when the thread ends (or the job is cancelled unstarted), not when a waiter gives up.
        job.add_done_callback(lambda _job: self.call_soon_threadsafe(self._job_done))
        return result

    def _job_done(self):
        self._jobs -= 1


@pytest.fixture(autouse=True)
def in_place_holders(monkeypatch):
    """The fake holders below stand for in-place, watermark-fenced attempts, which attest themselves
    in production; ``ROTATING`` (and any other name) never attests. Isolated per test."""
    names = {"attempt-A", "attempt-B", "hyg-attempt", *(f"h{i}" for i in range(hold_mod._SPENT_LEDGER_MAX + 5))}
    never = attestation.LeaseBound(math.inf, math.inf)
    fenced = dict.fromkeys(names, never)
    monkeypatch.setattr(attestation, "_IN_PLACE_FENCED", fenced)
    return fenced


ROTATING = "attempt-R"


@pytest.fixture
def vt(monkeypatch):
    clock = install_module_clock(monkeypatch, hold_mod)
    loop = _VirtualTimeLoop(clock)
    yield SimpleNamespace(clock=clock, run=loop.run_until_complete)
    loop.executor.shutdown(wait=True)
    loop.close()


class _Runner:
    """Fake runner whose typed lock read reports the holder the way the real read does (one read)."""

    _compression_hold_spent: dict  # populated lazily by the gateway

    def __init__(self, lock, budget=BUDGET, report_holder=True):
        self._lock = lock
        self.generation = 1
        self.reads = 0
        self.report_holder = report_holder
        self.budget = budget
        self.before_read = {}  # read number -> coroutine function awaited inside that read
        self._started = {}

    def started(self, n):
        return self._started.setdefault(n, asyncio.Event())

    async def _read_compression_lock(self, _key):
        self.reads += 1
        n = self.reads
        self.started(n).set()
        hook = self.before_read.pop(n, None)
        if hook is not None:
            await hook()
        holder = self._lock["holder"]
        if holder is None:
            return hold_mod.CompressionLockRead(False)
        return hold_mod.CompressionLockRead(True, holder if self.report_holder else None)

    async def _session_has_compression_in_flight(self, key):
        return (await self._read_compression_lock(key)).active

    def _is_session_run_current(self, _key, generation):
        return generation == self.generation

    def _hygiene_turn_hold_budget(self):
        return self.budget


def _observed(runner, key="k"):
    entry = getattr(runner, "_compression_hold_spent", {}).get(key)
    return None if entry is None else (entry.holder, entry.seconds)


def _hold(vt, runner, generation=1):
    """One fresh-turn hold: (ok, virtual seconds waited)."""
    t0 = vt.clock.now
    ok = vt.run(hold_mod.hold_for_inflight_compression(runner, "k", generation))
    return ok, vt.clock.now - t0


def _advance(vt, seconds):
    async def stall():
        vt.clock.now += seconds

    return stall


def test_second_turn_does_not_wait_again_for_same_attempt(vt):
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    ok1, w1 = _hold(vt, runner)
    reads = runner.reads
    ok2, w2 = _hold(vt, runner)
    assert ok1 and ok2
    assert w1 == pytest.approx(BUDGET)
    assert w2 == 0.0
    assert runner.reads - reads == 2  # one read before settings arrive, one fresh read after
    assert lock["holder"] == "attempt-A"  # the attempt is never cancelled or released by the hold


def test_new_attempt_gets_a_full_budget(vt):
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    _hold(vt, runner)
    lock["holder"] = "attempt-B"
    ok, w = _hold(vt, runner)
    assert ok and w == pytest.approx(BUDGET)


def test_commit_inside_budget_charges_nothing(vt):
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)

    async def commit():
        lock["holder"] = None

    runner.before_read[3] = commit  # the summary commits after two reads saw the lock held
    ok, w = _hold(vt, runner)
    assert ok and 0 < w < BUDGET
    assert _observed(runner) is None
    lock["holder"] = "attempt-A"
    ok, w = _hold(vt, runner)
    assert ok and w == pytest.approx(BUDGET)


def test_displaced_early_hold_does_not_charge_the_attempt(vt):
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)

    async def stop():
        runner.generation = 2

    runner.before_read[3] = stop  # /stop after the hold observed the holder across two reads
    ok, _ = _hold(vt, runner, generation=1)
    assert ok is False
    assert _observed(runner) is None
    ok, w = _hold(vt, runner, generation=2)
    assert ok and w == pytest.approx(BUDGET)


def test_stop_while_cancelled_read_unwinds_commits_nothing(vt):
    """The budget expires while a read is outstanding; /stop lands as that read is cancelled."""
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    never = asyncio.Event()

    async def stalled_until_cancelled():
        try:
            await never.wait()
        except asyncio.CancelledError:
            runner.generation = 2
            raise

    runner.before_read[3] = stalled_until_cancelled
    ok, w = _hold(vt, runner, generation=1)
    assert ok is False and w == pytest.approx(BUDGET)
    assert _observed(runner) is None


def test_cancelled_hold_charges_nothing(vt):
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)

    async def cancel_mid_hold():
        task = asyncio.create_task(hold_mod.hold_for_inflight_compression(runner, "k", 1))
        await runner.started(3).wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    vt.run(cancel_mid_hold())
    assert _observed(runner) is None
    ok, w = _hold(vt, runner)
    assert ok and w == pytest.approx(BUDGET)


def test_holder_change_during_hold_charges_only_the_new_holder_observed_time(vt):
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    swapped = {}

    async def swap():  # A hands off to B after the first read saw A
        lock["holder"] = "attempt-B"
        swapped["at"] = vt.clock.now

    runner.before_read[3] = swap
    _hold(vt, runner)
    holder, seconds = _observed(runner)
    assert holder == "attempt-B"  # A's time never transfers to B
    assert 0 < seconds <= vt.clock.now - swapped["at"]  # only time B was actually seen holding


def test_delayed_first_read_across_handoff_does_not_charge_new_holder(vt):
    """A hands off to B while the first read stalls; B is first seen half a budget in."""
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    seen_b = {}

    async def stalled_read():
        vt.clock.now += BUDGET * 0.3  # A holds, unobserved
        lock["holder"] = "attempt-B"
        vt.clock.now += BUDGET * 0.2  # B holds, unobserved, before the stalled read returns
        seen_b["at"] = vt.clock.now

    runner.before_read[1] = stalled_read
    ok1, w1 = _hold(vt, runner)
    assert ok1 and w1 == pytest.approx(BUDGET)
    after_first = runner._compression_hold_spent["k"]
    assert after_first.holder == "attempt-B"
    assert after_first.seconds <= vt.clock.now - seen_b["at"] == pytest.approx(BUDGET * 0.5)
    ok2, w2 = _hold(vt, runner)
    # At most half a budget was observed behind B, so its next turn still waits the rest.
    assert ok2 and w2 >= BUDGET * 0.25, (w1, w2)
    assert _observed(runner)[1] >= BUDGET
    ok3, w3 = _hold(vt, runner)
    assert ok3 and w3 == 0.0  # ...after which B's budget is genuinely spent


def test_partial_observation_accumulates_across_turns_within_the_per_turn_cap(vt):
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    runner.before_read[1] = _advance(vt, BUDGET * 0.3)  # turn 1 first sees A 0.3 budget in
    _, w1 = _hold(vt, runner)
    first = runner._compression_hold_spent["k"]
    tail = first.pending_to - first.until  # waited after the last read, off the poll grid
    assert w1 == pytest.approx(BUDGET) and tail > 0
    assert first.seconds + tail == pytest.approx(BUDGET * 0.7)  # the stalled first read is never charged
    _, w2 = _hold(vt, runner)
    # Turn 2's first read proves the tail (counted once); it waits exactly the unobserved rest.
    assert w2 == pytest.approx(BUDGET - first.seconds - tail)
    assert _observed(runner)[1] == pytest.approx(BUDGET)


def test_budget_edit_applies_to_the_observed_total(vt):
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    _hold(vt, runner)
    runner.budget = BUDGET * 2  # raised: the attempt owes the extra observed time, not a new budget
    _, w = _hold(vt, runner)
    assert BUDGET - POLL <= w <= BUDGET + POLL, w
    runner.budget = BUDGET / 2  # lowered: already observed past it, proceed at once
    _, w = _hold(vt, runner)
    assert w == 0.0


def test_hygiene_turn_hold_charges_only_time_since_lock_acquisition(vt):
    lock = {"holder": "hyg-attempt"}
    runner = _Runner(lock)
    now = vt.clock.now
    hold_mod.note_turn_hold_observed(runner, "k", "hyg-attempt", now - BUDGET, now)
    ok, w = _hold(vt, runner)
    assert ok and w == 0.0
    # Acquired late in the hygiene wait: only that part is charged, the next turn waits the rest.
    runner2 = _Runner(lock)
    now = vt.clock.now
    hold_mod.note_turn_hold_observed(runner2, "k", "hyg-attempt", now - BUDGET / 4, now)
    ok, w = _hold(vt, runner2)
    assert ok and BUDGET * 0.75 - POLL <= w <= BUDGET * 0.75 + POLL, w
    hold_mod.note_turn_hold_observed(runner2, "x", None, now - 1, now)  # unknown holder
    hold_mod.note_turn_hold_observed(runner2, "x", "h", None, now)  # unknown acquisition time
    hold_mod.note_turn_hold_observed(runner2, "x", "h", True, now)
    hold_mod.note_turn_hold_observed(runner2, "x", ROTATING, now - 1, now)  # not an in-place attempt
    assert _observed(runner2, "x") is None


def test_unknown_holder_keeps_per_turn_budget(vt):
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock, report_holder=False)  # stub/erroring probe: identity unknown
    _, w1 = _hold(vt, runner)
    _, w2 = _hold(vt, runner)
    assert w1 == pytest.approx(BUDGET) and w2 == pytest.approx(BUDGET)


def _script_reads(vt, runner, script):
    """Read ``n`` sees holder ``script[n]`` (None: the read fails to name one); returns read times."""
    at = {}

    def read(n, holder):
        async def hook():
            runner.report_holder = holder is not None
            if holder is not None:
                runner._lock["holder"] = holder
            at[n] = vt.clock.now

        return hook

    runner.before_read.update({n: read(n, holder) for n, holder in script.items()})
    return at


def _proven(entry):
    return entry.seconds + (entry.pending_to - entry.until)


def test_unknown_last_read_commits_no_pending_tail(vt):
    """A, A, A, then every read unknown until expiry: the tail after A's last sighting is unobserved."""
    runner = _Runner({"holder": "attempt-A"})
    t0 = vt.clock.now
    at = _script_reads(vt, runner, {1: "attempt-A", 2: "attempt-A", 3: "attempt-A", 4: None})
    ok1, w1 = _hold(vt, runner)
    first = runner._compression_hold_spent["k"]
    assert ok1 and w1 == pytest.approx(BUDGET)
    assert first.holder == "attempt-A"
    assert first.pending_to == 0.0, first  # the unobserved tail must not be pending
    assert first.seconds == pytest.approx(at[3] - t0) and first.seconds < BUDGET
    # Turn 2 sees A again at once: that read must not prove the unknown tail of turn 1.
    runner.report_holder = True
    ok2, w2 = _hold(vt, runner)
    assert ok2 and w2 == pytest.approx(BUDGET - first.seconds), (w2, first)
    _, w3 = _hold(vt, runner)
    assert w3 == 0.0


def test_unknown_read_keeps_same_holder_spans_without_the_gap(vt):
    """A, unknown, A: A's span before the failed read stays counted; the gap around it does not."""
    runner = _Runner({"holder": "attempt-A"})
    t0 = vt.clock.now
    # Reads 1-2 both land before the first poll (settings arrive at once): read 3 ends A's first span.
    at = _script_reads(vt, runner, {1: "attempt-A", 2: "attempt-A", 3: "attempt-A", 4: None, 5: "attempt-A"})
    ok1, w1 = _hold(vt, runner)
    first = runner._compression_hold_spent["k"]
    gap = at[5] - at[3]  # from the last read that saw A to the first read seeing it again
    assert ok1 and w1 == pytest.approx(BUDGET) and at[3] > at[1] == t0 and gap > 0
    assert first.holder == "attempt-A" and _proven(first) == pytest.approx(BUDGET - gap)
    ok2, w2 = _hold(vt, runner)
    assert ok2 and w2 == pytest.approx(gap)  # waits only the unobserved gap, not again for A
    _, w3 = _hold(vt, runner)
    assert w3 == 0.0


def test_unknown_read_then_new_holder_charges_only_the_new_holder(vt):
    """A, unknown, A, unknown, B: none of A's proven spans is credited to B."""
    runner = _Runner({"holder": "attempt-A"})
    t0 = vt.clock.now
    at = _script_reads(vt, runner, {1: "attempt-A", 2: "attempt-A", 3: "attempt-A", 4: None,
                                    5: "attempt-A", 6: "attempt-A", 7: None, 8: "attempt-B"})
    ok1, w1 = _hold(vt, runner)
    first = runner._compression_hold_spent["k"]
    assert ok1 and w1 == pytest.approx(BUDGET) and at[3] > at[1] and at[6] > at[5]  # A proved spans
    assert first.holder == "attempt-B" and _proven(first) == pytest.approx(t0 + BUDGET - at[8])
    ok2, w2 = _hold(vt, runner)
    assert ok2 and w2 == pytest.approx(at[8] - t0)  # B owes its full budget minus its own time


def test_displacement_during_carried_over_hold_still_drops_turn(vt):
    lock = {"holder": "attempt-A"}
    runner = _Runner(lock)
    now = vt.clock.now
    hold_mod.note_turn_hold_observed(runner, "k", "attempt-A", now - BUDGET, now)
    runner.generation = 2
    ok, _ = _hold(vt, runner, generation=1)
    assert ok is False


def test_ledger_is_capped_on_every_write_path(vt):
    runner = _Runner({"holder": "attempt-A"})
    now = vt.clock.now
    cap = hold_mod._SPENT_LEDGER_MAX
    for i in range(cap + 5):
        hold_mod.note_turn_hold_observed(runner, f"s{i}", f"h{i}", now - 1, now)
    ledger = runner._compression_hold_spent
    assert len(ledger) == cap
    assert "s0" not in ledger and f"s{cap + 4}" in ledger  # oldest evicted first
    _hold(vt, runner)  # the hold's own commit of a new session
    assert len(ledger) == cap and "k" in ledger and "s5" not in ledger


# A superseded observation must not authorize early expiry. A's budget is already spent; the next
# turn sees A while its settings lookup is pending, then A hands off to B. Lock reads and settings
# are gated by Events.


def _gated_settings(monkeypatch):
    gate = asyncio.Event()

    async def read_hold_budget(_runner):
        await gate.wait()
        return BUDGET

    monkeypatch.setattr(hold_mod, "read_hold_budget", read_hold_budget)
    return gate


def _a_spent(vt):
    runner = _Runner({"holder": "attempt-A"})
    now = vt.clock.now
    hold_mod.note_turn_hold_observed(runner, "k", "attempt-A", now - 2 * BUDGET, now)
    return runner


async def _ticks(n=50):
    for _ in range(n):
        await asyncio.sleep(0)


def test_outstanding_handoff_read_is_not_bypassed_by_stale_holder(vt, monkeypatch):
    """Settings arrive while the read that will see B is still outstanding."""
    runner = _a_spent(vt)
    settings = _gated_settings(monkeypatch)
    read2 = asyncio.Event()

    async def scenario():
        hold = asyncio.create_task(hold_mod.hold_for_inflight_compression(runner, "k", 1))
        runner.before_read[2] = read2.wait
        await runner.started(2).wait()  # read 1 saw A; read 2 is outstanding
        runner._lock["holder"] = "attempt-B"
        settings.set()
        await _ticks()
        assert not hold.done(), "hold proceeded on stale A while the handoff read was outstanding"
        read2.set()  # read 2 returns B: a new attempt, a full budget
        await runner.started(3).wait()
        assert not hold.done()
        runner._lock["holder"] = None
        return await hold

    assert vt.run(scenario()) is True


@pytest.mark.parametrize("report_holder", [True, False])
def test_settings_arriving_after_an_observation_require_a_fresh_read(vt, monkeypatch, report_holder):
    """Settings arrive between reads, after A was seen and then handed off to B."""
    runner = _a_spent(vt)
    settings = _gated_settings(monkeypatch)

    async def scenario():
        hold = asyncio.create_task(hold_mod.hold_for_inflight_compression(runner, "k", 1))
        await runner.started(1).wait()
        await _ticks()  # read 1 returned A; the hold waits on settings
        assert runner.reads == 1
        runner._lock["holder"] = "attempt-B"
        runner.report_holder = report_holder  # an unreadable handoff cannot use A’s credit either
        settings.set()
        await _ticks()
        assert runner.reads == 2, "hold decided on A's observation without re-reading"
        assert not hold.done(), "hold bypassed B after the fresh read"
        runner._lock["holder"] = None
        return await hold

    assert vt.run(scenario()) is True


def test_carry_over_still_proceeds_without_handoff(vt, monkeypatch):
    """Control: with no handoff, the spent attempt releases the turn on the fresh read, at once."""
    runner = _a_spent(vt)
    settings = _gated_settings(monkeypatch)

    async def scenario():
        hold = asyncio.create_task(hold_mod.hold_for_inflight_compression(runner, "k", 1))
        await runner.started(1).wait()
        t0 = vt.clock.now
        settings.set()
        assert await hold is True
        return vt.clock.now - t0

    assert vt.run(scenario()) == 0.0
    assert runner.reads == 2 and runner._lock["holder"] == "attempt-A"


# Credit authorizes an early release only while its holder still holds. The probe decides on A's
# attested credit; A then releases (its withdrawal precedes the lock delete) and rotating R acquires
# before the hold returns: right after the probe's decision, before the outer task resumes, or while
# the outer task awaits cleanup of its tasks. Each window is pinned by event order on the virtual
# loop. On 3.12+ gathering two finished tasks completes without yielding, so the cleanup window is
# modelled by a gather that yields first, as it does on 3.11.


class _YieldingCleanup:
    """The hold module's ``asyncio``, whose ``gather`` yields once and runs ``during`` first."""

    def __init__(self, during):
        self._during = during

    def __getattr__(self, name):
        return getattr(asyncio, name)

    async def gather(self, *aws, **kwargs):
        await asyncio.sleep(0)
        self._during()
        return await asyncio.gather(*aws, **kwargs)


@pytest.mark.parametrize("window", [None, "probe-to-outer", "cleanup", "log"])
def test_credit_handoff_to_rotating_successor_keeps_the_original_deadline(vt, monkeypatch, in_place_holders,
                                                                         window):
    credit, lead = BUDGET * 0.75, BUDGET * 0.25  # A's credit is used up after `lead` more seconds
    runner = _Runner({"holder": "attempt-A"})
    t0 = vt.clock.now
    hold_mod.note_turn_hold_observed(runner, "k", "attempt-A", t0 - credit, t0)
    state = SimpleNamespace(decided=False, handoff_at=None)

    def handoff():
        in_place_holders.pop("attempt-A")  # A's release withdraws before the lock row goes
        runner._lock["holder"] = ROTATING
        state.handoff_at = vt.clock.now

    real_fenced = hold_mod.is_in_place_fenced

    def fenced(holder):
        result = real_fenced(holder)
        if result and holder == "attempt-A" and vt.clock.now >= t0 + lead and not state.decided:
            state.decided = True  # the probe's charged() deciding that A's credit is spent
            if window == "probe-to-outer":
                asyncio.get_running_loop().call_soon(handoff)  # runs before the outer task resumes
        return result

    def during_cleanup():
        if window == "cleanup" and state.decided and state.handoff_at is None:
            handoff()

    monkeypatch.setattr(hold_mod, "is_in_place_fenced", fenced)
    monkeypatch.setattr(hold_mod, "asyncio", _YieldingCleanup(during_cleanup))
    if window == "log":
        def log(message, *args):
            if "budget already observed" in message and state.handoff_at is None:
                handoff()
        monkeypatch.setattr(hold_mod.logger, "info", log)

    ok, waited = _hold(vt, runner)

    assert ok is True and state.decided
    if window is None:  # control: A still holds, so its credit releases the turn early
        assert waited == pytest.approx(lead)
        return
    assert state.handoff_at == pytest.approx(t0 + lead), "handoff did not land in the pinned window"
    assert waited == pytest.approx(BUDGET), "released on A's stale credit, or the deadline was reset"
    assert runner._lock["holder"] == ROTATING
    assert _observed(runner)[0] == "attempt-A"  # the unattested successor is never charged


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


def _real_lock(tmp_path, sid, stalled=False):
    from agent.conversation_compression import _compression_lock_holder
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    store = storage_handle(tmp_path)
    seed_session(store, sid, "telegram")
    view = store
    if stalled:
        view = SimpleNamespace(coordination=_StalledCoordination(store.coordination))
    runner = _RealProbeRunner(view, _SessionStore("k", sid))

    def new_holder(in_place=True):
        holder = _compression_lock_holder(object())
        if in_place:
            attestation.attest_in_place_fenced(holder, attestation.lease_bound(60))
        return holder

    return store, runner, new_holder


def test_real_lock_delayed_summarizer_waits_once_per_attempt(vt, tmp_path):
    sid = "sess-per-attempt"
    store, runner, new_holder = _real_lock(tmp_path, sid)
    holder = new_holder()
    assert store.coordination.try_acquire_compression_lock(session_id=sid, holder=holder, ttl_seconds=60)
    try:
        waits = [_hold(vt, runner)[1] for _ in range(3)]
        assert waits == [pytest.approx(BUDGET), 0.0, 0.0]
        assert runner._compression_hold_spent["k"].holder == holder
    finally:
        store.coordination.release_compression_lock(session_id=sid, holder=holder)
    ok, w = _hold(vt, runner)  # lock released: clear at once, ledger dropped
    assert ok and w == 0.0 and "k" not in runner._compression_hold_spent
    holder2 = new_holder()
    assert holder2 != holder
    assert store.coordination.try_acquire_compression_lock(session_id=sid, holder=holder2, ttl_seconds=60)
    try:
        _, w = _hold(vt, runner)  # a new attempt: full budget again
        assert w == pytest.approx(BUDGET)
    finally:
        store.coordination.release_compression_lock(session_id=sid, holder=holder2)


def test_real_lock_delayed_first_read_across_handoff(vt, tmp_path):
    """Real state.db lock: A hands off to B while the first holder read stalls in the probe thread."""
    sid = "sess-handoff"
    store, runner, new_holder = _real_lock(tmp_path, sid, stalled=True)
    holder_a, holder_b = new_holder(), new_holder()
    assert store.coordination.try_acquire_compression_lock(session_id=sid, holder=holder_a, ttl_seconds=60)
    acquired_b = []

    def handoff_during_read():
        vt.clock.now += BUDGET * 0.3  # A holds, unobserved
        store.coordination.release_compression_lock(session_id=sid, holder=holder_a)
        acquired_b.append(
            store.coordination.try_acquire_compression_lock(session_id=sid, holder=holder_b, ttl_seconds=60))
        vt.clock.now += BUDGET * 0.2  # B holds, unobserved, before the stalled read returns

    runner.persistence.coordination.stall = handoff_during_read
    try:
        _, w1 = _hold(vt, runner)
        assert acquired_b == [True] and w1 == pytest.approx(BUDGET)
        _, w2 = _hold(vt, runner)
        assert w2 >= BUDGET * 0.25, (w1, w2)  # no turn had waited a budget behind B before this one
        assert runner._compression_hold_spent["k"].holder == holder_b
        _, w3 = _hold(vt, runner)
        assert w3 == 0.0
        assert store.coordination.get_compression_lock_holder(session_id=sid) == holder_b
    finally:
        store.coordination.release_compression_lock(session_id=sid, holder=holder_b)


class _LeaseClock:
    """One module's ``time`` with ``time()`` (and, if asked, ``monotonic()``) on the virtual clock.
    Only module bindings move: the host clock and the loop's own timers are untouched."""

    def __init__(self, clock, *, monotonic):
        self._clock, self._monotonic = clock, monotonic
        self.step = 0.0  # a wall-clock step (NTP correction); monotonic time never steps

    def time(self):
        return 1.7e9 + self.step + self._clock.now

    def __getattr__(self, name):
        if name == "monotonic" and self._monotonic:
            return lambda: self._clock.now
        return getattr(time, name)


def _real_in_place_lease(vt, monkeypatch, tmp_path, sid, *, ttl, claim_return):
    """A real lease claimed through the production acquire path on a real state.db row, then attested
    in place. Its refresher never runs (a failed refresher never withdraws). The claim's answer takes
    ``claim_return`` to come back, after the row's expiry was already fixed."""
    from agent import conversation_compression as cc
    from persistence.sqlite.authority import coordination as sqlite_coordination

    monkeypatch.setattr(sqlite_coordination, "time", _LeaseClock(vt.clock, monotonic=False))
    monkeypatch.setattr(attestation, "time", _LeaseClock(vt.clock, monotonic=True))
    store, runner, _ = _real_lock(tmp_path, sid)
    lease = cc._CompressionLease(object(), db=store, sid=sid, ttl=ttl, refresh_interval=None, commit_fence=None,
                                 lifecycle=SimpleNamespace(complete=lambda **_kw: None), store=store)
    lease.holder = cc._compression_lock_holder(object())
    try_acquire, _ = cc._resolve_lock_api(store, store)

    def slow_answer(*args, **kwargs):
        acquired = try_acquire(*args, **kwargs)
        vt.clock.now += claim_return
        return acquired

    assert cc._try_acquire_durable_lock(lease, slow_answer, None)
    lease.attest_in_place_fenced()
    assert attestation.is_in_place_fenced(lease.holder)
    return store, runner, lease


@pytest.mark.parametrize("reclaim", [False, True])
def test_ttl_reclaim_during_cleanup_never_admits_on_unreleased_credit(vt, monkeypatch, tmp_path, reclaim):
    """A stays attested (never released, refresher dead) while its row's first TTL lapses during the hold's
    cleanup and rotating B reclaims it. The final probe read A just before that expiry."""
    from agent.conversation_compression import _compression_lock_holder

    sid, credit, lead = "sess-ttl", BUDGET * 0.75, BUDGET * 0.25
    # A's row expires at claimed + ttl: 0.05*BUDGET after the probe decides, before the claim's answer returned + ttl.
    claim_return, ttl = 0.1 * BUDGET, 0.4 * BUDGET
    claimed = vt.clock.now
    store, runner, lease = _real_in_place_lease(vt, monkeypatch, tmp_path, sid, ttl=ttl, claim_return=claim_return)
    a, b = lease.holder, _compression_lock_holder(object())  # b: a rotating attempt, never attested
    t0 = vt.clock.now
    hold_mod.note_turn_hold_observed(runner, "k", a, t0 - credit, t0)
    state = SimpleNamespace(reclaimed=None, cleanup_at=None)

    def during_cleanup():
        if reclaim and state.reclaimed is None:
            state.cleanup_at = vt.clock.now
            vt.clock.now = claimed + ttl + claim_return / 2  # past A's row expiry, inside the claim's return
            state.reclaimed = store.coordination.try_acquire_compression_lock(session_id=sid, holder=b,
                                                                              ttl_seconds=60)

    monkeypatch.setattr(hold_mod, "asyncio", _YieldingCleanup(during_cleanup))
    try:
        ok, waited = _hold(vt, runner)
        owner = store.coordination.get_compression_lock_holder(session_id=sid)
        unreleased = a in attestation._IN_PLACE_FENCED  # A never withdrew: only its lapse can end the credit
    finally:
        lease.release_holder_only()
        store.coordination.release_compression_lock(session_id=sid, holder=b)
    assert ok is True
    if not reclaim:  # control: A's lease is live at the decision, so its credit releases the turn early
        assert waited == pytest.approx(lead) and owner == a
        return
    assert state.cleanup_at == pytest.approx(t0 + lead), "the reclaim did not land in the decision's cleanup"
    assert state.reclaimed is True and owner == b, "B did not reclaim A's expired row by TTL"
    assert unreleased
    assert waited == pytest.approx(BUDGET), "admitted on A's credit after B took the lock over"
    assert _observed(runner)[0] == a  # the rotating successor is never charged


def test_refresh_never_extends_the_attestation(vt, monkeypatch, tmp_path):
    sid, ttl = "sess-refresh", BUDGET
    store, _runner, lease = _real_in_place_lease(vt, monkeypatch, tmp_path, sid, ttl=ttl, claim_return=0.0)
    try:
        vt.clock.now += ttl / 2
        assert store.coordination.refresh_compression_lock(session_id=sid, holder=lease.holder, ttl_seconds=ttl)
        assert attestation.is_in_place_fenced(lease.holder)
        vt.clock.now += ttl / 2  # the first expiry: the refreshed row still names A
        assert store.coordination.get_compression_lock_holder(session_id=sid) == lease.holder
        assert not attestation.is_in_place_fenced(lease.holder)
    finally:
        lease.release_holder_only()
    assert store.coordination.get_compression_lock_holder(session_id=sid) is None


def test_wall_clock_stepped_back_does_not_revive_a_lapsed_attestation(vt, monkeypatch, tmp_path):
    """Once the full lease has elapsed a successor may already have reclaimed the row by TTL; a later
    backward wall-clock step must not bring A's credit back."""
    _store, _runner, lease = _real_in_place_lease(vt, monkeypatch, tmp_path, "sess-step", ttl=BUDGET,
                                                 claim_return=0.0)
    try:
        vt.clock.now += BUDGET
        attestation.time.step = -BUDGET
        assert not attestation.is_in_place_fenced(lease.holder)
    finally:
        lease.release_holder_only()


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


# Wait credit is only for attempts that cannot lose a turn's rows (#174601 review). A rotating
# attempt reads its tail ceiling before the parent flush, so a turn released early could append to
# the parent after that read and never reach the child: every turn keeps the full per-turn hold.


def test_rotating_holder_waits_full_budget_on_every_turn(vt):
    runner = _Runner({"holder": ROTATING})
    waits = [_hold(vt, runner)[1] for _ in range(3)]
    assert waits == [pytest.approx(BUDGET)] * 3
    assert _observed(runner) is None  # nothing recorded for a later turn to reuse


def test_withdrawn_attestation_restores_the_full_budget(vt, in_place_holders):
    runner = _Runner({"holder": "attempt-A"})
    _, w1 = _hold(vt, runner)
    assert w1 == pytest.approx(BUDGET) and _observed(runner)[0] == "attempt-A"
    in_place_holders.pop("attempt-A")  # released in this process; a stale row still names it
    _, w2 = _hold(vt, runner)
    assert w2 == pytest.approx(BUDGET)


def test_real_lock_unattested_holder_keeps_full_budget(vt, tmp_path):
    """A real lock row whose holder this process never attested (rotating, or another process's)."""
    sid = "sess-rotating"
    store, runner, new_holder = _real_lock(tmp_path, sid)
    holder = new_holder(in_place=False)
    assert store.coordination.try_acquire_compression_lock(session_id=sid, holder=holder, ttl_seconds=60)
    try:
        waits = [_hold(vt, runner)[1] for _ in range(3)]
        assert waits == [pytest.approx(BUDGET)] * 3
        assert "k" not in getattr(runner, "_compression_hold_spent", {})
    finally:
        store.coordination.release_compression_lock(session_id=sid, holder=holder)


def test_real_lock_read_names_its_holder_and_a_replaced_probe_keeps_the_full_budget(vt, tmp_path):
    """The typed read returns the exact holder; a replaced boolean probe names none, so its holds
    share nothing even while an attested attempt really holds the lock."""
    sid = "sess-typed-read"
    store, runner, new_holder = _real_lock(tmp_path, sid)
    holder = new_holder()
    assert store.coordination.try_acquire_compression_lock(session_id=sid, holder=holder, ttl_seconds=60)
    try:
        assert vt.run(runner._read_compression_lock("k")) == hold_mod.CompressionLockRead(True, holder)
        assert vt.run(runner._session_has_compression_in_flight("k")) is True
        calls = []

        async def replaced(key):
            calls.append(key)
            return True

        runner._session_has_compression_in_flight = replaced
        assert vt.run(runner._read_compression_lock("k")) == hold_mod.CompressionLockRead(True)
        waits = [_hold(vt, runner)[1] for _ in range(2)]
        assert waits == [pytest.approx(BUDGET)] * 2
        assert "k" not in getattr(runner, "_compression_hold_spent", {})
        assert len(calls) > 2
    finally:
        store.coordination.release_compression_lock(session_id=sid, holder=holder)
    del runner._session_has_compression_in_flight
    assert vt.run(runner._read_compression_lock("k")) == hold_mod.CompressionLockRead(False)


def _real_agent(tmp_path, sid, *, in_place):
    import os
    from unittest.mock import patch

    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    db = storage_handle(tmp_path)
    seed_session(db, sid, "cli")
    seed_messages(db, sid, *({"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(20)))
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id=sid, skip_context_files=True,
                        skip_memory=True)
    agent._compression_feasibility_checked = True
    agent.compression_in_place = in_place
    agent._cached_system_prompt = "sys"
    agent.context_compressor.threshold_tokens = 1_000
    from tests.fixtures.storage_read import conversation

    return db, agent, conversation(db, sid)


def _run_real_attempt(agent, messages, during=lambda: None):
    """Run one real compress_context; returns (holder, attested) read while the summary ran."""
    from agent.conversation_compression import compress_context

    seen = {}

    def summarize(messages, **_kwargs):
        seen["holder"] = agent._active_compression_lock_holder
        seen["attested"] = attestation.is_in_place_fenced(seen["holder"])
        during()
        return [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, *messages[-2:]]

    agent.context_compressor.compress = summarize
    compress_context(agent, messages, "sys", approx_tokens=500_000)
    return seen["holder"], seen["attested"]


@pytest.mark.parametrize("flip", [False, True])
def test_real_in_place_attempt_attests_until_release(tmp_path, flip):
    """The attempt's own mode decides, not the current setting: flipping it mid-attempt changes nothing."""
    db, agent, messages = _real_agent(tmp_path, "sess-in-place", in_place=True)
    flip_setting = (lambda: setattr(agent, "compression_in_place", False)) if flip else (lambda: None)
    holder, attested = _run_real_attempt(agent, messages, flip_setting)
    assert holder and attested
    assert agent._last_compaction_in_place is True and agent.session_id == "sess-in-place"
    assert not attestation.is_in_place_fenced(holder)  # withdrawn with the lock
    assert db.coordination.get_compression_lock_holder(session_id="sess-in-place") is None


@pytest.mark.parametrize("flip", [False, True])
def test_real_rotating_attempt_never_attests(tmp_path, flip):
    _db, agent, messages = _real_agent(tmp_path, "sess-rotate", in_place=False)
    flip_setting = (lambda: setattr(agent, "compression_in_place", True)) if flip else (lambda: None)
    holder, attested = _run_real_attempt(agent, messages, flip_setting)
    assert holder and not attested
    assert agent.session_id != "sess-rotate"  # it really rotated
    assert not attestation.is_in_place_fenced(holder)


def test_real_in_place_attempt_without_watermark_never_attests(tmp_path, monkeypatch):
    """A failed watermark capture means the in-place commit archives every row: no credit."""
    from agent import conversation_compression

    def no_watermark(*_a, **_kw):
        raise RuntimeError("watermark read failed")

    monkeypatch.setattr(conversation_compression, "_active_watermark", no_watermark)
    _db, agent, messages = _real_agent(tmp_path, "sess-no-watermark", in_place=True)
    holder, attested = _run_real_attempt(agent, messages)
    assert holder and not attested


def test_release_before_attestation_leaves_none(tmp_path):
    """A lease released before attestation (cancel won lock setup) leaves no attestation behind."""
    from agent.conversation_compression import _CompressionLease

    lease = _CompressionLease(object(), db=None, sid="s", ttl=1.0, refresh_interval=None, commit_fence=None,
                              lifecycle=SimpleNamespace(complete=lambda **_kw: None))
    lease.holder, lease.watermark = "released-holder", 7
    lease.release_holder_only()
    lease.attest_in_place_fenced()
    assert not attestation.is_in_place_fenced("released-holder")
