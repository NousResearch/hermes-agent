"""Zero-mock properties for the fresh-turn hold's per-attempt wait credit (``gateway.run_compression_hold``).

Replaces ``tests/gateway/test_compression_hold_per_attempt.py`` and ``test_fresh_turn_compression_hold.py``.
``test_gateway_compaction_controls_properties`` already pins the ledger arithmetic, its bound, the hold's state
machine over start/commit/withdraw/budget edits, and ``_handle_message`` waiting for a commit; this module pins
the rest on real time with small budgets (``compression.hygiene_max_turn_hold_seconds`` in the real
``config.yaml``), real ``state.db`` compression-lock rows, real attestations and real ``GatewayRunner`` holds:

* reads scripted per index (handoff A->B, stalls, a read that genuinely fails): the ledger records only the
  final holder's observed spans (no stalled first read, no predecessor time, no gap around a failed read, no
  tail after one), and the next turns owe exactly the unobserved rest, then nothing;
* settings arriving late never release a turn on a superseded observation (outstanding or between reads);
* credit whose holder hands off to a rotating successor, or lapses by TTL while a successor reclaims the row,
  never admits early and keeps the original deadline;
* a commit inside the budget, a displacement (mid-hold or in the expiry cleanup) and a cancellation charge
  nothing; the ledger stays capped on the hold's own commit path;
* a refresh never extends the attestation; a backward wall-clock step never revives a lapsed one;
* a real ``compress_context`` stamps its lock acquisition with the row's holder; an overriding boolean probe
  names no holder, so every turn keeps the full budget; a stalled first check is bounded by the budget in a
  real ``_handle_message`` turn.

Stand-ins, only at process/network boundaries:

* ``FakeLLMServer``: loopback model HTTP (``AIAgent`` turns and summaries).
* ``_RecordingAdapter`` (imported): a real ``BasePlatformAdapter`` whose ``send`` records.
* Call-through wrappers on ONE real instance, used where only an exact interleaving matters: ``_Reads`` on the
  gateway's coordination store (before read *n* it stalls, hands the real lock row over through the real lock
  API, or renames the real lock table away so the real read fails; then delegates), a gate on the runner's
  ``_hygiene_turn_hold_budget`` (settings arriving late), ``_is_session_run_current`` (a handoff, TTL reclaim
  or /stop landing right after the probe's decision), and a slow-answering claim around the real lock acquire.
* The wall-clock step is a real ``LeaseBound`` whose wall instant lies ahead while its monotonic one passed.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import threading
import time
from collections.abc import Callable

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from agent.compaction import conversation_compression as cc
from agent.compaction.persistence import locks as attestation
from gateway import run_compression_hold as hold_mod
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from tests.agent.compaction import test_gateway_compaction_controls_properties as ctl
from tests.fakes.fake_llm_provider import FakeLLMServer, Text
from tests.waiting import async_wait_until

_SEQ, _agent, _env, _gateway, _home = (
    ctl._SEQ,
    ctl._agent,
    ctl._env,
    ctl._gateway,
    ctl._home,
)
_ledger, _model_config, _new_holder = ctl._ledger, ctl._model_config, ctl._new_holder
_seed_history, _write_config = ctl._seed_history, ctl._write_config

BUDGET = 0.6  # not a multiple of the 0.25 s poll: no read lands on the expiry instant
_FAST = 0.15
_PHASES = [Phase.explicit, Phase.reuse, Phase.generate]
_HC = [HealthCheck.function_scoped_fixture]
_SLOW = dict(deadline=None, phases=_PHASES, suppress_health_check=_HC)


@pytest.fixture(scope="module")
def llm():
    with FakeLLMServer() as srv:
        yield srv


@contextlib.contextmanager
def _held_session(budget: float = BUDGET, base_url: str | None = None):
    """A real runner over a real store; every attested holder minted through ``mint`` is withdrawn on exit."""
    cfg = {"compression": {"hygiene_max_turn_hold_seconds": budget}}
    _write_config(**(_model_config(base_url, **cfg) if base_url else cfg))
    minted: list[str] = []

    def mint(attested: bool = True) -> str:
        minted.append(_new_holder(attested))
        return minted[-1]

    with _gateway() as gw:
        try:
            yield gw, gw.runner._begin_session_run_generation(gw.key), mint
        finally:
            for holder in minted:
                gw.release(holder)
                attestation.withdraw(holder)


async def _timed_hold(gw, generation: int) -> tuple[bool, float]:
    t0 = time.monotonic()
    ok = await hold_mod.hold_for_inflight_compression(gw.runner, gw.key, generation)
    return ok, time.monotonic() - t0


def _hold(gw, generation: int) -> tuple[bool, float]:
    return asyncio.run(_timed_hold(gw, generation))


def _row(gw) -> str | None:
    return gw.coordination.get_compression_lock_holder(session_id=gw.entry.session_id)


def _swap(gw, old: str | None, new: str | None) -> None:
    """The lock row passes from ``old`` to ``new`` through the real release/acquire API."""
    if old is not None:
        gw.release(old)
    if new is not None:
        assert gw.acquire(new)


def _proven(entry) -> float:
    return entry.seconds + max(0.0, entry.pending_to - entry.until)


class _Reads:
    """Call-through wrapper on the gateway's ONE coordination instance (see the module docstring).

    ``script[n]`` (1-based) is ``(holder, stall)``: before read n it stalls half of ``stall``, moves the real row
    to ``holder`` (``"?"``: keep the row, but the real read fails on a renamed lock table), stalls the rest, then
    delegates. Reads past the script repeat its last entry without stalls. ``log`` holds
    ``(called_at, ended_at, seen)`` per read."""

    def __init__(self, gw, names: dict[str, str] | None = None, script=()) -> None:
        self.gw, self.names, self.script = gw, names or {}, list(script)
        self.real = gw.coordination.get_compression_lock_holder
        self.log: list[tuple[float, float, str | None]] = []
        self.hooks: dict[int, Callable[[], None]] = {}
        self.scripted = True
        self.owner = _row(gw)
        gw.coordination.get_compression_lock_holder = self

    def _step(self, n: int) -> str | None:
        if not self.scripted or not self.script:
            return None
        token, stall = self.script[min(n, len(self.script)) - 1]
        stall = stall if n <= len(self.script) else 0.0
        time.sleep(stall / 2)  # health: allow HX013 -- a read that stalls in real time (unobserved hold)
        if token != "?" and self.names[token] != self.owner:
            _swap(self.gw, self.owner, self.names[token])
            self.owner = self.names[token]
        time.sleep(stall / 2)  # health: allow HX013 -- the new holder holds, unobserved, before the read returns
        return token

    def __call__(self, **kw):
        called = time.monotonic()
        n = len(self.log) + 1
        self.log.append((called, float("inf"), None))  # claimed before any hook runs
        hook = self.hooks.pop(n, None)
        if hook is not None:
            hook()
        token = self._step(n)
        if token != "?":
            seen = self.real(**kw)
            self.log[n - 1] = (called, time.monotonic(), seen)
            return seen
        with contextlib.closing(sqlite3.connect(_home() / "state.db")) as raw:
            raw.execute("ALTER TABLE compression_locks RENAME TO locks_away")
            try:
                return self.real(**kw)  # raises: the real read finds no table
            finally:
                raw.execute("ALTER TABLE locks_away RENAME TO compression_locks")
                self.log[n - 1] = (called, time.monotonic(), "?")


def _credit_bounds(log, hold_end: float, slack: float):
    """(final holder, lo, hi, tail pending) of what one expired hold may record for the reads in ``log``.

    Each unbroken run of one holder counts from the end of its first read to the start of its last; a failed
    read breaks the run (its gap never counts) and, if it is the last read, leaves no pending tail; otherwise
    the tail from the last read's start to the commit is pending. Wrapper times bracket the hold's own."""
    holder, runs, first_end, last_call, broken = None, 0.0, None, None, False
    for called, ended, seen in log:
        if seen == "?":
            if holder is not None and not broken:
                runs, broken = runs + max(0.0, last_call - first_end), True
            continue
        if seen != holder:
            holder, runs = seen, 0.0
        elif not broken:
            last_call = called
            continue
        first_end, last_call, broken = ended, ended, False
    if holder is None:
        return None, 0.0, 0.0, False
    if not broken:
        runs += max(0.0, last_call - first_end)
    held = runs + (0.0 if broken else max(0.0, hold_end - last_call))
    return holder, held - slack * (1 + len(log) / 4), held + slack, not broken


_TOKEN = st.tuples(st.sampled_from("AAB?"), st.sampled_from([0.0, 0.0, 0.1, 0.2]))
_SCRIPTS = st.lists(_TOKEN, min_size=1, max_size=5)
_HB = 1.1  # five reads fit in one hold even if settings only come at the first poll
_A, _B, _U = ("A", 0.0), ("B", 0.0), ("?", 0.0)


@settings(max_examples=4, **_SLOW)
@given(script=_SCRIPTS.filter(lambda s: sum(t for _, t in s) <= 0.3))
@example(script=[_A, _A, _B])
@example(script=[("B", 0.3)])
@example(script=[("A", 0.2)])
@example(script=[_A, _A, _A, _U])
@example(script=[_A, _A, _A, _U, _A])
@example(script=[_A, _A, _A, _U, _B])
@example(script=[_U])
def test_credit_records_only_observed_time_of_the_final_holder(script):
    """Pinned: a handoff after A was observed (only B's time counts); A handing off to
    B inside a stalled first read; a stalled first read is never charged and partial
    credit carries over; unknown reads to expiry leave no pending tail; A's spans
    around an unknown read stay counted without its gap; none of A's spans go to B;
    an unidentified holder keeps every turn on the full budget."""
    with _held_session(budget=_HB) as (gw, gen, mint):
        names = {"A": mint(), "B": mint()}
        assert gw.acquire(names["A"])
        reads = _Reads(gw, names, script)
        start = time.monotonic()
        ok, w1 = _hold(gw, gen)
        end = start + w1
        assert ok and _HB - 0.03 <= w1 <= _HB + 0.15, w1
        seen = [r for r in reads.log if r[1] <= end]
        assert len(seen) >= len(script) or any(t for _, t in script), "did not fit"
        entry = _ledger(gw.runner).get(gw.key)
        holder, lo, hi, pending = _credit_bounds(seen, end, 0.03)
        if holder is None:  # never named: nothing charged, the next turn waits in full
            assert entry is None
            assert _HB - 0.03 <= _hold(gw, gen)[1] <= _HB + 0.15
            return
        assert entry.holder == holder, (entry, reads.log)
        assert lo <= _proven(entry) <= hi, (entry, lo, hi, reads.log)
        assert pending or entry.pending_to == 0.0, entry  # no tail after a failed read
        reads.scripted = False  # the row stays with `holder`; later reads name it
        owed = _HB - _proven(entry)
        ok, w2 = _hold(gw, gen)
        assert ok and owed - 0.03 <= w2 <= owed + 0.1, (w2, owed, entry)
        assert _proven(_ledger(gw.runner)[gw.key]) >= _HB - 0.05
        ok, w3 = _hold(gw, gen)
        assert ok and w3 < _FAST, w3


# --- settings arriving late -------------------------------------------------------------------


@settings(max_examples=1, **_SLOW)
@given(case=st.sampled_from(["outstanding", "between", "between-unknown", "control"]))
@example(case="outstanding")
@example(case="between")
@example(case="between-unknown")
@example(case="control")
def test_late_settings_never_release_on_a_superseded_observation(case):
    """A's budget is already spent. While the settings read is held back, A hands off to B (during the read
    that will see B, or between reads, possibly unreadably): the turn must wait for B. Control: with no
    handoff the spent attempt releases the turn on the fresh read right after settings arrive."""
    with _held_session(budget=1.5) as (gw, gen, mint):
        a, b = mint(), mint()
        assert gw.acquire(a)
        now = time.monotonic()
        hold_mod.note_turn_hold_observed(gw.runner, gw.key, a, now - 3.0, now)
        gate, read2, read2_started = (threading.Event() for _ in range(3))
        real_budget = gw.runner._hygiene_turn_hold_budget

        def gated_budget():
            gate.wait(10)
            return real_budget()

        gw.runner._hygiene_turn_hold_budget = gated_budget
        reads = _Reads(gw)
        reads.hooks[2] = lambda: (
            read2_started.set(),
            case == "outstanding" and read2.wait(10),
        )

        async def scenario():
            hold = asyncio.create_task(_timed_hold(gw, gen))
            if case == "outstanding":
                await asyncio.to_thread(read2_started.wait, 10)
            # until read 1 returned A; settings pending
            await async_wait_until(lambda: reads.log and reads.log[0][1] != float("inf"), timeout=10, interval=0.002)
            t0 = time.monotonic()
            if case != "control":
                _swap(gw, a, b)
                if case == "between-unknown":
                    reads.script, reads.names = [("?", 0.0)], {}
            gate.set()
            if case == "control":
                ok, _ = await hold
                return ok, time.monotonic() - t0
            # health: allow HX013 -- the hold must still be waiting inside its real-time budget
            await asyncio.sleep(0.2)
            assert not hold.done(), "released on A's stale credit"
            read2.set()
            await asyncio.sleep(0.15)  # health: allow HX013 -- B is owed its own real-time budget
            assert not hold.done(), "released without B's own budget"
            assert len(reads.log) >= 2
            reads.script = []
            gw.release(b)
            return (await hold)[0], None

        try:
            ok, waited = asyncio.run(scenario())
        finally:
            gate.set()
            read2.set()
        assert ok is True
        if case == "control":
            assert waited < _FAST and len(reads.log) == 2 and _row(gw) == a


# --- credit never outlives its holder -----------------------------------------------------------


def _claimed_lease(gw, agent, ttl: float, claim_return: float):
    """A real in-place lease claimed through the production acquire path; its answer comes back slowly."""
    sid, persistence = gw.entry.session_id, gw.store.persistence
    gw.store.append_to_transcript(sid, {"role": "user", "content": "seed"})
    lease = cc._CompressionLease(
        agent,
        db=persistence,
        sid=sid,
        ttl=ttl,
        lifecycle=None,
        refresh_interval=None,
        commit_fence=None,
        store=persistence,
    )
    lease.holder = cc._compression_lock_holder(agent)
    try_acquire, _ = cc._resolve_lock_api(persistence, persistence)

    def slow_answer(*args, **kwargs):
        acquired = try_acquire(*args, **kwargs)
        time.sleep(claim_return)  # health: allow HX013 -- the claim's answer returns after the row's expiry was fixed
        return acquired

    claimed = time.monotonic()
    assert cc._try_acquire_durable_lock(lease, slow_answer, None)
    lease.attest_in_place_fenced()
    assert attestation.is_in_place_fenced(lease.holder)
    return lease, claimed


@settings(max_examples=1, **_SLOW)
@given(window=st.sampled_from(["none", "handoff-wake", "ttl-wake"]))
@example(window="none")
@example(window="handoff-wake")
@example(window="handoff-recheck")
@example(window="ttl-wake")
@example(window="ttl-recheck")
def test_credit_released_to_a_successor_keeps_the_original_deadline(llm, window):
    """A's credit covers all but ``lead`` of the budget, so the probe decides to admit after ``lead``. Right
    after that decision (as the hold wakes, or at its final recheck after cleanup) A either hands off to a
    rotating successor R (A withdraws before its row goes), or A's row lapses by TTL while A stays attested
    and R reclaims it. Either way the turn waits to its ORIGINAL deadline and R is never charged."""
    credit, lead = BUDGET * 0.75, BUDGET * 0.25
    with _held_session(base_url=llm.base_url) as (gw, gen, mint):
        r = mint(attested=False)
        lease = None
        if window.startswith("ttl"):
            lease, _ = _claimed_lease(gw, _agent(llm.base_url, gw), 0.35, 0.1)
            a = lease.holder
        else:
            a = mint()
            assert gw.acquire(a)
        t0 = time.monotonic()
        hold_mod.note_turn_hold_observed(gw.runner, gw.key, a, t0 - credit, t0)
        real_current = gw.runner._is_session_run_current
        outer_calls, fired = [], []

        def current(key, generation):
            result = real_current(key, generation)
            if asyncio.current_task().get_coro().__name__ == "wait_until_clear":
                return result
            if time.monotonic() - t0 >= lead / 2:
                outer_calls.append(time.monotonic() - t0)
            nth = 1 if window.endswith("wake") else 2
            if window == "none" or fired or len(outer_calls) != nth:
                return result
            fired.append(time.monotonic() - t0)
            if lease is None:
                attestation.withdraw(a)
                _swap(gw, a, r)
            else:
                deadline = time.monotonic() + 1.0
                while not gw.acquire(r) and time.monotonic() < deadline:
                    time.sleep(0.005)
            return result

        gw.runner._is_session_run_current = current
        try:
            ok, waited = _hold(gw, gen)
            owner, unreleased = _row(gw), a in attestation._IN_PLACE_FENCED
        finally:
            if lease is not None:
                lease.release_holder_only()
        assert ok is True
        if window == "none":
            assert lead - 0.03 <= waited <= lead + 0.1 and owner == a, waited
            return
        assert fired and lead - 0.03 <= fired[0] <= lead + 0.12, (fired, outer_calls)
        assert owner == r
        assert unreleased or lease is None, "only A's lapse may end the credit"
        assert BUDGET - 0.03 <= waited <= BUDGET + 0.15, (
            "stale credit or reset deadline"
        )
        assert _ledger(gw.runner)[gw.key].holder == a  # R is never charged


def test_refresh_never_extends_the_attestation(llm):
    with _held_session(base_url=llm.base_url) as (gw, _gen, _mint):
        lease, claimed = _claimed_lease(gw, _agent(llm.base_url, gw), 0.4, 0.0)
        try:
            time.sleep(0.2)  # health: allow HX013 -- refresh halfway through the real lease
            assert gw.coordination.refresh_compression_lock(
                session_id=gw.entry.session_id, holder=lease.holder, ttl_seconds=0.4
            )
            assert attestation.is_in_place_fenced(lease.holder)
            # health: allow HX013 -- past the first lease expiry
            time.sleep(max(0.0, claimed + 0.42 - time.monotonic()))
            assert _row(gw) == lease.holder  # the refreshed row still names A...
            assert not attestation.is_in_place_fenced(lease.holder)  # ...A lapsed
        finally:
            lease.release_holder_only()
        assert _row(gw) is None


@settings(max_examples=12, deadline=None)
@given(
    wall=st.floats(-50, 50).filter(lambda x: abs(x) > 0.05),
    mono=st.floats(-50, 50).filter(lambda x: abs(x) > 0.05),
)
@example(wall=30.0, mono=-0.5)  # the lease elapsed, then the wall clock stepped back
def test_an_attestation_lives_only_while_both_clocks_are_inside_its_bound(wall, mono):
    holder = f"wall-step-{next(_SEQ)}"
    attestation.attest_in_place_fenced(
        holder, attestation.LeaseBound(time.time() + wall, time.monotonic() + mono)
    )
    try:
        assert attestation.is_in_place_fenced(holder) is (wall > 0 and mono > 0)
    finally:
        attestation.withdraw(holder)
    assert not attestation.is_in_place_fenced(holder)


# --- holds that end early charge nothing ------------------------------------------------------


@settings(max_examples=3, **_SLOW)
@given(
    event=st.sampled_from(["commit", "displace", "cleanup-stop", "cancel"]),
    delay=st.floats(0.1, 0.35),
)
@example(event="commit", delay=0.2)
@example(event="displace", delay=0.3)
@example(event="cleanup-stop", delay=0.0)
@example(event="cancel", delay=0.3)
def test_a_hold_that_ends_before_committing_charges_nothing(event, delay):
    """After A was observed held for a while: its commit (lock clear), a /stop mid-hold, a /stop landing in the
    expiry cleanup, or a cancelled hold records nothing, so the next turn on A still owes the full budget."""
    with _held_session() as (gw, gen, mint):
        a = mint()
        assert gw.acquire(a)
        runner, stopped = gw.runner, []
        real_current = runner._is_session_run_current

        def current(key, generation):
            result = real_current(key, generation)
            outer = asyncio.current_task().get_coro().__name__ != "wait_until_clear"
            late = time.monotonic() - t0 >= BUDGET
            if event == "cleanup-stop" and outer and late and not stopped:
                stopped.append(runner._begin_session_run_generation(key))  # /stop
            return result

        runner._is_session_run_current = current

        async def scenario():
            loop = asyncio.get_running_loop()
            if event == "commit":
                loop.call_later(delay, gw.release, a)
            if event == "displace":
                loop.call_later(delay, runner._begin_session_run_generation, gw.key)
            hold = asyncio.create_task(_timed_hold(gw, gen))
            if event != "cancel":
                return await hold
            await asyncio.sleep(delay)  # health: allow HX013 -- cancel mid-hold, after the holder was observed
            hold.cancel()
            with pytest.raises(asyncio.CancelledError):
                await hold
            return None, None

        t0 = time.monotonic()
        ok, waited = asyncio.run(scenario())
        if event == "commit":
            assert ok is True and delay - 0.03 <= waited < BUDGET, waited
            assert gw.acquire(a)
        elif event != "cancel":
            assert ok is False and waited <= BUDGET + 0.15
        if event == "cleanup-stop":
            assert stopped and waited >= BUDGET - 0.03, (stopped, waited)
        assert gw.key not in _ledger(runner), _ledger(runner)
        runner._is_session_run_current = real_current
        ok, waited = _hold(gw, runner._begin_session_run_generation(gw.key))
        assert ok and BUDGET - 0.03 <= waited <= BUDGET + 0.15, waited


@settings(max_examples=2, **_SLOW)
@given(overflow=st.integers(1, 6))
def test_the_holds_own_commit_keeps_the_ledger_capped(overflow):
    cap = hold_mod._SPENT_LEDGER_MAX
    with _held_session(budget=0.3) as (gw, gen, mint):
        a = mint()
        for i in range(cap + overflow):
            hold_mod.note_turn_hold_observed(gw.runner, f"s{i}", a, 0.0, 1.0)
        assert gw.acquire(a)
        _hold(gw, gen)
        ledger = _ledger(gw.runner)
        assert len(ledger) == cap and gw.key in ledger
        assert f"s{overflow}" not in ledger and f"s{cap + overflow - 1}" in ledger


# --- the lock's holder, end to end --------------------------------------------------------------


@settings(max_examples=2, **_SLOW)
@given(exchanges=st.integers(5, 7))
def test_real_compress_context_stamps_lock_acquisition_with_its_holder(llm, exchanges):
    """Read while the real summary request is in flight: the stamped holder is the row's, stamped no earlier
    than the acquire and no later than the summary."""
    _write_config(
        **_model_config(
            llm.base_url,
            compression={"in_place": True},
            auxiliary={"title_generation": {"enabled": False}},
        )
    )
    with _gateway() as gw:
        _seed_history(gw, exchanges)
        agent = _agent(llm.base_url, gw)
        seen: dict = {}

        def summary(_record):
            stamp = (agent._active_compression_lock_holder, time.monotonic())
            seen.setdefault("row", (_row(gw), stamp))
            seen.setdefault("at", agent._active_compression_lock_acquired_at)
            return Text("## Summary\nearlier work condensed")

        llm.reset(aux=summary)
        before = time.monotonic()
        agent._compress_context(
            gw.store.load_transcript(gw.entry.session_id),
            "sys",
            approx_tokens=100_000,
            force=True,
        )
        row, (holder, at_summary) = seen["row"]
        assert row and holder == row
        assert before <= seen["at"] <= at_summary
        assert _row(gw) is None


class _OverridingRunner(GatewayRunner):
    """A runner subclass overriding the boolean probe (delegating to the real one): it names no holder."""

    async def _session_has_compression_in_flight(self, session_key):
        vars(self).setdefault("probe_calls", []).append(session_key)
        return await super()._session_has_compression_in_flight(session_key)


@settings(max_examples=1, **_SLOW)
@given(turns=st.just(2))
def test_an_overriding_boolean_probe_keeps_every_turn_on_the_full_budget(turns):
    with _held_session() as (gw, gen, mint):
        holder = mint()
        assert gw.acquire(holder)

        def read():
            return asyncio.run(gw.runner._read_compression_lock(gw.key))

        assert read() == hold_mod.CompressionLockRead(True, holder)
        gw.runner.__class__ = _OverridingRunner  # same real instance, overriding probe
        try:
            assert read() == hold_mod.CompressionLockRead(True)
            waits = [_hold(gw, gen)[1] for _ in range(turns)]
            assert all(BUDGET - 0.03 <= w <= BUDGET + 0.15 for w in waits), waits
            assert gw.key not in _ledger(gw.runner)
            assert len(vars(gw.runner)["probe_calls"]) > 2
            gw.release(holder)
            assert read() == hold_mod.CompressionLockRead(False)
        finally:
            gw.runner.__class__ = GatewayRunner


@settings(max_examples=2, **_SLOW)
@given(budget=st.sampled_from([0.3, 0.5]))
def test_a_stalled_first_compression_check_is_bounded_by_the_hold_budget(llm, budget):
    """The first lock read hangs (its store is busy elsewhere): the real ``_handle_message`` turn still starts
    once the budget runs out, and the model answers it."""
    _write_config(
        **_model_config(
            llm.base_url,
            compression={"hygiene_max_turn_hold_seconds": budget},
            auxiliary={"title_generation": {"enabled": False}},
        )
    )
    with _env(TELEGRAM_ALLOWED_USERS="7001"), _gateway() as gw:
        unstall, asked = threading.Event(), []
        reads = _Reads(gw)
        llm.reset(
            script=lambda _record: (
                asked.append((time.monotonic(), reads.log[0][1])) or Text("TURN_REPLY")
            )
        )
        reads.hooks[1] = lambda: unstall.wait(30)

        async def message():
            started = time.monotonic()
            reply = await asyncio.wait_for(
                gw.runner._handle_message(
                    MessageEvent(
                        text="follow-up after the turn ended",
                        message_type=MessageType.TEXT,
                        source=gw.source,
                        message_id=f"m{next(_SEQ)}",
                    )
                ),
                15,
            )
            return reply, started

        try:
            reply, started = asyncio.run(message())
        finally:
            unstall.set()
        assert reply == "TURN_REPLY"
        asked_at, first_read_end = asked[0]
        assert first_read_end == float("inf"), "the turn starts while the check hangs"
        assert budget - 0.05 <= asked_at - started, (asked_at - started, budget)
