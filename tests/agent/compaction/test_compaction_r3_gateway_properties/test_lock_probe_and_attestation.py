"""Zero-mock properties for the fresh-turn compression probe, lock attestation and lock contention.

Replaces ``tests/gateway/test_compression_in_flight_check.py``, ``test_compression_lock_attestation.py`` and
``test_compression_concurrent_sessions.py``. Everything runs through real production objects: the
``GatewayRunner`` shell from the controls module (real ``SessionStore`` over the profile ``state.db``), the
runner's own executor pools (``_get_or_create_pool``), the real compression lock rows, the profile's real
``config.yaml`` for ``compression.hygiene_max_turn_hold_seconds``, real run generations
(``_begin_session_run_generation`` is the /stop), real ``AIAgent`` objects running ``compress_context`` with the
real ``ContextCompressor`` and real attestations (``agent.compaction.persistence.locks``). Log assertions use
``caplog`` (cleared per example).

Stalls are real occupancy: blocking jobs parked on the runner's named pools (``tests.gateway.pool_helpers._park_pool``)
or on the loop's default executor (installed with the public ``loop.set_default_executor``).

Stand-ins, each at a process/network boundary or as a call-through:

* ``FakeLLMServer`` (module-scoped loopback model): the compressor's summary request reaches it, and its aux
  responder observes the attempt from outside while the summary is in flight (and holds it open so attempts overlap).
* ``_Reads`` wraps ``get_compression_lock_holder`` on the ONE real coordination instance: it records the session id
  and thread, may block on a ``threading.Event`` (a stalled lock read: no real failure mode makes one SQLite read
  hang while others answer), runs an ``after`` hook, and always returns the real store's answer.
* ``_StopOnLog`` is a real ``logging.Handler`` that performs a concurrent /stop at the moment the hold logs its
  limit, the window between the hold's last poll and its final generation recheck.
* The failed watermark capture is real: a second SQLite connection renames ``messages`` away after the session is
  seeded, so the lease's ``MAX(id)`` read fails; the summary callback renames it back before the commit.

Properties (pinned legacy cases are the ``@example`` rows):

1. Fresh-turn hold under stalled pools (default executor, setup, decision, budget, part/all of the fresh probe pool)
   x lock clear / committing after one read / held: a clear lock starts at once after one read and logs
   nothing (even with the budget read stuck); a committing lock is re-read before the budget arrives; a held
   or unanswered lock never expires on an unknown budget (a /stop drops it, leaving no task) and, once the budget
   is known, waits at least the configured hold.
2. Decision checks on a wedged decision pool answer None (active) within the timeout, log ``session=<hash>``
   only, park only compression-named threads and starve neither another session's hold nor turn setup.
3. A fenced runner raises ``ExecutorShutdownError`` from every probe entry; a fence landing mid-hold (lock check
   stalled, budget read queued) ends the hold. Neither orphans a task or leaves an unretrieved exception.
4. A /stop landing at the hold-limit log or during a stalled recheck drops the turn; a slow clear read is not retried.
5. A real in-place attempt is attested exactly while its summary runs iff it captured a watermark; it withdraws with
   the lock release. A lease released before attesting never attests.
6. N real agents over shared/distinct session ids compressing concurrently: per session exactly one compacts in
   place, the rest return their input unchanged; ids never change or alias; every lock row is gone.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from agent.compaction.conversation_compression import _compression_lock_holder
from agent.compaction.conversation_compression import compress_context
from agent.compaction.persistence import locks as attestation
from agent.compaction.persistence.locks import _CompressionLease
from agent.context_engine.host import CompactionLifecycle
from gateway import run_compression_hold as hold_mod
from gateway.config import Platform
from gateway.platforms.helpers import hash_for_log
from gateway.session import SessionSource
from gateway.turn_setup_io import GATEWAY_POOLS, ExecutorShutdownError, run_setup_io
from tests.agent.compaction import test_gateway_compaction_controls_properties as ctl
from tests.fakes.fake_llm_provider import FakeLLMServer, Text
from tests.gateway.pool_helpers import _park_pool
from tests.waiting import async_wait_until

_FIXTURE = [HealthCheck.function_scoped_fixture]
_SLOW = {"deadline": None, "phases": [Phase.explicit, Phase.reuse, Phase.generate]}
_BUDGET = 0.4
_FAST = 0.6
_SLACK = 0.08
_HOLD_LOG = "gateway.run_compression_hold"
_REACHED = "Compression hold reached"


@pytest.fixture(scope="module")
def llm():
    with FakeLLMServer() as srv:
        yield srv


class _Reads:
    """Call-through on the one real coordination instance's holder read (module docstring)."""

    def __init__(
        self, gw, stall=lambda n, sid: False, after=lambda n: None, delay=30.0
    ):
        self.calls: list[str] = []
        self.stalled: list[str] = []
        self.release = threading.Event()
        real, guard = gw.coordination.get_compression_lock_holder, threading.Lock()

        def read(**kwargs):
            with guard:
                n = len(self.calls)
                self.calls.append(kwargs["session_id"])
            if stall(n, kwargs["session_id"]):
                self.stalled.append(threading.current_thread().name)
                self.release.wait(delay)
            answer = real(**kwargs)
            after(n)
            return answer

        gw.coordination.get_compression_lock_holder = read


def _others() -> set:
    return {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}


def _hold(gw, generation=None):
    runner = gw.runner
    if generation is None:
        generation = runner._begin_session_run_generation(gw.key)
    return hold_mod.hold_for_inflight_compression(runner, gw.key, generation)


def _source() -> SessionSource:
    chat = f"chat-r3-{next(ctl._SEQ)}"
    return SessionSource(
        platform=Platform.TELEGRAM, chat_id=chat, chat_type="dm", user_id="7001"
    )


def _park(runner, attr: str, gate: threading.Event, count=None) -> None:
    _park_pool(runner._get_or_create_pool(attr), gate, count=count, timeout=30)


# --- 1. the fresh-turn hold under stalled pools ----------------------------------------------

_POOLS = {
    "setup": ("_turn_setup_executor", None),
    "decision": ("_compression_decision_executor", None),
    "probe2": ("_compression_probe_executor", 2),
    "probe_all": ("_compression_probe_executor", None),
    "budget1": ("_hold_budget_executor", 1),
    "budget": ("_hold_budget_executor", None),
}
_LOCKS = ["clear", "commits", "held"]
_STALLS = st.sets(st.sampled_from(["default", *_POOLS]), max_size=3)


@settings(max_examples=14, suppress_health_check=_FIXTURE, **_SLOW)
@given(lock=st.sampled_from(_LOCKS), stalls=_STALLS)
@example(
    lock="commits", stalls={"default"}
)  # lock then release, saturated default pool
@example(lock="held", stalls={"budget"})  # /stop during a stalled budget read
@example(lock="held", stalls={"probe_all", "budget"})  # unanswered lock, unknown budget
@example(lock="clear", stalls={"budget"})  # a stuck budget read does not delay a clear
@example(lock="commits", stalls={"budget"})  # held lock re-checked before the budget
@example(lock="clear", stalls={"probe2"})  # two abandoned fresh reads queue nothing
@example(lock="held", stalls={"probe_all"})  # stalled reads cannot shorten the hold
@example(lock="held", stalls={"budget1"})  # nor can a stalled budget worker
@example(lock="clear", stalls={"setup"})  # not queued behind a saturated setup pool
@example(lock="clear", stalls={"decision"})
def test_fresh_turn_hold_under_stalled_pools(caplog, lock, stalls):
    ctl._write_config(compression={"hygiene_max_turn_hold_seconds": _BUDGET})
    caplog.clear()
    clear = lock == "clear"
    unanswered = "probe_all" in stalls
    wedged = "budget" in stalls and (lock == "held" or unanswered)
    with caplog.at_level(logging.INFO, logger=_HOLD_LOG), ctl._gateway() as gw:
        runner, holder = gw.runner, ctl._new_holder(False)
        release = threading.Event()
        if not clear:
            assert gw.acquire(holder)

        def after(n):
            if lock == "commits" and n == 0:
                gw.release(holder)  # the compression commits right after the first read

        reads = _Reads(gw, after=after)
        generation = runner._begin_session_run_generation(gw.key)

        async def scenario():
            if "default" in stalls:
                default = ThreadPoolExecutor(2, thread_name_prefix="default-pool")
                asyncio.get_running_loop().set_default_executor(default)
                _park_pool(default, release, timeout=30)
            parked: dict[str, int] = {}
            for name, (attr, count) in _POOLS.items():
                if name in stalls:
                    rest = runner._get_or_create_pool(attr)._max_workers
                    count = count or rest - parked.get(attr, 0)
                    parked[attr] = parked.get(attr, 0) + count
                    _park(runner, attr, release, count)
            started = time.monotonic()
            turn = asyncio.create_task(_hold(gw, generation))
            try:
                if wedged:
                    done, _ = await asyncio.wait({turn}, timeout=1.0)
                    assert not done, (
                        "a held/unanswered lock expired on an unknown budget"
                    )
                    runner._begin_session_run_generation(gw.key)  # /stop
                    assert await asyncio.wait_for(turn, 1.0) is False
                else:
                    assert await asyncio.wait_for(turn, _BUDGET + 2.0) is True
                elapsed, at_return = time.monotonic() - started, list(reads.calls)
                assert not _others(), (
                    "the hold left its lock check or budget read running"
                )
                if not unanswered and lock != "held":
                    flag = runner._session_has_compression_in_flight(gw.key)
                    assert await asyncio.wait_for(flag, 2) is False
                return elapsed, at_return
            finally:
                release.set()

        try:
            elapsed, at_return = asyncio.run(scenario())
        finally:
            gw.release(holder)
            reads.release.set()
        logs = [r.getMessage() for r in caplog.records if r.name == _HOLD_LOG]
        if wedged:
            assert any("displaced" in m for m in logs), logs
        elif unanswered or lock == "held":
            assert _BUDGET - _SLACK <= elapsed <= _BUDGET + 1.0, elapsed
            assert any(m.startswith(_REACHED) for m in logs), logs
        else:
            assert elapsed < _FAST + hold_mod._POLL_SECONDS * (not clear), elapsed
            assert at_return == [gw.entry.session_id] * (1 if clear else 2), at_return
            assert not any(m.startswith(_REACHED) for m in logs), logs
            assert not clear or logs == [], logs


# --- 2. decision checks on a wedged decision pool --------------------------------------------


@settings(max_examples=3, suppress_health_check=_FIXTURE, **_SLOW)
@given(checks=st.integers(1, 8), how=st.sampled_from(["parked_pool", "stalled_reads"]))
@example(checks=1, how="parked_pool")
@example(checks=8, how="stalled_reads")
def test_unanswered_decision_check_is_active_and_starves_nothing(caplog, checks, how):
    """Interrupt/hygiene callers have no outer deadline: unanswered is None (active)."""
    caplog.clear()
    ctl._write_config(compression={"hygiene_max_turn_hold_seconds": 5.0})
    with caplog.at_level(logging.INFO), ctl._gateway() as gw:
        other = gw.store.get_or_create_session(_source())
        runner, release, sid = gw.runner, threading.Event(), gw.entry.session_id
        reads = _Reads(gw, stall=lambda n, s: how == "stalled_reads" and s == sid)
        decision = "_compression_decision_executor"
        workers = runner._get_or_create_pool(decision)._max_workers
        if how == "parked_pool":
            _park(runner, decision, release)

        async def scenario():
            started = time.monotonic()
            probe = hold_mod.compression_active_for_decision
            checking = asyncio.gather(*(probe(runner, gw.key) for _ in range(checks)))
            assert await asyncio.wait_for(checking, 3) == [None] * checks
            assert time.monotonic() - started < 2.5
            if how == "stalled_reads":
                assert len(reads.stalled) == min(checks, workers), reads.stalled
                prefix = "hermes-gateway-compress"
                assert all(n.startswith(prefix) for n in reads.stalled), reads.stalled
            # Only the abandoned reads stay stuck: another session's turn and setup run.
            key = other.session_key
            generation = runner._begin_session_run_generation(key)
            turn = hold_mod.hold_for_inflight_compression(runner, key, generation)
            assert await asyncio.wait_for(turn, 2) is True
            setup = run_setup_io(runner, lambda: "foreground")
            assert await asyncio.wait_for(setup, 2) == "foreground"
            if how == "parked_pool":  # fresh turns read on their own pool
                assert await asyncio.wait_for(_hold(gw), 2) is True

        try:
            asyncio.run(scenario())
        finally:
            release.set()
            reads.release.set()
        assert reads.calls.count(other.session_id) == 1, reads.calls
        texts = [r.getMessage() for r in caplog.records]
        timed_out = [m for m in texts if "Compression check timed out" in m]
        assert len(timed_out) == checks, timed_out
        assert all(f"session={hash_for_log(gw.key)}" in m for m in timed_out)
        assert gw.key not in caplog.text and "chat-" not in " ".join(timed_out)


# --- 3. a fenced runner ----------------------------------------------------------------------

_ENTRIES = ["flag", "typed", "hold", "decision", "mid_hold"]


@settings(max_examples=8, **_SLOW)
@given(
    entry=st.sampled_from(_ENTRIES),
    warm=st.sets(st.sampled_from(sorted(GATEWAY_POOLS)), max_size=3),
)
@example(entry="hold", warm={"_turn_setup_executor"})
@example(entry="flag", warm={"_compression_probe_executor"})
@example(entry="mid_hold", warm=set())
def test_shutdown_fence_is_never_read_as_active_compression(entry, warm):
    ctl._write_config(compression={"hygiene_max_turn_hold_seconds": 10.0})
    with ctl._gateway() as gw:
        runner, holder, release = gw.runner, ctl._new_holder(False), threading.Event()
        assert gw.acquire(holder)  # even a held lock must not read the fence as active
        reads = _Reads(gw, stall=lambda n, sid: entry == "mid_hold" and n >= 1)
        for name in warm:
            runner._get_or_create_pool(name)
        calls = {
            "flag": lambda: runner._session_has_compression_in_flight(gw.key),
            "typed": lambda: runner._read_compression_lock(gw.key),
            "hold": lambda: _hold(gw),
            "decision": lambda: hold_mod.compression_active_for_decision(
                runner, gw.key
            ),
        }
        unretrieved: list[Any] = []

        async def scenario():
            loop = asyncio.get_running_loop()
            loop.set_exception_handler(lambda _loop, ctx: unretrieved.append(ctx))
            if entry == "mid_hold":  # lock check stalled in its recheck, budget queued
                _park(runner, "_hold_budget_executor", release)
                turn = asyncio.create_task(_hold(gw))
                await async_wait_until(lambda: len(reads.calls) >= 2, timeout=10)
                runner._shutdown_executor()
                done, _ = await asyncio.wait({turn}, timeout=2)
                assert done, "a fence landing mid-hold left the turn waiting"
                # Ends cancelled (the fence cancels the queued budget read) or fenced.
                fenced = turn.cancelled() or turn.exception()
                assert fenced is True or isinstance(fenced, ExecutorShutdownError)
            else:
                runner._shutdown_executor()
                with pytest.raises(ExecutorShutdownError, match="shutting down"):
                    await asyncio.wait_for(calls[entry](), 2)
            assert not _others(), "the fence orphaned the compression check"
            gc.collect()

        try:
            asyncio.run(scenario())
        finally:
            release.set()
            reads.release.set()
            gw.release(holder)
        assert unretrieved == []


# --- 4. stops and slow reads -----------------------------------------------------------------


class _StopOnLog(logging.Handler):
    def __init__(self, runner, key: str) -> None:
        super().__init__(logging.INFO)
        self.runner, self.key = runner, key

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith(_REACHED):  # /stop lands as the hold expires
            self.runner._begin_session_run_generation(self.key)


_STALL_BY_MODE = {
    "stop_at_limit": lambda n, sid: False,
    "stop_in_recheck": lambda n, sid: n >= 1,
    "slow_clear": lambda n, sid: n == 0,
}


@settings(max_examples=3, **_SLOW)
@given(mode=st.sampled_from(sorted(_STALL_BY_MODE)), delay=st.floats(1.05, 1.3))
@example(mode="stop_at_limit", delay=1.1)
@example(mode="stop_in_recheck", delay=1.1)
@example(mode="slow_clear", delay=1.2)
def test_stops_drop_the_turn_and_a_slow_clear_read_is_not_retried(mode, delay):
    budget = 0.05 if mode == "stop_at_limit" else 10.0
    ctl._write_config(compression={"hygiene_max_turn_hold_seconds": budget})
    with ctl._gateway() as gw:
        runner, holder = gw.runner, ctl._new_holder(False)
        if mode != "slow_clear":
            assert gw.acquire(holder)
        reads = _Reads(gw, stall=_STALL_BY_MODE[mode], delay=delay)
        generation = runner._begin_session_run_generation(gw.key)
        stopper, logger = _StopOnLog(runner, gw.key), logging.getLogger(_HOLD_LOG)
        level = logger.level
        logger.addHandler(stopper)
        logger.setLevel(logging.INFO)

        async def scenario():
            started = time.monotonic()
            turn = asyncio.create_task(_hold(gw, generation))
            if mode == "stop_in_recheck":
                await async_wait_until(lambda: len(reads.calls) >= 2, timeout=10)
                runner._begin_session_run_generation(gw.key)
            result = await asyncio.wait_for(turn, 4)
            assert not _others()
            return result, time.monotonic() - started

        try:
            result, elapsed = asyncio.run(scenario())
        finally:
            logger.removeHandler(stopper)
            logger.setLevel(level)
            reads.release.set()
            gw.release(holder)
        assert result is (mode == "slow_clear"), (mode, result)
        if mode == "slow_clear":
            assert reads.calls == [gw.entry.session_id], reads.calls
            assert elapsed >= delay - _SLACK, elapsed
        else:
            assert elapsed < 2.0, elapsed


# --- 5. attestation by a real attempt --------------------------------------------------------


def _llm_config(llm) -> None:
    no_titles = {"title_generation": {"enabled": False}}
    ctl._write_config(**ctl._model_config(llm.base_url, auxiliary=no_titles))


def _rename(old: str, new: str) -> None:
    with contextlib.closing(sqlite3.connect(ctl._home() / "state.db")) as raw:
        raw.execute(f"ALTER TABLE {old} RENAME TO {new}")
        raw.commit()


def _lock_row(gw, sid=None):
    session_id = sid or gw.entry.session_id
    return gw.coordination.get_compression_lock_holder(session_id=session_id)


@settings(max_examples=3, suppress_health_check=_FIXTURE, **_SLOW)
@given(watermark=st.booleans(), exchanges=st.integers(5, 7))
@example(watermark=True, exchanges=5)
@example(watermark=False, exchanges=5)
def test_in_place_attempt_attests_while_summarizing_iff_watermarked(
    llm, watermark, exchanges
):
    _llm_config(llm)
    with ctl._gateway() as gw:
        history = ctl._seed_history(gw, exchanges)
        agent = ctl._agent(llm.base_url, gw)
        seen: list[tuple[Any, Any, bool]] = []

        def summary(_record):
            holder = agent._active_compression_lock_holder
            seen.append((holder, _lock_row(gw), attestation.is_in_place_fenced(holder)))
            if not watermark:
                _rename("messages_away", "messages")
            return Text("Summary of the earlier conversation.")

        llm.reset(aux=summary)
        if not watermark:
            _rename(
                "messages", "messages_away"
            )  # the lease's MAX(id) read fails for real
        out, _ = compress_context(
            agent, history, "sys", approx_tokens=500_000, force=True
        )
        assert len(seen) == 1, seen
        holder, row, attested = seen[0]
        assert holder and row == holder and attested is watermark
        assert agent._last_compaction_in_place is True and len(out) < len(history)
        assert agent.session_id == gw.entry.session_id
        assert not attestation.is_in_place_fenced(holder)  # withdrawn with the lock
        assert _lock_row(gw) is None


@settings(max_examples=5, suppress_health_check=_FIXTURE, **_SLOW)
@given(
    order=st.sampled_from([("attest", "release"), ("release", "attest")]),
    watermark=st.one_of(st.none(), st.integers(0, 50)),
    full=st.booleans(),
)
@example(order=("release", "attest"), watermark=7, full=False)
def test_lease_attests_only_watermarked_and_never_after_release(
    llm, order, watermark, full
):
    with ctl._gateway() as gw:
        agent = ctl._agent(llm.base_url, gw)
        lifecycle = CompactionLifecycle(
            agent, False, deferred=False, emit_done=lambda: None
        )
        lease = _CompressionLease(
            agent, db=agent._session_db, sid=gw.entry.session_id, ttl=60.0,
            refresh_interval=None, commit_fence=None, lifecycle=lifecycle,
            store=gw.store.persistence,
        )  # fmt: skip
        lease.holder = holder = _compression_lock_holder(agent)
        lease.attest_bound = attestation.lease_bound(60.0)
        assert gw.acquire(holder)
        lease.watermark, agent._active_compression_lock_holder = watermark, holder
        released = False
        try:
            for step in order:
                if step == "attest":
                    lease.attest_in_place_fenced()
                    expected = watermark is not None and not released
                    assert attestation.is_in_place_fenced(holder) is expected
                else:
                    (lease.release if full else lease.release_holder_only)()
                    released = True
                    assert not attestation.is_in_place_fenced(holder)
                    assert _lock_row(gw) is None
                    assert agent._active_compression_lock_holder is None
            assert not attestation.is_in_place_fenced(holder)
        finally:
            attestation.withdraw(holder)


# --- 6. concurrent attempts over shared and distinct sessions --------------------------------


def _history_for(gw, session_id: str, index: int) -> list[dict[str, Any]]:
    pad = "lorem ipsum dolor " * 120
    history = [
        {"role": ("user", "assistant")[i % 2], "content": f"zsess{index} m{i} {pad}"}
        for i in range(20)
    ]
    for message in history:
        gw.store.append_to_transcript(session_id, message)
    return history


@settings(max_examples=3, suppress_health_check=_FIXTURE, **_SLOW)
@given(owners=st.lists(st.integers(0, 2), min_size=2, max_size=4))
@example(owners=[0, 0])  # the main turn and its review fork on one session
@example(owners=[0, 1, 2])  # distinct sessions all compact, none aliases
@example(owners=[1, 0, 1, 0])  # two shared sessions side by side
def test_concurrent_attempts_compact_each_session_once_in_place(llm, owners):
    from run_agent import AIAgent

    _llm_config(llm)
    with ctl._gateway() as gw:
        sessions = {
            i: gw.store.get_or_create_session(_source()).session_id for i in set(owners)
        }
        histories = {i: _history_for(gw, sid, i) for i, sid in sessions.items()}
        distinct, losers = len(sessions), len(owners) - len(sessions)
        state, cond = {"summarizing": 0, "lost": 0}, threading.Condition()

        def summary(_record):
            with cond:
                state["summarizing"] += 1
                cond.notify_all()
                overlap = cond.wait_for(
                    lambda: state["summarizing"] == distinct and state["lost"] == losers, 20
                )  # fmt: skip
                assert overlap, state
            return Text("Summary of the earlier conversation.")

        llm.reset(aux=summary)
        agents = [
            AIAgent(
                base_url=llm.base_url, api_key="sk-fake", provider="custom",
                model="fake-model", quiet_mode=True, skip_context_files=True,
                skip_memory=True, enabled_toolsets=["todo"], session_id=sessions[o],
                persistence=gw.store.persistence,
            )
            for o in owners
        ]  # fmt: skip
        results: dict[int, list] = {}
        errors: list[BaseException] = []

        def run(i: int) -> None:
            history = histories[owners[i]]
            try:
                results[i], _ = compress_context(
                    agents[i], list(history), "sys", approx_tokens=500_000, force=True
                )
            except BaseException as exc:
                errors.append(exc)
            finally:
                if len(results.get(i, ())) == len(history):
                    with cond:
                        state["lost"] += 1
                        cond.notify_all()

        threads = [threading.Thread(target=run, args=(i,)) for i in range(len(owners))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        assert not errors, errors
        for index, sid in sessions.items():
            mine = [i for i, o in enumerate(owners) if o == index]
            history = histories[index]
            compacted = [i for i in mine if len(results[i]) < len(history)]
            unchanged = [i for i in mine if results[i] == history]
            assert len(compacted) == 1, (index, owners)
            assert len(unchanged) == len(mine) - 1, (index, owners)
            assert all(agents[i].session_id == sid for i in mine)
            assert agents[compacted[0]]._last_compaction_in_place is True
            assert _lock_row(gw, sid) is None
        bodies = [str(body) for body in llm.aux_requests()]
        named = sorted(i for body in bodies for i in sessions if f"zsess{i} " in body)
        assert named == sorted(sessions), named  # each summary saw one session only
