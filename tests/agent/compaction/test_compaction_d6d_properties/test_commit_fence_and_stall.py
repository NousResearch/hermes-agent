"""Zero-mock properties for the compression commit fence, the host timeout wait and the stall backoff.

Replaces ``tests/agent/test_compression_review.py`` (#76354 review) and
``tests/agent/test_compression_stall_interrupt.py`` (#96775).

Properties:

1. Fence + durable lease (``RuleBasedStateMachine`` over begin/finish commit, revoke, cancel, host try-cancel,
   touch_progress, contender claims on a real store): no second holder can claim the lock while an admitted commit
   is in flight; a revoke with no commit in flight releases the lease at once and refuses every later
   ``begin_commit``; a revoke during a commit defers the release to ``finish_commit``, even when the committing
   thread parks forever afterwards.
2. Host wait (``run_compress_context_with_progress_timeout`` on the production executor): ``on_commit_overrun``
   fires while a commit is still hung and the committed result is returned after it; silence is charged from the
   last progress event (times out after ~idle, never ~2x idle); a host unwinding (KeyboardInterrupt or a generic
   exception) while it waits revokes commit admission and frees the worker's lease before it returns, so the
   surviving worker is refused at the commit boundary.
3. Saturation: four wedged workers fill the admission pool; a fifth submission is refused in < 1 s, hands back its
   own messages and fallback prompt, logs attempt telemetry ``failure_class=pool_saturated commit_status=aborted``,
   never runs after the pool recovers, and service then resumes.
4. A cancelled attempt cannot clear the summary-failure cooldown (the production cancel check is installed with
   ``_install_compression_cancelled_check`` exactly as ``_run_summary_dispatch`` does); a live attempt clears it.
5. A fence cancelled before the summary (before the call, or after the lease while the host validates its
   snapshot) never calls the engine, returns the transcript object unchanged and leaves the lock free.
6. Stall interrupt (#96775) through ``compress_context`` on a real agent and store: transcript restored byte-equal,
   lock free, and a ``stall_interrupted`` cooldown carrying ``msgs=<n>`` persisted exactly when the fence sat idle
   for the configured inactivity budget; then ``should_compress`` is False, the next automatic attempt never calls
   the engine, ``force=True`` does, and the backoff merges with a longer active deadline (max). Early stops stay
   cooldown-neutral; the attempt's failure class (and so its shared-metrics outcome) is ``explicit_interrupt``
   (skipped) only for the user's stop, ``commit_fence_cancelled`` (failed) for a host cancel.
7. Store: any sequence of ``record_compression_cooldown(until, error)`` stores ``until == max`` and the last error;
   ``compression_attempt_stalled`` is true exactly when the fence (or, without one, the attempt clock) sat idle for
   at least the budget.

Stand-ins and allowed adjustments, each an input at a boundary:

* ``_C3Engine`` is a ``ContextCompressor`` subclass bound with ``agent.context_compressor = engine``; it overrides
  only ``compress`` (a scripted engine outcome) or only ``_call_summary_llm`` (the summary-model call).
* ``_C3Clock`` is a manual monotonic clock passed to ``CompressionCommitFence(monotonic=...)`` (a public constructor
  input production also uses). It makes a stall of the real config budget (aux floor 300 s) reachable without
  sleeping and without writing ``fence._last_progress``; in the unwind test the same input raises once, on the host
  thread only, as the real callback the host invokes while it waits.
* Worker callables, the ``snapshot_is_current`` callback and the release hook are test inputs; workers block on
  events the test owns.
* Attempt telemetry is read from the real log records of ``agent.compaction.conversation_compression`` through a
  list handler. The shared-metrics outcome is derived from the logged class with the production classifier
  (``shared_metrics_fields.compression_failure_class`` + ``COMPRESSION_SKIP_CLASSES``): the real relay sink needs
  the NeMo runtime plus patched config reads, so a mutant inside ``finish_compression_attempt`` itself is not seen.
* ``cc._compress_admitted_count`` (the admission counter) is only READ, to wait for the shared pool to drain.
* The engine sets ``threshold_tokens_cap=1000`` (a constructor config knob) so ``should_compress(50_000)`` is True
  absent a guard.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import pytest
from hypothesis import Phase, example, given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

import agent.compaction.conversation_compression as cc
from agent.auxiliary_watchdog.interrupt import AuxiliaryExplicitCancellation
from agent.compaction.attempt import _claim_compressor_attempt, _install_compression_cancelled_check
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.conversation_compression import (
    STALL_INTERRUPTED_FAILURE_CLASS,
    CompressionCommitFence,
    compress_context,
    compression_attempt_stalled,
    resolve_context_compression_timeouts,
    run_compress_context_with_progress_timeout,
)
from hermes_cli.observability import shared_metrics_contract, shared_metrics_fields
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import FakeLLMServer, write_hermes_home
from tests.fixtures.storage_seed import seed_messages, seed_session

_C3_SID = "c3-session"
_C3_HOLDER = "pid:worker:original"
_C3_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_C3_SLOW = settings(max_examples=3, deadline=None, phases=_C3_PHASES)
_C3_TELEMETRY_PREFIX = "context compression attempt telemetry: "


# -- harness ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _c3_llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture(autouse=True)
def _c3_home(_c3_llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_hermes_home(Path(os.environ["HERMES_HOME"]), _c3_llm.base_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))


@contextmanager
def _c3_store() -> Iterator[Any]:
    with tempfile.TemporaryDirectory(prefix="c3-store-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            seed_session(store, _C3_SID, "cli")
            yield store
        finally:
            store.close()


def _c3_holder(store: Any) -> Optional[str]:
    return store.coordination.get_compression_lock_holder(session_id=_C3_SID)


def _c3_claim(store: Any, holder: str) -> bool:
    return store.coordination.try_acquire_compression_lock(session_id=_C3_SID, holder=holder, ttl_seconds=60)


def _c3_unclaim(store: Any, holder: str) -> None:
    store.coordination.release_compression_lock(session_id=_C3_SID, holder=holder)


def _c3_cooldown(store: Any) -> Any:
    return store.messages.read_compression_cooldown(_C3_SID, time.time())


def _c3_drain(timeout: float = 15.0) -> None:
    """Wait until every shared-pool admission slot is free (read-only on the admission counter)."""
    deadline = time.monotonic() + timeout
    while cc._compress_admitted_count:
        assert time.monotonic() < deadline, "compression admission slots never drained"
        time.sleep(0.02)


@contextmanager
def _c3_attempt_log() -> Iterator[list[dict[str, Any]]]:
    """Real attempt-telemetry log records of the compression logger, decoded."""
    records: list[dict[str, Any]] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            text = record.getMessage()
            if text.startswith(_C3_TELEMETRY_PREFIX):
                records.append(json.loads(text[len(_C3_TELEMETRY_PREFIX):]))

    log = logging.getLogger("agent.compaction.conversation_compression")
    handler, previous = _Collect(level=logging.INFO), log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        yield records
    finally:
        log.removeHandler(handler)
        log.setLevel(previous)


def _c3_outcome(failure_class: str) -> str:
    """The shared-metrics outcome the production classifier gives an aborted attempt with ``failure_class``."""
    reason = shared_metrics_fields.compression_failure_class("failed", failure_class)
    return "skipped" if reason in shared_metrics_contract.COMPRESSION_SKIP_CLASSES else "failed"


class _C3Clock:
    """Manual monotonic clock handed to ``CompressionCommitFence(monotonic=...)``."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _C3Engine(ContextCompressor):
    """The shipped compressor; ``script`` (when set) replaces ``compress``, ``summary`` answers the summary call."""

    script: Optional[Callable[[_C3Engine, list], list]] = None
    on_summary: Optional[Callable[[], Any]] = None
    calls: list[dict[str, Any]]
    summary_calls: int

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context="",
                 bypass_cooldown=False, fresh_summary=False):
        if self.script is None:
            return super().compress(messages, current_tokens=current_tokens, focus_topic=focus_topic, force=force,
                                    memory_context=memory_context, bypass_cooldown=bypass_cooldown,
                                    fresh_summary=fresh_summary)
        self.calls.append({"force": force})
        return self.script(self, messages)

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        self.summary_calls += 1
        if self.on_summary is not None:
            self.on_summary()
        return "## Goal\nContinue the task."


@contextmanager
def _c3_agent(llm: FakeLLMServer) -> Iterator[tuple[Any, Any, _C3Engine]]:
    """A real ``AIAgent`` on the loopback with a private real store; ``_C3Engine`` bound as its compressor."""
    from run_agent import AIAgent

    with _c3_store() as store:
        agent = AIAgent(
            base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model", quiet_mode=True,
            skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"], session_id=_C3_SID,
            persistence=store,
        )
        engine = _C3Engine(model="fake-model", base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom",
                           config_context_length=128_000, quiet_mode=True, threshold_tokens_cap=1_000,
                           protect_first_n=2, protect_last_n=4)
        engine.calls, engine.summary_calls = [], 0
        agent.context_compressor = engine
        engine.bind_session_state(agent._session_db, _C3_SID, persistence=store)
        yield agent, store, engine


def _c3_warm() -> None:
    """Drain the shared pool, then run one no-op through the production host path: its first call pays cold
    imports and a pool-thread spawn inside the budget, which a sub-second ceiling must not be charged for."""
    _c3_drain()
    assert run_compress_context_with_progress_timeout(
        worker=lambda fence: ([], "warm"), messages=[], system_prompt_fallback="fb", idle_timeout_seconds=30.0,
        total_ceiling_seconds=30.0,
    ) == ([], "warm")
    _c3_drain()


def _c3_transcript(n: int, words: str) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} {words}"} for i in range(n)]


# -- 1. fence + durable lease state machine ----------------------------------------------------------------------


class _C3FenceLease(RuleBasedStateMachine):
    """A worker's durable lease guarded by its commit fence, against a model of when the lease must be free."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory(prefix="c3-fence-")
        self.store = open_persistence(profile_scope(home=Path(self._tmp.name)))
        seed_session(self.store, _C3_SID, "cli")
        assert _c3_claim(self.store, _C3_HOLDER)
        self.fence = CompressionCommitFence()
        assert self.fence.register_cancelled_lock_release(lambda: _c3_unclaim(self.store, _C3_HOLDER)) is False
        self.committing = self.cancelled = self.revoked = self.released = self.committed_once = False

    @precondition(lambda self: not self.committing)
    @rule()
    def begin_commit(self) -> None:
        admitted = self.fence.begin_commit()
        assert admitted is not (self.cancelled or self.revoked)
        self.committing = admitted
        self.committed_once = self.committed_once or admitted
        self.cancelled = self.cancelled or not admitted
        self.released = self.released or self.revoked

    @precondition(lambda self: self.committing)
    @rule()
    def finish_commit(self) -> None:
        self.fence.finish_commit()
        self.committing = False
        self.released = self.released or self.revoked

    @rule()
    def revoke_commit_admission(self) -> None:
        self.fence.revoke_commit_admission()
        self.revoked = True
        self.released = self.released or not self.committing

    @precondition(lambda self: not self.committing)
    @rule()
    def cancel_before_commit(self) -> None:
        # A fence that already admitted a commit stays committed: a later cancel is refused, not recorded.
        assert self.fence.cancel_before_commit() is not self.committed_once
        self.cancelled = self.cancelled or not self.committed_once

    @precondition(lambda self: self.committing)
    @rule()
    def host_try_cancel_during_commit(self) -> None:
        assert self.fence.try_cancel_before_commit() is None

    @rule()
    def touch_progress(self) -> None:
        self.fence.touch_progress()
        assert self.fence.progress_observed and self.fence.seconds_since_progress() < 1.0

    @precondition(lambda self: self.committing)
    @rule()
    def contender_during_commit(self) -> None:
        assert not _c3_claim(self.store, "pid:second:contender")

    @precondition(lambda self: self.released)
    @rule()
    def contender_after_release(self) -> None:
        assert _c3_claim(self.store, "pid:second:contender")
        _c3_unclaim(self.store, "pid:second:contender")

    @invariant()
    def lease_matches_model(self) -> None:
        assert not (self.committing and self.released)
        assert _c3_holder(self.store) == (None if self.released else _C3_HOLDER)
        assert self.fence.commit_in_flight is self.committing
        assert self.fence.is_cancelled is (self.cancelled or self.revoked)

    def teardown(self) -> None:
        if self.committing:
            self.fence.finish_commit()
        self.store.close()
        self._tmp.cleanup()


_C3FenceLease.TestCase.settings = settings(max_examples=25, stateful_step_count=8, deadline=None)
test_c3_fence_lease_state_machine = _C3FenceLease.TestCase


def test_c3_revoke_mid_commit_defers_release_to_finish_even_if_worker_parks() -> None:
    with _c3_store() as store:
        assert _c3_claim(store, _C3_HOLDER)
        fence = CompressionCommitFence()
        fence.register_cancelled_lock_release(lambda: _c3_unclaim(store, _C3_HOLDER))
        entered, release, finished, park = threading.Event(), threading.Event(), threading.Event(), threading.Event()

        def committing_worker() -> None:
            assert fence.begin_commit()
            entered.set()
            assert release.wait(10)
            fence.finish_commit()
            finished.set()
            park.wait(30)  # parked until teardown: its outer cleanup never runs

        threading.Thread(target=committing_worker, daemon=True).start()
        assert entered.wait(5)
        fence.revoke_commit_admission()
        # Asserted WHILE the commit is blocked.
        assert not finished.is_set()
        assert _c3_holder(store) == _C3_HOLDER
        assert not _c3_claim(store, "pid:second:contender")
        release.set()
        assert finished.wait(5)
        assert _c3_holder(store) is None  # finish_commit itself released it
        assert _c3_claim(store, "pid:second:contender")
        _c3_unclaim(store, "pid:second:contender")
        park.set()


# -- 2. host wait ------------------------------------------------------------------------------------------------


@_C3_SLOW
@given(ceiling=st.floats(0.4, 0.9))
def test_c3_commit_overrun_surfaces_while_commit_is_hung(ceiling: float) -> None:
    _c3_warm()
    original, compressed = [{"role": "user", "content": "a"}], [{"role": "assistant", "content": "late"}]
    entered, release, overrun = threading.Event(), threading.Event(), threading.Event()
    seen: dict[str, Any] = {}

    def worker(fence: CompressionCommitFence):
        seen["fence"] = fence
        assert fence.begin_commit()
        entered.set()
        try:
            assert release.wait(15)
            return compressed, "committed-late"
        finally:
            fence.finish_commit()

    def on_overrun(waited: float, ceil: float) -> None:
        seen.setdefault("overrun", (waited, ceil))
        overrun.set()

    def host() -> None:
        seen["result"] = run_compress_context_with_progress_timeout(
            worker=worker, messages=original, system_prompt_fallback="fallback", idle_timeout_seconds=ceiling,
            total_ceiling_seconds=ceiling, on_commit_overrun=on_overrun,
        )

    thread = threading.Thread(target=host, name="c3-hung-commit-host")
    thread.start()
    try:
        assert entered.wait(10)
        assert overrun.wait(10), "on_commit_overrun must fire while the commit is hung"
        assert not release.is_set() and thread.is_alive() and seen["fence"].commit_in_flight
        waited, ceil = seen["overrun"]
        assert ceil == pytest.approx(ceiling, abs=0.05) and waited >= ceiling - 0.01
    finally:
        release.set()
    thread.join(10)
    assert not thread.is_alive()
    assert seen["result"] == (compressed, "committed-late")
    _c3_drain()


@_C3_SLOW
@given(idle=st.floats(0.4, 0.7), early=st.floats(0.0, 0.05))
def test_c3_idle_is_charged_from_last_progress(idle: float, early: float) -> None:
    _c3_warm()
    original = [{"role": "user", "content": "a"}]
    release = threading.Event()

    def worker(fence: CompressionCommitFence):
        time.sleep(early)  # health: allow HX013 -- the progress offset inside the idle interval is the input
        fence.touch_progress()  # early progress, then silence
        assert release.wait(15)
        return [], "late"

    started = time.monotonic()
    try:
        msgs, prompt = run_compress_context_with_progress_timeout(
            worker=worker, messages=original, system_prompt_fallback="fb", idle_timeout_seconds=idle,
            total_ceiling_seconds=5.0, stall_fallback=False,
        )
        elapsed = time.monotonic() - started
    finally:
        release.set()
    assert msgs is original and prompt == "fb"
    assert idle * 0.9 <= elapsed < idle * 1.8, f"silence of {elapsed:.2f}s vs idle {idle:.2f}s"
    _c3_drain()


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, RuntimeError], ids=["keyboard-interrupt", "generic"])
@settings(max_examples=2, deadline=None, phases=_C3_PHASES)
@given(idle=st.floats(0.2, 0.4))
def test_c3_host_unwind_revokes_commit_admission_before_returning(exc_type: type, idle: float) -> None:
    _c3_warm()
    with _c3_store() as store:
        assert _c3_claim(store, _C3_HOLDER)
        armed, started, release, settled = (threading.Event() for _ in range(4))
        box: dict[str, Any] = {}

        def clock() -> float:
            # The host reads the fence clock while it polls; once armed it raises there, on the host thread only.
            if armed.is_set() and threading.current_thread() is box["host"]:
                armed.clear()
                raise exc_type("host unwound while waiting")
            return time.monotonic()

        fence = CompressionCommitFence(monotonic=clock)
        fence.register_cancelled_lock_release(lambda: _c3_unclaim(store, _C3_HOLDER))

        def worker(worker_fence: CompressionCommitFence):
            started.set()
            assert release.wait(15)
            box["admitted"] = worker_fence.begin_commit()
            if box["admitted"]:
                worker_fence.finish_commit()
            settled.set()
            return [{"role": "assistant", "content": "late"}], "x"

        def host() -> None:
            try:
                run_compress_context_with_progress_timeout(
                    worker=worker, messages=[{"role": "user", "content": "keep"}], system_prompt_fallback="fb",
                    idle_timeout_seconds=idle, total_ceiling_seconds=10.0, fence=fence,
                )
            except BaseException as exc:
                box["raised"] = exc
                box["holder_at_unwind"] = _c3_holder(store)

        box["host"] = threading.Thread(target=host, name="c3-unwinding-host")
        box["host"].start()
        try:
            assert started.wait(10)
            armed.set()
            box["host"].join(10)
            assert not box["host"].is_alive()
            # Host has unwound; the worker is still blocked pre-commit.
            assert isinstance(box.get("raised"), exc_type)
            assert not release.is_set() and not settled.is_set()
            assert fence.is_cancelled
            assert box["holder_at_unwind"] is None, "the unwind must free the worker's lease before returning"
        finally:
            release.set()
        assert settled.wait(10)
        assert box["admitted"] is False, "a worker surviving a host unwind must be refused the commit"
    _c3_drain()


# -- 3. saturation -----------------------------------------------------------------------------------------------


def test_c3_saturated_pool_refuses_fast_and_never_runs_the_refused_job(_c3_llm: FakeLLMServer) -> None:
    from run_agent import AIAgent

    _c3_warm()
    telemetry_agent = AIAgent(
        base_url=_c3_llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model", quiet_mode=True,
        skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"], session_id="c3-saturated",
    )
    release = threading.Event()
    wedged = threading.Barrier(5, timeout=20)  # four workers + this test
    results: dict[int, Any] = {}
    inputs = {i: [{"role": "user", "content": f"m{i}"}] for i in range(4)}

    def blocked_worker(fence: CompressionCommitFence):
        wedged.wait()
        assert release.wait(30)
        return [], "done"

    def host(i: int) -> None:
        results[i] = run_compress_context_with_progress_timeout(
            worker=blocked_worker, messages=inputs[i], system_prompt_fallback=f"fb{i}", idle_timeout_seconds=2.5,
            total_ceiling_seconds=30.0, stall_fallback=False,
        )

    hosts = [threading.Thread(target=host, args=(i,), name=f"c3-sat-{i}") for i in range(4)]
    fifth_ran = threading.Event()
    try:
        for thread in hosts:
            thread.start()
        wedged.wait()  # all four workers are running inside the pool
        for thread in hosts:
            thread.join(20)
            assert not thread.is_alive()
        assert all(results[i][0] is inputs[i] and results[i][1] == f"fb{i}" for i in range(4))
        assert cc._compress_admitted_count == 4

        def fifth_worker(fence: CompressionCommitFence):
            fifth_ran.set()
            return [], "5th"

        fifth = [{"role": "user", "content": "fifth"}]
        with _c3_attempt_log() as records:
            started = time.monotonic()
            msgs, prompt = run_compress_context_with_progress_timeout(
                worker=fifth_worker, messages=fifth, system_prompt_fallback="fifth-fallback",
                idle_timeout_seconds=5.0, total_ceiling_seconds=5.0, telemetry_agent=telemetry_agent,
            )
            elapsed = time.monotonic() - started
        # Asserted while the four workers are still wedged.
        assert not release.is_set()
        assert elapsed < 1.0, f"saturated submission took {elapsed:.2f}s"
        assert msgs is fifth and prompt == "fifth-fallback" and not fifth_ran.is_set()
        saturated = [r for r in records if r.get("failure_class") == "pool_saturated"]
        assert len(saturated) == 1
        assert saturated[0]["commit_status"] == "aborted" and saturated[0]["session_id"] == "c3-saturated"
    finally:
        release.set()
    _c3_drain()
    time.sleep(0.1)  # health: allow HX013 -- a negative window: the refused job must stay unrun after recovery
    assert not fifth_ran.is_set(), "recovered workers must not run the refused job"
    msgs, prompt = run_compress_context_with_progress_timeout(
        worker=lambda fence: ([{"role": "user", "content": "ok"}], "ok"), messages=[{"role": "user", "content": "x"}],
        system_prompt_fallback="fb", idle_timeout_seconds=2.0, total_ceiling_seconds=4.0,
    )
    assert (msgs, prompt) == ([{"role": "user", "content": "ok"}], "ok")
    _c3_drain()


# -- 4. a cancelled attempt cannot clear the cooldown ------------------------------------------------------------


@pytest.mark.parametrize("cancelled", [True, False], ids=["cancelled", "live"])
@_C3_SLOW
@given(n=st.integers(24, 36), strikes=st.integers(1, 3), words=st.text("abcdefghij ", min_size=60, max_size=200))
def test_c3_cancelled_attempt_cannot_clear_failure_cooldown(
    _c3_llm: FakeLLMServer, cancelled: bool, n: int, strikes: int, words: str,
) -> None:
    with _c3_agent(_c3_llm) as (_agent, store, engine):
        for _ in range(strikes):
            engine.record_timeout_failure("timeout")
        before = _c3_cooldown(store)
        assert before is not None
        fence = CompressionCommitFence()
        if cancelled:
            engine.on_summary = lambda: fence.cancel_before_commit()  # the host timed out during the summary call
        _install_compression_cancelled_check(engine, lambda: fence.is_cancelled, _claim_compressor_attempt(engine))
        engine.compress(_c3_transcript(n, words), current_tokens=60_000, bypass_cooldown=True)
        assert engine.summary_calls == 1
        after = _c3_cooldown(store)
        if cancelled:
            assert after is not None and after.until == pytest.approx(before.until, abs=1.0)
            assert engine._consecutive_timeout_failures == strikes
            assert engine._summary_failure_cooldown_until > time.monotonic()
        else:
            assert after is None
            assert engine._consecutive_timeout_failures == 0 and engine._summary_failure_cooldown_until == 0.0


# -- 5. a cancelled fence skips summary work ----------------------------------------------------------------------


@pytest.mark.parametrize("cancel_point", ["before_call", "after_lease"])
@_C3_SLOW
@given(n=st.integers(12, 30), words=st.text("abcdefghij ", min_size=1, max_size=40))
def test_c3_cancelled_fence_skips_summary_work(
    _c3_llm: FakeLLMServer, cancel_point: str, n: int, words: str,
) -> None:
    with _c3_agent(_c3_llm) as (agent, store, engine):
        engine.script = lambda self, messages: [{"role": "user", "content": "should-not-run"}]
        fence = CompressionCommitFence()
        snapshot_checks: list[bool] = []

        def snapshot_is_current() -> bool:  # host validation after the lease: the host times out right here
            snapshot_checks.append(_c3_holder(store) is not None)
            assert fence.cancel_before_commit() is True
            return True

        if cancel_point == "before_call":
            assert fence.cancel_before_commit() is True
        messages = _c3_transcript(n, words)
        original = copy.deepcopy(messages)
        returned, _prompt = compress_context(
            agent, messages, "sys", approx_tokens=120_000, commit_fence=fence,
            snapshot_is_current=snapshot_is_current if cancel_point == "after_lease" else None,
        )
        assert engine.calls == []
        assert returned is messages and messages == original
        assert snapshot_checks == ([True] if cancel_point == "after_lease" else [])
        assert _c3_holder(store) is None


# -- 6. stall interrupt backoff -----------------------------------------------------------------------------------

_C3_STALLED = ("aux_cancel_stalled", "fence_cancel_stalled")
_C3_SUMMARY = [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, {"role": "assistant", "content": "tail"}]


def _c3_stall_script(mode: str, agent: Any, fence: CompressionCommitFence, clock: _C3Clock, idle_s: float):
    def script(engine: _C3Engine, messages: list) -> list:
        clock.advance(idle_s)
        if mode == "fresh_progress_cancel":
            fence.touch_progress()
        if mode in ("aux_cancel_stalled", "early_user_stop", "early_host_cancel"):
            messages[0]["content"] = "must be rolled back"
        if mode == "early_user_stop":
            agent._hard_interrupt_requested.set()
        if mode != "aux_cancel_stalled":
            fence.cancel_before_commit()
        if mode in ("fence_cancel_stalled", "fresh_progress_cancel"):
            return copy.deepcopy(_C3_SUMMARY)
        raise AuxiliaryExplicitCancellation()

    return script


@pytest.mark.parametrize(
    "mode, prior",
    [("aux_cancel_stalled", False), ("fence_cancel_stalled", False), ("aux_cancel_stalled", True),
     ("fence_cancel_stalled", True), ("fresh_progress_cancel", False), ("early_user_stop", False),
     ("early_host_cancel", False)],
)
@settings(max_examples=2, deadline=None, phases=_C3_PHASES)
@given(n=st.integers(12, 30), words=st.text("abcdefghij ", min_size=1, max_size=40),
       idle_factor=st.floats(0.0, 1.0), prior_factor=st.floats(3.0, 10.0))
def test_c3_stall_interrupt_backoff(
    _c3_llm: FakeLLMServer, mode: str, prior: bool, n: int, words: str, idle_factor: float, prior_factor: float,
) -> None:
    idle, _ceiling = resolve_context_compression_timeouts()
    stalled = mode in _C3_STALLED
    # Stalled modes and the fresh-progress mode sit silent for >= the budget (fresh progress then resets it);
    # the early stops land before the budget.
    long_silence = stalled or mode == "fresh_progress_cancel"
    idle_s = idle * (1.0 + 49.0 * idle_factor) if long_silence else idle * 0.99 * idle_factor
    with _c3_agent(_c3_llm) as (agent, store, engine):
        prior_until = None
        if prior:
            engine._record_compression_failure_cooldown(idle * prior_factor, "prior timeout")
            prior_until = _c3_cooldown(store).until
        clock = _C3Clock()
        fence = CompressionCommitFence(monotonic=clock)
        engine.script = _c3_stall_script(mode, agent, fence, clock, idle_s)
        original = _c3_transcript(n, words)
        live = copy.deepcopy(original)
        with _c3_attempt_log() as records:
            compressed, _prompt = compress_context(
                agent, live, "sys", approx_tokens=50_000, force=prior, commit_fence=fence,
            )
        agent._hard_interrupt_requested.clear()
        assert len(engine.calls) == 1
        assert json.dumps(compressed, sort_keys=True) == json.dumps(original, sort_keys=True)
        assert json.dumps(live, sort_keys=True) == json.dumps(original, sort_keys=True)
        assert _c3_holder(store) is None
        seed_messages(store, _C3_SID, {"role": "assistant", "content": "still writable"})
        expected_class = (STALL_INTERRUPTED_FAILURE_CLASS if stalled
                          else "explicit_interrupt" if mode == "early_user_stop" else "commit_fence_cancelled")
        assert [r["failure_class"] for r in records if r.get("commit_status") == "aborted"] == [expected_class]
        assert _c3_outcome(expected_class) == ("skipped" if mode == "early_user_stop" else "failed")
        state = _c3_cooldown(store)
        if not stalled:
            assert state is None
            assert engine.should_compress(50_000) is True
            return
        assert state is not None and STALL_INTERRUPTED_FAILURE_CLASS in str(state.error)
        assert f"msgs={n}" in str(state.error)
        if prior_until is not None:
            assert state.until >= prior_until - 1.0
        assert engine.should_compress(50_000) is False
        engine.calls.clear()
        again, _ = compress_context(agent, copy.deepcopy(original), "sys", approx_tokens=50_000,
                                    commit_fence=CompressionCommitFence())
        assert engine.calls == [] and again == original  # the automatic re-entry is skipped
        engine.script = lambda self, messages: messages
        compress_context(agent, copy.deepcopy(original), "sys", approx_tokens=50_000, force=True,
                         commit_fence=CompressionCommitFence())
        assert engine.calls == [{"force": True}]


# -- 7. store merge + stall classification -----------------------------------------------------------------------


@settings(max_examples=6, deadline=None, phases=_C3_PHASES)
@given(writes=st.lists(st.tuples(st.floats(100.0, 10_000.0), st.text("abcxyz:_", min_size=1, max_size=12)),
                       min_size=1, max_size=6))
@example(writes=[(900.0, "timeout"), (60.0, STALL_INTERRUPTED_FAILURE_CLASS)])  # a shorter later write
def test_c3_store_cooldown_write_merges_max_and_keeps_last_error(writes: list[tuple[float, str]]) -> None:
    with _c3_store() as store:
        now = time.time()
        for offset, error in writes:
            store.messages.record_compression_cooldown(_C3_SID, now + offset, error)
        row = _c3_cooldown(store)
        assert row is not None
        assert row.until == pytest.approx(now + max(o for o, _ in writes), abs=1e-3)
        assert row.error == writes[-1][1]


@settings(max_examples=60, deadline=None)
@given(idle=st.floats(-5.0, 500.0), before=st.floats(0.0, 1_000.0), silent=st.floats(0.0, 1_000.0),
       touched=st.booleans(), use_fence=st.booleans())
@example(idle=100.0, before=500.0, silent=10.0, touched=True, use_fence=True)  # fresh progress after a long silence
@example(idle=100.0, before=500.0, silent=10.0, touched=False, use_fence=True)  # no progress: stalled
@example(idle=100.0, before=0.0, silent=150.0, touched=True, use_fence=True)
@example(idle=100.0, before=0.0, silent=150.0, touched=False, use_fence=False)
@example(idle=100.0, before=0.0, silent=10.0, touched=False, use_fence=False)
@example(idle=0.0, before=0.0, silent=150.0, touched=False, use_fence=True)
def test_c3_stall_classification_reads_idle_since_last_progress(
    idle: float, before: float, silent: float, touched: bool, use_fence: bool,
) -> None:
    quiet = silent if touched and use_fence else before + silent
    if idle > 0 and abs(quiet - idle) < (1e-6 if use_fence else 0.5):
        return  # rounding (fence clock) or real elapsed time (attempt clock) at the exact boundary
    expected = idle > 0 and quiet >= idle
    if use_fence:
        clock = _C3Clock()
        fence = CompressionCommitFence(monotonic=clock)
        clock.advance(before)
        if touched:
            fence.touch_progress()
        clock.advance(silent)
        assert compression_attempt_stalled(commit_fence=fence, started_at=0.0, idle_timeout_seconds=idle) is expected
    else:
        started_at = time.monotonic() - quiet
        assert compression_attempt_stalled(commit_fence=None, started_at=started_at,
                                           idle_timeout_seconds=idle) is expected
