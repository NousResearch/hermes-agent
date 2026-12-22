"""Attempt-lifecycle regression tests for #97488 / #96775.

Pins the three attempt-level lifecycle guarantees added after PR #98628
collapsed lean compaction to one auxiliary request per attempt:

1. A ceiling/idle-timeout host TEARS DOWN its worker: a cooperative worker is
   joined within the bounded grace (releasing the lease normally), while an
   uninterruptible worker is orphaned behind the poison fence — its late
   result is discarded and, on the total-ceiling path, the durable lease is
   retained until it exits so no new attempt overlaps the unchanged session.
2. A failed/stalled/cancelled attempt records a durable per-session backoff
   (strategy + failure kind stamped into the state.db cooldown row) that
   SURVIVES a gateway restart; the next automatic turn skips the same
   strategy inside the window, and a successful compression clears it.
3. Late results from a superseded attempt are discarded, never committed
   over newer state (generation counter), and a transiently-blocked no-op is
   reported as a soft defer — never compression_exhausted (false auto-reset).
"""

from __future__ import annotations

import copy
import os
import threading
import time
from pathlib import Path
from unittest.mock import patch

import agent.conversation_compression as cc

from agent.conversation_compression import (
    CompressionCommitFence,
    _claim_compressor_attempt,
    _mark_compressor_working_attempt,
    compress_context,
    compression_blocked_transiently,
    run_compress_context_with_progress_timeout,
)
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _build_agent(tmp_path: Path, session_id: str, db=None):
    if db is None:
        db = storage_handle(tmp_path)
        seed_session(db, session_id, "cli")
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )
    agent._compression_feasibility_checked = True
    agent.compression_in_place = True
    agent._cached_system_prompt = "sys"
    agent.context_compressor.threshold_tokens = 1_000
    return db, agent


def _messages():
    return [{"role": "user", "content": f"m{i}"} for i in range(20)]


class TestWorkerTeardownOnCeiling:
    def test_cooperative_worker_joined_within_grace(self):
        """A worker that exits promptly after cancel is joined on the
        total-ceiling path; the lease is released normally (no retention) —
        the sabotage check for this test is removing the
        `_join_cancelled_worker` call, which makes
        `worker_done.is_set()` False when the host returns."""
        original = [{"role": "user", "content": "keep"}]
        worker_done = threading.Event()

        def cooperative_worker(fence: CompressionCommitFence):
            # Continuous progress (the #97488 'last progress 0.0s ago'
            # shape) so only the TOTAL ceiling expires; poll the poison
            # fence like the production worker does between provider phases.
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if fence.is_cancelled:
                    break
                fence.touch_progress()
                time.sleep(0.01)
            # Cooperative-but-not-instant exit: the unwind after seeing the
            # poison takes real time (rollback, telemetry). Long enough that
            # a host WITHOUT the bounded-grace join returns first; far
            # inside the 5s grace for a host WITH it.
            time.sleep(0.08)
            worker_done.set()
            return (original, "late")

        fence = CompressionCommitFence()
        msgs, prompt = run_compress_context_with_progress_timeout(
            worker=cooperative_worker,
            messages=original,
            system_prompt_fallback="fallback",
            # Keep idle expiry outside the total-ceiling test budget.
            idle_timeout_seconds=10.0,
            total_ceiling_seconds=4.0,
            fence=fence,
            stall_fallback=False,
        )
        # The bounded-grace join must have reaped the cooperative worker
        # BEFORE the host returned.
        assert worker_done.is_set(), (
            "host returned before tearing down a cooperative cancelled "
            "worker — bounded-grace join missing (#97488)"
        )
        # Whichever return path won the race (fallback via join, or the
        # worker's own return adopted inside the final wait slice), the
        # transcript must be unchanged.
        assert msgs == [{"role": "user", "content": "keep"}]
        assert prompt in ("fallback", "late")
        # Teardown proved quiescence, so the lease must NOT stay retained.
        assert fence._retain_cancelled_lock_until_worker_done is False

    def test_uninterruptible_worker_is_orphaned_with_lease_retained(self):
        """A worker stuck in an uninterruptible provider call is orphaned:
        the host returns after the grace, the poison fence discards its late
        result, and on the total-ceiling path the durable lease release hook
        does NOT fire while the worker is alive (no overlap window)."""
        original = [{"role": "user", "content": "keep"}]
        release = threading.Event()
        worker_started = threading.Event()
        worker_finished = threading.Event()
        lock_released: list[float] = []

        def stuck_worker(fence: CompressionCommitFence):
            # Continuous progress so only the TOTAL ceiling can expire
            # (the #97488 'last progress 0.0s ago' shape).
            fence.touch_progress()
            worker_started.set()
            while not release.wait(timeout=0.02):
                fence.touch_progress()
            worker_finished.set()
            if not fence.begin_commit():
                return (original, "")
            try:
                return ([{"role": "assistant", "content": "late"}], "late")
            finally:
                fence.finish_commit()

        fence = CompressionCommitFence()
        fence.register_cancelled_lock_release(
            lambda: lock_released.append(time.monotonic())
        )
        real_await = cc._await_worker_within_budget

        def await_after_worker_start(future, worker_fence, **kwargs):
            assert worker_started.wait(timeout=1.0)
            return real_await(future, worker_fence, **kwargs)

        try:
            with patch.object(
                cc,
                "_await_worker_within_budget",
                side_effect=await_after_worker_start,
            ):
                msgs, prompt = run_compress_context_with_progress_timeout(
                    worker=stuck_worker,
                    messages=original,
                    system_prompt_fallback="fallback",
                    idle_timeout_seconds=0.3,
                    total_ceiling_seconds=0.3,
                    fence=fence,
                    stall_fallback=False,
                )
            assert not worker_finished.is_set()
            assert msgs is original and prompt == "fallback"
            assert not lock_released, (
                "durable lease released while the timed-out worker was still "
                "alive — overlap window reopened (#97488)"
            )
        finally:
            release.set()

        assert worker_finished.wait(timeout=1.0)
        # Late result was fence-poisoned, never adopted.
        assert msgs == [{"role": "user", "content": "keep"}]


class TestDurableAttemptBackoff:

    def test_backoff_blocks_same_strategy_reentry_next_turn(self, tmp_path: Path):
        _db, agent = _build_agent(tmp_path, "BACKOFF_REENTRY")
        agent.context_compressor.record_timeout_failure(
            "stall", failure_kind="stalled"
        )
        # Precondition: over threshold, so only the backoff can block.
        assert 500_000 >= agent.context_compressor.threshold_tokens
        should, reason = agent.context_compressor.should_compress_info(500_000)
        assert should is False
        assert reason and reason.startswith("cooldown"), (
            "next-turn re-entry of the same strategy must be skipped inside "
            "the backoff window (#96775)"
        )

    def test_backoff_survives_simulated_gateway_restart(self, tmp_path: Path):
        db, agent = _build_agent(tmp_path, "BACKOFF_RESTART")
        agent.context_compressor.record_timeout_failure(
            "stall before restart", failure_kind="stall_interrupted"
        )
        # Precondition: row is durable in this DB file.
        assert db.messages.read_compression_cooldown("BACKOFF_RESTART", time.time())
        # Simulated restart: brand-new storage handle + brand-new agent
        # objects rebuilt from the same state.db file.
        db2 = storage_handle(tmp_path)
        _db2, agent2 = _build_agent(tmp_path, "BACKOFF_RESTART", db=db2)
        cooldown = agent2.context_compressor.get_active_compression_failure_cooldown(
            refresh=True
        )
        assert cooldown is not None, (
            "backoff must survive a gateway restart via state.db (#96775)"
        )
        assert "stall_interrupted" in (cooldown["error"] or "")
        should, reason = agent2.context_compressor.should_compress_info(500_000)
        assert should is False and reason.startswith("cooldown")

    def test_success_clears_backoff(self, tmp_path: Path):
        db, agent = _build_agent(tmp_path, "BACKOFF_CLEAR")
        compressor = agent.context_compressor
        compressor.record_timeout_failure("stall", failure_kind="stalled")
        assert db.messages.read_compression_cooldown("BACKOFF_CLEAR", time.time())
        # What a successful compression does on commit:
        compressor._clear_compression_failure_cooldown()
        assert db.messages.read_compression_cooldown("BACKOFF_CLEAR", time.time()) is None
        assert compressor.should_compress_info(500_000)[0] is True

    def test_timeout_streak_escalation_survives_simulated_gateway_restart(self, tmp_path: Path):
        """Deterministic stall-fallback escalation arms off the timeout counter, but the gateway
        binds a fresh compressor every turn: a memory-only ladder restarts at zero and a session
        that keeps timing out never earns the fallback rung (#173101)."""
        from agent.conversation_compression import _prior_timeout_failures

        db, agent = _build_agent(tmp_path, "STREAK_RESTART")
        compressor = agent.context_compressor
        compressor.record_timeout_failure("stall", failure_kind="stalled")
        compressor.record_timeout_failure("stall again", failure_kind="stalled")
        assert compressor._consecutive_timeout_failures == 2
        # Simulated restart: brand-new storage handle + brand-new agent objects rebuilt from the
        # same state.db file (the gateway's fresh-agent-per-turn shape).
        db2 = storage_handle(tmp_path)
        _db2, agent2 = _build_agent(tmp_path, "STREAK_RESTART", db=db2)
        cooldown = agent2.context_compressor.get_active_compression_failure_cooldown(refresh=True)
        assert cooldown is not None
        assert _prior_timeout_failures(agent2) == 2, (
            "the timeout ladder rung must survive a restart via the durable cooldown row (#173101)"
        )

    def test_streak_restore_never_lowers_and_ignores_unstamped_rows(self):
        from agent.context_compressor import _restore_timeout_streak

        class _Stub:
            pass

        stub = _Stub()
        stub._consecutive_timeout_failures = 5
        _restore_timeout_streak(stub, "backoff:timeout:streak=1:strategy=lean: boom")
        assert stub._consecutive_timeout_failures == 5  # never lowers a live counter
        _restore_timeout_streak(stub, "session hygiene compression timed out")  # unstamped row
        _restore_timeout_streak(stub, None)
        assert stub._consecutive_timeout_failures == 5
        fresh = _Stub()
        fresh._consecutive_timeout_failures = 0
        _restore_timeout_streak(fresh, "backoff:stalled:streak=2:strategy=lean: boom")
        assert fresh._consecutive_timeout_failures == 2


    def test_stall_backoff_is_never_shorter_than_the_idle_window(self, tmp_path: Path, monkeypatch):
        """The ladder's first rung (60s) undercut a 120s idle stall window, so the next oversized turn
        re-entered the same silent route ~1 min after burning the whole window (#112420). The recorded
        cooldown must cover at least one idle window; a window below the rung leaves the ladder as is."""
        import agent.conversation_compression as cc

        db, agent = _build_agent(tmp_path, "BACKOFF_FLOOR")
        compressor = agent.context_compressor
        monkeypatch.setattr(cc, "resolve_context_compression_timeouts", lambda compression_cfg=None: (120.0, 600.0))
        compressor.record_timeout_failure("stall", failure_kind="stalled")
        assert compressor._summary_failure_cooldown_until - time.monotonic() >= 119.0
        now = time.time()
        durable = db.messages.read_compression_cooldown("BACKOFF_FLOOR", now)
        assert durable is not None and durable.until - now >= 119.0

        compressor._clear_compression_failure_cooldown()
        monkeypatch.setattr(cc, "resolve_context_compression_timeouts", lambda compression_cfg=None: (0.05, 1.0))
        compressor.record_timeout_failure("stall", failure_kind="stalled")
        remaining = compressor._summary_failure_cooldown_until - time.monotonic()
        assert 55.0 <= remaining <= 60.0


class TestSupersessionDiscardsLateResults:
    def test_superseded_attempt_candidate_never_commits(self, tmp_path: Path):
        db, agent = _build_agent(tmp_path, "SUPERSEDE")
        live = _messages()
        original = copy.deepcopy(live)

        def compress_and_get_superseded(messages, **_kwargs):
            # While this attempt's summary was in flight, a NEWER attempt
            # claimed the compressor AND began its own summary work (what a
            # retry/fallback reaching dispatch does).
            newer = _claim_compressor_attempt(agent.context_compressor)
            _mark_compressor_working_attempt(agent.context_compressor, newer)
            return [{"role": "assistant", "content": "stale summary"}]

        agent.context_compressor.compress = compress_and_get_superseded
        out, _prompt = compress_context(
            agent, live, "sys", approx_tokens=500_000
        )
        assert out == original, (
            "late candidate from a superseded attempt must be discarded, "
            "never committed over newer state (#97488)"
        )
        assert live == original
        # Session stayed writable and unrotated.
        assert db.coordination.get_compression_lock_holder(session_id="SUPERSEDE") is None
        seed_messages(db, "SUPERSEDE", {"role": "assistant", "content": "still writable"})


class TestTransientBlockIsNotExhaustion:
    def test_cooldown_blocked_noop_sets_transient_signal(self, tmp_path: Path):
        _db, agent = _build_agent(tmp_path, "TRANSIENT_SIGNAL")
        agent.context_compressor.record_timeout_failure(
            "host ceiling", failure_kind="ceiling_exhausted"
        )
        live = _messages()
        before = copy.deepcopy(live)
        out, _ = compress_context(agent, live, "sys", approx_tokens=500_000)
        # Preconditions: the pass no-oped and it was NOT a lock skip.
        assert out == before
        assert getattr(agent, "_compression_skipped_due_to_lock", None) is None
        assert compression_blocked_transiently(agent) is True, (
            "a cooldown-blocked no-op must be distinguishable from "
            "exhaustion or the gateway falsely auto-resets (#97488)"
        )

    def test_signal_cleared_per_attempt_and_not_set_when_unblocked(
        self, tmp_path: Path
    ):
        _db, agent = _build_agent(tmp_path, "TRANSIENT_CLEAR")
        # Stale signal from a previous pass must not leak.
        agent._compression_blocked_transient = "cooldown:999"
        agent.context_compressor.compress = lambda messages, **kw: list(messages)
        live = _messages()
        compress_context(agent, live, "sys", approx_tokens=500_000)
        assert compression_blocked_transiently(agent) is False



def _summary_response(content: str):
    from unittest.mock import MagicMock

    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    return response


class TestProviderOverflowBypassesCooldown:
    """#100661: a provider-proven overflow must get one REAL summary attempt
    while the summary-failure cooldown is armed. Before the fix every turn of
    a wedged session hit the cooldown gate, returned the soft "temporarily
    paused" deferral, and the next failure extended the ladder — 4 long
    sessions were lost this way. Ordinary (non-overflow) automatic passes
    must still defer."""

    def _armed_agent(self, tmp_path: Path, session_id: str):
        db, agent = _build_agent(tmp_path, session_id)
        # Realistic arming: a failed/stalled attempt recorded the ladder.
        agent.context_compressor.record_timeout_failure(
            "stall", failure_kind="stalled"
        )
        assert agent.context_compressor.should_compress_info(500_000)[0] is False
        return db, agent

    def test_overflow_attempt_invokes_summarizer_while_cooldown_armed(
        self, tmp_path: Path
    ):
        _db, agent = self._armed_agent(tmp_path, "OVERFLOW_BYPASS")
        calls = []

        def fake_call_llm(**kwargs):
            calls.append(kwargs)
            return _summary_response("## Goal\nRecovered after overflow.")

        # Bulky turns so the compacted transcript is genuinely smaller.
        live = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " * 400}
            for i in range(20)
        ]
        with patch("agent.context_compressor.call_llm", fake_call_llm):
            out, _ = compress_context(
                agent, live, "sys", approx_tokens=500_000, bypass_cooldown=True
            )
        assert len(calls) == 1, (
            "provider-proven overflow must reach the summary LLM even while "
            "the failure cooldown is armed (#100661)"
        )
        assert compression_blocked_transiently(agent) is False
        assert len(out) < len(live), "the attempt must actually compact"

    def test_non_overflow_pass_still_deferred_by_cooldown(self, tmp_path: Path):
        _db, agent = self._armed_agent(tmp_path, "OVERFLOW_ORDINARY")
        calls = []

        def fake_call_llm(**kwargs):  # pragma: no cover - must not run
            calls.append(kwargs)
            return _summary_response("unexpected")

        live = _messages()
        before = copy.deepcopy(live)
        with patch("agent.context_compressor.call_llm", fake_call_llm):
            out, _ = compress_context(agent, live, "sys", approx_tokens=500_000)
        assert calls == [] and out == before
        assert compression_blocked_transiently(agent) is True, (
            "ordinary threshold pressure keeps honoring the cooldown (#11529)"
        )
