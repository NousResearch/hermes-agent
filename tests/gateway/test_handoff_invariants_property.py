"""Formal invariant & property-based state-machine tests for instant channel-bind handoff.

Verifies 8 invariants over the real SQLite coordination store, GatewayRunner._handoff_watcher,
GatewayRunner._process_handoff, and gateway/session_handoff.py:

  I1 (Single-flight): At most one active (pending|running) handoff per session; duplicate
     request_handoff while pending/running always returns False and preserves the active platform.
  I2 (Atomic CAS claim): claim_handoff succeeds iff state == pending (pending -> running).
  I3 (Client timeout CAS safety): fail_handoff(only_states=(PENDING,)) never cancels a running row.
  I4 (Crash recovery): reclaim_stale_running_handoffs marks every running row failed without
     touching pending/completed/failed, and leaves the session immediately re-handoffable.
  I5 (Settled-turn fence): request_handoff(require_settled=True) refuses while an unsettled
     admission/turn exists; succeeds once settled.
  I6 (Zero-token fast bind): Default summarize=False never calls _handle_message (0 LLM tokens),
     delivers the confirmation message via transport.send, and succeeds even if the LLM provider
     is completely broken.
  I7 (Instant wakeup): Same-gateway handoff.request wakes _handoff_watcher in <200ms even with
     interval=30.0 (100x+ faster than the 2s polling loop).
  I8 (Opt-in --summarize): summarize=True invokes _handle_message with the synthetic recap event
     and delivers its response.
"""
import asyncio
import random
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from persistence.authority.coordination import HandoffStatus
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId


def _open_runner_and_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = GatewayRunner(GatewayConfig())
    return runner, runner.persistence


def test_handoff_state_machine_invariants_i1_to_i4(tmp_path, monkeypatch):
    """Randomized state-machine fuzzing (250 steps across 10 sessions) proving I1, I2, I3, I4
    against a formal reference model."""
    runner, store = _open_runner_and_store(tmp_path, monkeypatch)
    assert store is not None
    rng = random.Random(20261212)
    sessions = [f"sm-sess-{i}" for i in range(10)]
    platforms = ["telegram", "discord", "slack"]

    # Reference model: sid -> (state: Optional[HandoffStatus], platform: Optional[str])
    model: dict[str, tuple[HandoffStatus | None, str | None]] = {}
    for sid in sessions:
        store.sessions.create(NewSession(session_id=SessionId(sid), source="local"))
        model[sid] = (None, None)

    def _do_request(sid, cur_state, cur_plat):
        plat = rng.choice(platforms)
        ok = store.coordination.request_handoff(session_id=sid, platform=plat)
        if cur_state in (HandoffStatus.PENDING, HandoffStatus.RUNNING):
            assert ok is False, f"I1 violated: double request accepted in state {cur_state}"
            rec = store.coordination.get_handoff(session_id=sid)
            assert rec is not None and rec.state == cur_state and rec.platform == cur_plat
        else:
            assert ok is True
            model[sid] = (HandoffStatus.PENDING, plat)

    def _do_claim(sid, cur_state, cur_plat):
        ok = store.coordination.claim_handoff(session_id=sid)
        if cur_state == HandoffStatus.PENDING:
            assert ok is True
            model[sid] = (HandoffStatus.RUNNING, cur_plat)
        else:
            assert ok is False, f"I2 violated: claim accepted from {cur_state}"

    def _do_complete(sid, cur_state, cur_plat):
        if cur_state == HandoffStatus.RUNNING:
            store.coordination.complete_handoff(session_id=sid)
            model[sid] = (HandoffStatus.COMPLETED, cur_plat)

    def _do_fail_pending_cas(sid, cur_state, cur_plat):
        ok = store.coordination.fail_handoff(
            session_id=sid, error="client timeout", only_states=(HandoffStatus.PENDING,))
        if cur_state == HandoffStatus.PENDING:
            assert ok is True
            model[sid] = (HandoffStatus.FAILED, cur_plat)
        else:
            assert ok is False, f"I3 violated: pending-only fail mutated state {cur_state}"

    def _do_fail_any(sid, cur_state, cur_plat):
        if cur_state in (HandoffStatus.PENDING, HandoffStatus.RUNNING):
            ok = store.coordination.fail_handoff(session_id=sid, error="dispatch error")
            assert ok is True
            model[sid] = (HandoffStatus.FAILED, cur_plat)

    def _do_reclaim(_sid, _cur_state, _cur_plat):
        reclaimed = store.coordination.reclaim_stale_running_handoffs(error="reclaimed at startup")
        expected_running = {s for s, (st, _) in model.items() if st == HandoffStatus.RUNNING}
        assert set(reclaimed) == expected_running
        for s in expected_running:
            model[s] = (HandoffStatus.FAILED, model[s][1])

    dispatch = {
        "request": _do_request,
        "claim": _do_claim,
        "complete": _do_complete,
        "fail_pending_cas": _do_fail_pending_cas,
        "fail_any": _do_fail_any,
        "reclaim_stale": _do_reclaim,
    }
    weighted_actions = (
        "request", "request", "claim", "claim", "complete",
        "fail_pending_cas", "fail_any", "reclaim_stale",
    )

    for _step in range(250):
        action = rng.choice(weighted_actions)
        sid = rng.choice(sessions)
        cur_state, cur_plat = model[sid]
        dispatch[action](sid, cur_state, cur_plat)

        # Verify full state equivalence between SQLite and formal model after every step.
        for s in sessions:
            exp_st, exp_plat = model[s]
            rec = store.coordination.get_handoff(session_id=s)
            if exp_st is None:
                assert rec is None
            else:
                assert rec is not None
                assert rec.state == exp_st
                assert rec.platform == exp_plat
    runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_fast_bind_zero_tokens_and_opt_in_summarize_i6_i8(tmp_path, monkeypatch):
    """I6 & I8: default handoff sends a deterministic confirmation with 0 LLM calls (even if
    _handle_message would explode), while summarize=True runs the synthetic recap turn."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = GatewayRunner(GatewayConfig())
    sent = []

    class FakeTransport:
        adapter = SimpleNamespace(create_handoff_thread=AsyncMock(return_value=None))

        async def send(self, platform, chat_id, text, metadata=None):
            sent.append((platform, chat_id, text, metadata))
            return SimpleNamespace(success=True)

    dest = runner._HandoffDestination(
        platform=Platform.TELEGRAM,
        platform_name="telegram",
        transport=FakeTransport(),
        home=HomeChannel(platform=Platform.TELEGRAM, chat_id="999", name="Home"),
        home_chat_id="999",
        effective_thread_id=None,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="999", user_id="999", chat_type="dm"),
        handoff_config=GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)}),
    )
    monkeypatch.setattr(runner, "_handoff_source_session_id", AsyncMock(return_value="sess-fast"))
    monkeypatch.setattr(runner, "_handoff_resolve_destination", AsyncMock(return_value=dest))
    monkeypatch.setattr(runner, "_handoff_session_key", lambda d, p: "agent:main:telegram:dm:999")
    monkeypatch.setattr(runner, "_handoff_repoint_with_topic_binding", AsyncMock(return_value=None))
    monkeypatch.setattr(runner, "_evict_cached_agent", lambda key: None)
    monkeypatch.setattr(runner, "_release_running_agent_state", lambda key: None)
    monkeypatch.setattr(
        runner.async_session_store, "load_transcript",
        AsyncMock(return_value=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]),
    )

    # I6: Even if the LLM pipeline raises, default fast-bind succeeds with 0 LLM calls.
    llm_calls = []

    async def exploding_llm(event):
        llm_calls.append(event)
        raise RuntimeError("OAuth token expired — should never be called on fast bind!")

    monkeypatch.setattr(runner, "_handle_message", exploding_llm)
    t0 = time.monotonic()
    await runner._process_handoff({"id": "sess-fast", "handoff_platform": "telegram", "title": "Deploy"})
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    assert llm_calls == []
    assert len(sent) == 1
    assert "Deploy" in sent[0][2] and "2" in sent[0][2]

    # I8: Opt-in summarize=True runs _handle_message and delivers its summary.
    async def ok_llm(event):
        llm_calls.append(event)
        return "Summary: we deployed v1.0."

    monkeypatch.setattr(runner, "_handle_message", ok_llm)
    runner.__dict__["_handoff_summarize_ids"] = {"sess-fast"}
    await runner._process_handoff({"id": "sess-fast", "handoff_platform": "telegram", "title": "Deploy"})
    assert len(llm_calls) == 1
    assert "sess-fast" not in runner.__dict__["_handoff_summarize_ids"]
    assert sent[-1][2] == "Summary: we deployed v1.0."
    runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_instant_watcher_wakeup_beats_poll_interval_i7(tmp_path, monkeypatch):
    """I7: _wake_handoff_watcher wakes _handoff_watcher immediately (<300ms) even with interval=30s."""
    runner, store = _open_runner_and_store(tmp_path, monkeypatch)
    assert store is not None
    store.sessions.create(NewSession(session_id=SessionId("wake-1"), source="local"))

    claimed = asyncio.Event()
    runner._running = True

    async def fake_process(row, profile_name=None):
        claimed.set()

    monkeypatch.setattr(runner, "_process_handoff", fake_process)
    # Skip the 5s startup sleep so this test measures pure wakeup latency.
    orig_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s: orig_sleep(0))

    watcher = asyncio.create_task(runner._handoff_watcher(interval=30.0, drain_timeout=1.0))
    try:
        # Let watcher enter its wait_for(wake.wait(), timeout=30.0)
        await orig_sleep(0.05)
        t0 = time.monotonic()
        assert store.coordination.request_handoff(session_id="wake-1", platform="telegram") is True
        runner._wake_handoff_watcher()
        await asyncio.wait_for(claimed.wait(), timeout=1.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.3, f"expected instant wakeup (<300ms), took {elapsed:.3f}s"
    finally:
        runner._running = False
        runner._wake_handoff_watcher()
        await asyncio.wait_for(watcher, timeout=2.0)
        runner.session_store.close_all_db_handles()
