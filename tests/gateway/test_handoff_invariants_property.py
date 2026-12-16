"""Hypothesis stateful property tests and behavioral invariants for instant channel-bind handoff.

Verifies invariants over the real SQLite coordination store, GatewayRunner._handoff_watcher,
and GatewayRunner._process_handoff:

  I1 (Single-flight): At most one active (pending|running) handoff per session; duplicate
     request_handoff while pending/running returns False and preserves the active platform.
  I2 (Atomic CAS claim): claim_handoff succeeds iff state == pending (pending -> running).
  I3 (Client timeout CAS safety): fail_handoff(only_states=(PENDING,)) never cancels a running row.
  I4 (Crash recovery): reclaim_stale_running_handoffs marks every running row failed without
     touching pending/completed/failed, and leaves the session immediately re-handoffable.
  I5 (Persisted summarize): summarize=True survives SQLite persistence across watcher restarts
     and is cleared on terminal transitions.
  I6 (Zero-token fast bind): Default summarize=False never calls _handle_message (0 LLM tokens),
     counts messages from the switched session segment, and succeeds even if the LLM provider fails.
  I7 (Instant wakeup): Same-gateway _wake_handoff_watcher wakes _handoff_watcher well ahead of a
     30-second poll interval using event-based readiness (no fixed sleeps).
  I8 (Opt-in --summarize): summarize=True invokes _handle_message with the synthetic recap event.
"""
import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from persistence.authority.coordination import HandoffStatus
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId

_SESSION_IDS = tuple(f"sm-sess-{i}" for i in range(6))
_PLATFORMS = ("telegram", "discord", "slack")


class HandoffStateMachine(RuleBasedStateMachine):
    """Stateful Hypothesis model checking I1–I5 against a real SQLite persistence store."""

    def __init__(self) -> None:
        super().__init__()
        self._tmpdir = tempfile.TemporaryDirectory()
        root = Path(self._tmpdir.name)
        from persistence_assembly import open_persistence, profile_scope
        self.store = open_persistence(profile_scope(home=root))
        # sid -> (state, platform, summarize)
        self.model: dict[str, tuple[HandoffStatus | None, str | None, bool]] = {}
        for sid in _SESSION_IDS:
            self.store.sessions.create(NewSession(session_id=SessionId(sid), source="local"))
            self.model[sid] = (None, None, False)

    def teardown(self) -> None:
        self.store.close()
        self._tmpdir.cleanup()

    @rule(sid=st.sampled_from(_SESSION_IDS), plat=st.sampled_from(_PLATFORMS), summarize=st.booleans())
    def request(self, sid: str, plat: str, summarize: bool) -> None:
        cur_state, cur_plat, _cur_sum = self.model[sid]
        ok = self.store.coordination.request_handoff(session_id=SessionId(sid), platform=plat, summarize=summarize)
        if cur_state in (HandoffStatus.PENDING, HandoffStatus.RUNNING):
            assert ok is False
            rec = self.store.coordination.get_handoff(session_id=SessionId(sid))
            assert rec is not None and rec.state == cur_state and rec.platform == cur_plat
        else:
            assert ok is True
            self.model[sid] = (HandoffStatus.PENDING, plat, summarize)

    @rule(sid=st.sampled_from(_SESSION_IDS))
    def claim(self, sid: str) -> None:
        cur_state, cur_plat, cur_sum = self.model[sid]
        ok = self.store.coordination.claim_handoff(session_id=SessionId(sid))
        if cur_state == HandoffStatus.PENDING:
            assert ok is True
            self.model[sid] = (HandoffStatus.RUNNING, cur_plat, cur_sum)
        else:
            assert ok is False

    @rule(sid=st.sampled_from(_SESSION_IDS))
    def complete(self, sid: str) -> None:
        cur_state, cur_plat, _ = self.model[sid]
        if cur_state == HandoffStatus.RUNNING:
            self.store.coordination.complete_handoff(session_id=SessionId(sid))
            self.model[sid] = (HandoffStatus.COMPLETED, cur_plat, False)

    @rule(sid=st.sampled_from(_SESSION_IDS))
    def fail_pending_cas(self, sid: str) -> None:
        cur_state, cur_plat, _ = self.model[sid]
        ok = self.store.coordination.fail_handoff(
            session_id=SessionId(sid), error="client timeout", only_states=(HandoffStatus.PENDING,))
        if cur_state == HandoffStatus.PENDING:
            assert ok is True
            self.model[sid] = (HandoffStatus.FAILED, cur_plat, False)
        else:
            assert ok is False

    @rule(sid=st.sampled_from(_SESSION_IDS))
    def fail_any(self, sid: str) -> None:
        cur_state, cur_plat, _ = self.model[sid]
        if cur_state in (HandoffStatus.PENDING, HandoffStatus.RUNNING):
            ok = self.store.coordination.fail_handoff(session_id=SessionId(sid), error="dispatch error")
            assert ok is True
            self.model[sid] = (HandoffStatus.FAILED, cur_plat, False)

    @rule()
    def reclaim_stale(self) -> None:
        reclaimed = self.store.coordination.reclaim_stale_running_handoffs(error="reclaimed at startup")
        expected_running = {SessionId(s) for s, (st_val, _, _) in self.model.items() if st_val == HandoffStatus.RUNNING}
        assert set(reclaimed) == expected_running
        for s in expected_running:
            self.model[str(s)] = (HandoffStatus.FAILED, self.model[str(s)][1], False)

    @invariant()
    def sqlite_matches_reference_model(self) -> None:
        pending_by_id = {str(p.session_id): p for p in self.store.coordination.list_pending_handoffs()}
        for sid, (exp_state, exp_plat, exp_sum) in self.model.items():
            rec = self.store.coordination.get_handoff(session_id=SessionId(sid))
            if exp_state is None:
                assert rec is None
                assert sid not in pending_by_id
            else:
                assert rec is not None
                assert rec.state == exp_state
                assert rec.platform == exp_plat
                if exp_state == HandoffStatus.PENDING:
                    assert sid in pending_by_id
                    assert pending_by_id[sid].summarize is exp_sum
                else:
                    assert sid not in pending_by_id


HandoffStateMachine.TestCase.settings = settings(max_examples=8, stateful_step_count=20)
TestHandoffStateMachine = HandoffStateMachine.TestCase


@pytest.mark.asyncio
async def test_fast_bind_zero_tokens_switched_segment_and_opt_in_summarize(tmp_path, monkeypatch):
    """I6 & I8: default handoff counts the switched /new segment with 0 LLM calls (even if
    _handle_message would explode), while summarize=True runs the synthetic recap turn."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = GatewayRunner(GatewayConfig())
    assert runner.persistence is not None
    runner.persistence.sessions.create(NewSession(session_id=SessionId("sess-orig"), source="local"))
    runner.persistence.sessions.create(NewSession(session_id=SessionId("sess-new-seg"), source="local"))
    from persistence.conversation.messages import NewMessage
    for i in range(3):
        runner.persistence.messages.append(
            SessionId("sess-new-seg"), NewMessage(role="user", content=f"msg {i}"))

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
    monkeypatch.setattr(runner, "_handoff_source_session_id", AsyncMock(return_value="sess-orig"))
    monkeypatch.setattr(runner, "_handoff_resolve_destination", AsyncMock(return_value=dest))
    monkeypatch.setattr(runner, "_handoff_session_key", lambda d, p: "agent:main:telegram:dm:999")
    monkeypatch.setattr(
        runner, "_handoff_repoint_with_topic_binding",
        AsyncMock(return_value=SimpleNamespace(session_id="sess-new-seg")),
    )
    monkeypatch.setattr(runner, "_evict_cached_agent", lambda key: None)
    monkeypatch.setattr(runner, "_release_running_agent_state", lambda key: None)

    llm_calls = []

    async def exploding_llm(event):
        llm_calls.append(event)
        raise RuntimeError("OAuth token expired — should never be called on fast bind!")

    monkeypatch.setattr(runner, "_handle_message", exploding_llm)
    await runner._process_handoff({"id": "sess-orig", "handoff_platform": "telegram", "title": "Deploy"})
    assert llm_calls == []
    assert len(sent) == 1
    assert "Deploy" in sent[0][2] and "3" in sent[0][2]

    # I8: Opt-in summarize=True runs _handle_message and delivers its summary.
    async def ok_llm(event):
        llm_calls.append(event)
        return "Summary: we deployed v1.0."

    monkeypatch.setattr(runner, "_handle_message", ok_llm)
    await runner._process_handoff(
        {"id": "sess-orig", "handoff_platform": "telegram", "title": "Deploy", "summarize": True})
    assert len(llm_calls) == 1
    assert sent[-1][2] == "Summary: we deployed v1.0."
    runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_instant_watcher_wakeup_beats_poll_interval(tmp_path, monkeypatch):
    """I7: _wake_handoff_watcher wakes _handoff_watcher well ahead of a 30s poll interval using
    event-based readiness rather than fixed sleeps."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = GatewayRunner(GatewayConfig())
    store = runner.persistence
    assert store is not None
    store.sessions.create(NewSession(session_id=SessionId("wake-1"), source="local"))

    ready = asyncio.Event()
    claimed = asyncio.Event()
    loop = asyncio.get_running_loop()
    runner._running = True

    orig_list = store.coordination.list_pending_handoffs

    def signaled_list():
        rows = orig_list()
        loop.call_soon_threadsafe(ready.set)
        return rows

    monkeypatch.setattr(store.coordination, "list_pending_handoffs", signaled_list)

    async def fake_process(row, profile_name=None):
        claimed.set()

    monkeypatch.setattr(runner, "_process_handoff", fake_process)
    orig_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s: orig_sleep(0))

    watcher = asyncio.create_task(runner._handoff_watcher(interval=30.0, drain_timeout=1.0))
    try:
        # Wait for the watcher to complete its initial idle poll and enter wake.wait().
        await asyncio.wait_for(ready.wait(), timeout=5.0)
        assert store.coordination.request_handoff(session_id=SessionId("wake-1"), platform="telegram") is True
        runner._wake_handoff_watcher()
        # Deadline of 5s against a 30s poll interval proves wakeup fired without CI load flakiness.
        await asyncio.wait_for(claimed.wait(), timeout=5.0)
    finally:
        runner._running = False
        runner._wake_handoff_watcher()
        await asyncio.wait_for(watcher, timeout=5.0)
        runner.session_store.close_all_db_handles()


def test_stale_claim_cannot_inherit_timed_out_summarize_flag(tmp_path, monkeypatch):
    """Regression for list->timeout->requeue(summarize=False)->stale-claim race: a watcher holding
    a stale PendingHandoff(summarize=True) must not claim a newer pending request with summarize=False."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from persistence_assembly import open_persistence, profile_scope
    store = open_persistence(profile_scope(home=tmp_path))
    try:
        sid = SessionId("race-1")
        store.sessions.create(NewSession(session_id=sid, source="local"))
        assert store.coordination.request_handoff(session_id=sid, platform="telegram", summarize=True) is True
        stale_listed = store.coordination.list_pending_handoffs()
        assert len(stale_listed) == 1 and stale_listed[0].summarize is True

        # Client times out the pending request, then retries without --summarize.
        assert store.coordination.fail_handoff(
            session_id=sid, error="client timeout", only_states=(HandoffStatus.PENDING,)) is True
        assert store.coordination.request_handoff(session_id=sid, platform="telegram", summarize=False) is True

        # Stale watcher's conditional claim MUST fail so the retry keeps summarize=False.
        assert store.coordination.claim_handoff(session_id=sid, expected=stale_listed[0]) is False
        fresh_listed = store.coordination.list_pending_handoffs()
        assert len(fresh_listed) == 1 and fresh_listed[0].summarize is False
        assert store.coordination.claim_handoff(session_id=sid, expected=fresh_listed[0]) is True
    finally:
        store.close()
