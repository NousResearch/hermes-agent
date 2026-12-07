"""Gateway-layer regressions for Fix A mid-turn async-delegation delivery.

Covers the steer-based delivery path in ``_deliver_completion_notification_scoped`` and its
durable-claim settle pass ``_settle_steered_completions``: a finished delegation whose target
session is mid-turn is handed to the live agent via ``agent.steer`` (ticketed by delegation id)
instead of an inbox message at an idle boundary; the pre-flight claim is HELD for the whole
buffer span; consumption settles the row with the ORIGINAL claim id; a hard-cancelled or lost
steer is withdrawn, its claim released and the event re-offered.

Harness mirrors ``test_completion_delivery.py`` (minimal runner via ``object.__new__``, isolated
HERMES_HOME + process registry, fake push transport). The fake busy agent inherits the REAL
``InterruptControlMixin`` steer surface, so ``peek_steer_fate`` reads production state.
Internal SQL field verification stays with the 13 persistence tests; these tests assert the
gateway's observable behaviour (delivery state transitions, attempt accounting, no duplication).
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.interrupt_control import InterruptControlMixin
from gateway.config import Platform
from gateway.run import GatewayRunner


# ── Fake busy agent: the REAL steer surface, so peek_steer_fate reads production state ──
class FakeBusyAgent(InterruptControlMixin):
    """A mid-turn agent stub inheriting the production steer/drain/withdraw/clear surface."""

    def __init__(self):
        self._pending_steer_parts = []
        self._pending_steer = None
        self._pending_steer_lock = None  # lock-free stub path (documented in _ic_lock)
        self._pending_redirect = None
        self._pending_redirect_lock = None
        self._interrupt_requested = False
        self._interrupt_message = None
        self._tool_interrupt_reason = None
        self._interrupt_thread_signal_pending = False
        self._turn_user_intervened = False
        self._execution_thread_id = None  # clear_interrupt(hard_cancel=True) skips _set_interrupt
        self.steer_calls = []
        self.refuse_steer = False

    def steer(self, text, *, ticket=None):
        if self.refuse_steer:
            return False
        ok = super().steer(text, ticket=ticket)
        if ok:
            self.steer_calls.append((ticket, text))
        return ok

    def drain(self):
        """The turn's tool-batch drain: hands the buffered steer to the turn (fate -> consumed)."""
        return self._drain_pending_steer()

    def hard_cancel(self):
        """A user /stop: drops the unconsumed steer unread (fate -> dropped)."""
        return self.clear_interrupt(hard_cancel=True)


class AdmittingHandler:
    """Fake push transport recording injected completions (same shape as test_completion_delivery)."""
    platform = Platform.TELEGRAM

    def __init__(self):
        self.sent = []
        self.handle_message = AsyncMock(side_effect=self._accept)
        self._ensure_store = AsyncMock(return_value=MagicMock())

    async def _accept(self, event):
        event._gateway_accepted = True


def _runner(adapter, *, origins=None):
    runner = object.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner.session_store = SimpleNamespace(_ensure_loaded=lambda: None, _entries=dict(origins or {}))
    runner._session_source_cache = {}
    runner._completion_delivery_lock = threading.Lock()
    runner._completion_deliveries_inflight = set()
    runner._completion_deliveries_delivered = OrderedDict()
    runner._completion_delivery_retention = 2048
    runner._background_tasks = set()
    return runner


def _async_event(delegation_id, session_key="agent:main:telegram:dm:12345:678"):
    return {
        "type": "async_delegation", "delegation_id": delegation_id, "session_key": session_key,
        "status": "completed", "goal": "task", "summary": "result", "error": None,
        "dispatched_at": 1_000.0, "completed_at": 1_100.0,
    }


def _persist_pending_completion(event):
    """Create the durable ledger row (dispatch + pending completion) under the isolated HERMES_HOME."""
    import agent.subagents.background as async_delegation
    async_delegation._persist_dispatch({
        "delegation_id": event["delegation_id"], "goal": "task", "toolsets": [],
        "role": "worker", "model": None, "session_key": event.get("session_key", ""),
        "parent_session_id": None, "origin_ui_session_id": "", "dispatched_at": event["dispatched_at"],
    })
    async_delegation._persist_completion(event, {"output": "result"})


def _row_delivery_state(delegation_id):
    """Read the ledger row's delivery state and attempt count (observable via get_delegation)."""
    import agent.subagents.background as async_delegation
    with async_delegation._ledger() as store:
        rec = store.coordination.get_delegation(delegation_id=delegation_id)
    return rec.delivery_state.value, rec.delivery_attempts


@pytest.fixture(autouse=True)
def isolated_registry(tmp_path, monkeypatch):
    """Isolate HERMES_HOME + the process registry, like test_completion_delivery's autouse fixture."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import terminal_backends.process_registry as pr_module

    monkeypatch.setattr(pr_module, "_checkpoint_path", lambda: tmp_path / "processes.json")
    registry = pr_module.ProcessRegistry()
    monkeypatch.setattr(pr_module, "process_registry", registry)
    return registry


# ── Test 1: Standard mid-turn delivery ──
def test_busy_turn_receives_result_as_ticketed_steer(isolated_registry):
    """A finished delegation is handed to the live busy agent as a ticketed steer, not an inbox message."""
    agent = FakeBusyAgent()
    adapter = AdmittingHandler()
    runner = _runner(adapter)
    key = "agent:main:telegram:dm:12345:678"
    runner._peek_session_state = lambda k: SimpleNamespace(turn=SimpleNamespace(agent=agent)) if k == key else None
    event = _async_event("deleg-steer-1", key)
    _persist_pending_completion(event)

    result = asyncio.run(runner._deliver_completion_notification("RESULT-BLOCK", dict(event)))

    # Steer was accepted (not inbox injection).
    assert result is True
    assert len(agent.steer_calls) == 1
    ticket, text = agent.steer_calls[0]
    assert ticket == "async-delegation:deleg-steer-1"
    assert text == "RESULT-BLOCK"

    # Tracker holds the steer with the original claim.
    tracker = runner._steer_tracker()
    assert "deleg-steer-1" in tracker
    sc = tracker["deleg-steer-1"]
    assert sc.delegation_id == "deleg-steer-1"
    assert sc.claim_id  # pre-flight claim was stored
    assert sc.agent is agent

    # Ledger row: pending with 1 attempt (the pre-flight claim).
    state, attempts = _row_delivery_state("deleg-steer-1")
    assert state == "pending"
    assert attempts == 1


# ── Test 2: Long buffer (60/300/600s) keeps the claim alive ──
def test_buffer_survives_long_span_with_claim_renewal(isolated_registry):
    """A steer buffered beyond the 60/300/600s thresholds keeps its claim renewed and the row pending."""
    agent = FakeBusyAgent()
    adapter = AdmittingHandler()
    runner = _runner(adapter)
    key = "agent:main:telegram:dm:12345:678"
    runner._peek_session_state = lambda k: SimpleNamespace(turn=SimpleNamespace(agent=agent)) if k == key else None
    event = _async_event("deleg-long-buffer", key)
    _persist_pending_completion(event)

    # Steer (busy agent).
    result = asyncio.run(runner._deliver_completion_notification("LONG-RESULT", dict(event)))
    assert result is True
    state, attempts = _row_delivery_state("deleg-long-buffer")
    assert state == "pending"
    assert attempts == 1

    # Simulate buffer spans beyond 60/300/600s by backdating steered_at and calling settle multiple times.
    tracker = runner._steer_tracker()
    sc = tracker["deleg-long-buffer"]
    now = time.monotonic()
    # 60s span.
    sc.steered_at = now - 60
    runner._settle_steered_completions()
    # 300s span.
    sc.steered_at = now - 300
    runner._settle_steered_completions()
    # 600s span.
    sc.steered_at = now - 600
    runner._settle_steered_completions()

    # Row still pending, attempts unchanged (refresh doesn't spend an attempt).
    state, attempts = _row_delivery_state("deleg-long-buffer")
    assert state == "pending"
    assert attempts == 1  # refresh renews the lease without consuming an attempt

    # Drain (turn consumes the steer) -> settle acks with the original claim.
    agent.drain()
    runner._settle_steered_completions()
    state, attempts = _row_delivery_state("deleg-long-buffer")
    assert state == "delivered"
    assert attempts == 1


# ── Test 3: Hard cancel drops the steer and re-offers the event ──
def test_hard_cancel_drops_steer_and_reoffers(isolated_registry):
    """A user /stop (hard_cancel) drops the unconsumed steer; the settle pass re-offers the event."""
    agent = FakeBusyAgent()
    adapter = AdmittingHandler()
    runner = _runner(adapter)
    key = "agent:main:telegram:dm:12345:678"
    runner._peek_session_state = lambda k: SimpleNamespace(turn=SimpleNamespace(agent=agent)) if k == key else None
    event = _async_event("deleg-hard-cancel", key)
    _persist_pending_completion(event)

    # Steer (busy agent).
    result = asyncio.run(runner._deliver_completion_notification("CANCEL-RESULT", dict(event)))
    assert result is True
    assert len(agent.steer_calls) == 1

    # Hard cancel (drops the steer unread).
    agent.hard_cancel()

    # Settle pass detects fate=dropped -> re-offers the event.
    runner._settle_steered_completions()

    # Tracker is empty (the steer was popped).
    tracker = runner._steer_tracker()
    assert "deleg-hard-cancel" not in tracker

    # Row: pending (claim released), attempts still 1 (release doesn't increment).
    state, attempts = _row_delivery_state("deleg-hard-cancel")
    assert state == "pending"
    assert attempts == 1

    # The event was re-offered to the completion queue.
    from terminal_backends.process_registry import process_registry
    requeued = [evt for evt in process_registry.completion_queue.queue if evt.get("delegation_id") == "deleg-hard-cancel"]
    assert len(requeued) == 1


# ── Test 4: Agent leaves the session past grace -> re-offer ──
def test_agent_leaves_session_past_grace_reoffers(isolated_registry):
    """When the agent leaves the session and the grace span elapses, the steer is withdrawn and the event re-offered."""
    agent = FakeBusyAgent()
    adapter = AdmittingHandler()
    runner = _runner(adapter)
    key = "agent:main:telegram:dm:12345:678"

    # Start with a busy agent.
    runner._peek_session_state = lambda k: SimpleNamespace(turn=SimpleNamespace(agent=agent)) if k == key else None
    event = _async_event("deleg-agent-leaves", key)
    _persist_pending_completion(event)

    result = asyncio.run(runner._deliver_completion_notification("LEAVE-RESULT", dict(event)))
    assert result is True

    # Agent leaves the session (peek returns None).
    runner._peek_session_state = lambda k: None

    # Backdate steered_at past the grace span (120s default).
    tracker = runner._steer_tracker()
    sc = tracker["deleg-agent-leaves"]
    sc.steered_at = time.monotonic() - 200  # beyond _STEER_SETTLE_GRACE_S

    # Settle pass: fate=buffered, current=None, elapsed>=grace -> withdraw + re-offer.
    runner._settle_steered_completions()

    # Tracker is empty.
    assert "deleg-agent-leaves" not in runner._steer_tracker()

    # Row: pending (claim released).
    state, attempts = _row_delivery_state("deleg-agent-leaves")
    assert state == "pending"
    assert attempts == 1

    # Event re-offered.
    from terminal_backends.process_registry import process_registry
    requeued = [evt for evt in process_registry.completion_queue.queue if evt.get("delegation_id") == "deleg-agent-leaves"]
    assert len(requeued) == 1


# ── Test 5: Duplicate offer is idempotent (no second steer) ──
def test_duplicate_offer_is_idempotent(isolated_registry):
    """A second delivery offer for the same delegation while the steer is buffered is ignored (no duplicate steer)."""
    agent = FakeBusyAgent()
    adapter = AdmittingHandler()
    runner = _runner(adapter)
    key = "agent:main:telegram:dm:12345:678"
    runner._peek_session_state = lambda k: SimpleNamespace(turn=SimpleNamespace(agent=agent)) if k == key else None
    event = _async_event("deleg-duplicate", key)
    _persist_pending_completion(event)

    # First offer: steer accepted.
    result1 = asyncio.run(runner._deliver_completion_notification("DUP-RESULT", dict(event)))
    assert result1 is True
    assert len(agent.steer_calls) == 1

    # Second offer: the pre-flight claim fails (fresh claim on the row), so it returns None (dedup).
    result2 = asyncio.run(runner._deliver_completion_notification("DUP-RESULT", dict(event)))
    assert result2 is None  # claim failed -> early_result None

    # Still only one steer.
    assert len(agent.steer_calls) == 1

    # Row: pending, attempts=1 (the second offer didn't increment).
    state, attempts = _row_delivery_state("deleg-duplicate")
    assert state == "pending"
    assert attempts == 1


# ── Test 6: Steer refused -> falls through to inbox injection ──
def test_steer_refused_falls_through_to_inbox(isolated_registry):
    """When the agent refuses the steer, the delivery falls through to the normal inbox injection path."""
    agent = FakeBusyAgent()
    agent.refuse_steer = True
    adapter = AdmittingHandler()
    runner = _runner(adapter)
    key = "agent:main:telegram:dm:12345:678"
    runner._peek_session_state = lambda k: SimpleNamespace(turn=SimpleNamespace(agent=agent)) if k == key else None
    event = _async_event("deleg-steer-refused", key)
    _persist_pending_completion(event)

    # Steer refused -> _try_steering_into_busy_turn returns False -> falls through to inbox injection.
    result = asyncio.run(runner._deliver_completion_notification("REFUSED-RESULT", dict(event)))

    # Inbox injection was used (adapter.handle_message was called).
    assert result is True
    assert adapter.handle_message.await_count >= 1

    # No steer was recorded.
    assert len(agent.steer_calls) == 0

    # Tracker is empty (no steer was stored).
    assert "deleg-steer-refused" not in runner._steer_tracker()

    # Row: delivered (the inbox injection path acks immediately).
    state, attempts = _row_delivery_state("deleg-steer-refused")
    assert state == "delivered"
    assert attempts == 1


# ── Test 7: No busy agent -> falls through to inbox injection ──
def test_no_busy_agent_falls_through_to_inbox(isolated_registry):
    """When no busy agent is present, the delivery falls through to the normal inbox injection path."""
    adapter = AdmittingHandler()
    runner = _runner(adapter)
    key = "agent:main:telegram:dm:12345:678"
    runner._peek_session_state = lambda k: None  # no agent
    event = _async_event("deleg-no-agent", key)
    _persist_pending_completion(event)

    # No agent -> _try_steering_into_busy_turn returns False -> inbox injection.
    result = asyncio.run(runner._deliver_completion_notification("NO-AGENT-RESULT", dict(event)))

    assert result is True
    assert adapter.handle_message.await_count >= 1

    # Row: delivered.
    state, attempts = _row_delivery_state("deleg-no-agent")
    assert state == "delivered"
    assert attempts == 1