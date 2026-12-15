"""EDGE-031: a correction queued into a turn the liveness watchdog then aborts.

The gateway hands a queued prompt to the running turn as a ticketed steer (the ticket is the
admission id). When the turn stalls, the abort notice must say, per admission id, whether that
correction is still pending (it goes back to its queue place and runs once), was answered (a model
response came back from a request that carried it), or needs confirmation (it was sent, no response
came back), and offer a resend only when the turn held no correction at all.
"""

import threading
import time

from agent import turn_liveness
from agent.activity_tracking import ActivityTrackingMixin
from agent.interrupt_control import InterruptControlMixin, note_model_response


class _Agent(InterruptControlMixin, ActivityTrackingMixin):
    def __init__(self):
        self._pending_steer = None
        self._pending_steer_lock = threading.Lock()
        self._api_call_count = 0
        self._executing_tools = False
        self.warnings = []

    def _emit_warning(self, text):
        self.warnings.append(text)


def _stall_and_abort(agent):
    agent._touch_activity("stalled request")
    agent._last_activity_ts = time.time() - 3600
    aborted = []
    watchdog = turn_liveness.TurnLivenessWatchdog(
        agent, session_id="s", timeout_s=60, poll_s=1, stop_event=threading.Event(),
        activity_lock=agent._liveness_activity_lock(), is_turn_active=lambda: True,
        commit_abort=lambda snapshot, message: aborted.append(message) or True,
        deactivate_turn=lambda: None,
    )
    watchdog._awake_idle.measure = lambda idle: idle
    assert watchdog._tick() is False
    assert aborted, "the watchdog committed the abort"
    return agent.warnings[-1]


def test_stalled_turn_reconciles_each_correction_by_its_response_boundary_evidence():
    agent = _Agent()
    agent.steer("use port 8080", ticket="adm-answered")
    agent._drain_pending_steer()
    note_model_response(agent)  # the request carrying A returned a response
    agent.steer("actually use 9090", ticket="adm-unconfirmed")
    agent._drain_pending_steer()
    # Call counters and tool state move (retries, a tool batch) but no response came back for B.
    agent._api_call_count, agent._executing_tools = 7, True
    agent.steer("and log to stderr", ticket="adm-pending")  # arrived during the stall, never drained

    assert turn_liveness.reconcile_steer_tickets(agent) == {
        "adm-answered": "consumed", "adm-unconfirmed": "needs_confirmation", "adm-pending": "pending",
    }
    notice = _stall_and_abort(agent)
    assert "retry your message" not in notice and "applied" not in notice.lower()
    assert "unanswered; do not resend" in notice
    assert all(ticket in notice for ticket in ("adm-pending", "adm-unconfirmed", "adm-answered"))

    # The settlement reads each delivered ticket's evidence, then only the pending one goes back to
    # its queue (runs once); the delivered ones never re-run.
    assert agent.steer_evidence("adm-unconfirmed") == "needs_confirmation"
    assert agent.steer_evidence("adm-answered") == "consumed"
    assert agent.withdraw_steer("adm-pending") is True
    assert agent.withdraw_steer("adm-unconfirmed") is False
    assert agent.withdraw_steer("adm-answered") is False
    assert turn_liveness.reconcile_steer_tickets(agent) == {}


def test_a_failed_reconciliation_never_offers_a_resend(monkeypatch):
    agent = _Agent()
    agent.steer("use port 8080", ticket="adm-x")

    def _boom(_agent):
        raise RuntimeError("lock poisoned")

    monkeypatch.setattr(turn_liveness, "reconcile_steer_tickets", _boom)
    notice = _stall_and_abort(agent)
    assert "retry" not in notice.lower()
    assert "could not be confirmed" in notice


def test_stalled_turn_without_corrections_still_offers_resend():
    notice = _stall_and_abort(_Agent())
    assert "You can retry your message." in notice
