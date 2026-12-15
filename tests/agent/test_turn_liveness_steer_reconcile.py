"""EDGE-031: a correction queued into a turn the liveness watchdog then aborts.

The gateway hands a queued prompt to the running turn as a ticketed steer (the ticket is the
admission id). When the turn stalls, the abort notice must say, per admission id, whether that
correction is still pending (it goes back to its queue place and runs once), was consumed (the
model answered after reading it), or needs confirmation (the model was sent it but never
answered), and offer a resend only when nothing it carried reached the model.
"""

import threading
import time

from agent import turn_liveness
from agent.activity_tracking import ActivityTrackingMixin
from agent.interrupt_control import InterruptControlMixin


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


def test_stalled_turn_reconciles_each_correction_by_ingress_id_before_offering_resend():
    agent = _Agent()
    # Call 1 ran; its tool batch carried correction A; call 2 answered after reading A.
    agent._api_call_count = 1
    agent.steer("use port 8080", ticket="adm-consumed")
    agent._drain_pending_steer()
    agent._api_call_count = 3  # call 3 started: call 2 (the first to see A) returned
    # Correction B rides call 3, which stalls before any answer.
    agent.steer("actually use 9090", ticket="adm-unconfirmed")
    agent._drain_pending_steer()
    # Correction C arrived during the stall and was never drained.
    agent.steer("and log to stderr", ticket="adm-pending")

    assert turn_liveness.reconcile_steer_tickets(agent) == {
        "adm-consumed": "consumed", "adm-unconfirmed": "needs_confirmation", "adm-pending": "pending",
    }
    notice = _stall_and_abort(agent)
    assert "You can retry your message" not in notice
    assert "adm-pending" in notice and "adm-unconfirmed" in notice and "adm-consumed" in notice

    # Settlement after the abort: only the pending correction goes back to its queue (runs once);
    # the model-delivered ones never re-run.
    assert agent.withdraw_steer("adm-pending") is True
    assert agent.withdraw_steer("adm-unconfirmed") is False
    assert agent.withdraw_steer("adm-consumed") is False
    assert turn_liveness.reconcile_steer_tickets(agent) == {}


def test_stalled_turn_without_corrections_still_offers_resend():
    notice = _stall_and_abort(_Agent())
    assert "You can retry your message." in notice
