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


def _stall_and_abort_with_real_interrupt(agent) -> str:
    """Exercise the real watchdog order: commit_abort interrupts the agent first, then notice reconciles."""
    agent._execution_thread_id = None
    agent._hard_interrupt_requested = threading.Event()
    agent._active_children_lock = threading.Lock()
    agent._active_children = []
    agent.quiet_mode = True
    agent._touch_activity("stalled request")
    agent._last_activity_ts = time.time() - 3600
    watchdog = turn_liveness.TurnLivenessWatchdog(
        agent, session_id="s-real", timeout_s=60, poll_s=1, stop_event=threading.Event(),
        activity_lock=agent._liveness_activity_lock(), is_turn_active=lambda: True,
        commit_abort=lambda _snap, msg: agent.interrupt(
            msg, hard_cancel=True, tool_reason="turn liveness watchdog",
        ),
        deactivate_turn=lambda: None,
    )
    watchdog._awake_idle.measure = lambda idle: idle
    assert watchdog._tick() is False
    return agent.warnings[-1]


def test_ticketed_redirect_reconciles_pending_and_records_evidence():
    agent = _Agent()
    agent._interrupt_requested = False
    agent._model_request_active = threading.Event()
    agent._model_request_active.set()
    assert agent.redirect("switch to option B", ticket="adm-redir") is True

    # Real watchdog order: interrupt() clears _pending_redirect_parts first, then reconcile runs.
    notice = _stall_and_abort_with_real_interrupt(agent)
    assert turn_liveness.reconcile_steer_tickets(agent) == {"adm-redir": "pending"}
    assert "You can retry your message." not in notice
    assert "adm-redir" in notice
    assert agent.withdraw_steer("adm-redir") is True

    # Fresh ticketed redirect drained and answered: evidence moves sent -> consumed.
    agent._interrupt_requested = False
    agent._hard_interrupt_requested = threading.Event()
    assert agent.redirect("switch to option C", ticket="adm-redir-2") is True
    assert agent._drain_pending_redirect() == "switch to option C"
    assert agent.steer_evidence("adm-redir-2") == "needs_confirmation"
    note_model_response(agent)
    assert agent.steer_evidence("adm-redir-2") == "consumed"
    assert turn_liveness.reconcile_steer_tickets(agent) == {"adm-redir-2": "consumed"}


def test_staged_undispatched_correction_reconciles_pending_until_dispatched_or_persisted():
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from agent.interrupt_control import note_model_dispatch
    from agent.voice_turn_route import spoken_steer_row

    agent = _Agent()
    agent._interrupt_requested = False
    agent.steer("not sent yet", ticket="adm-staged")
    drained = agent._drain_pending_steer()
    row = spoken_steer_row(agent, drained)

    # Unpersisted + undispatched: watchdog notice reports pending (matches take_back_undispatched_steers).
    notice = _stall_and_abort_with_real_interrupt(agent)
    assert turn_liveness.reconcile_steer_tickets(agent) == {"adm-staged": "pending"}
    assert "Not yet read; kept queued and will run once: adm-staged." in notice
    assert "Sent to the model" not in notice

    # Once persisted, take-back will not restore it: reconcile reports needs_confirmation.
    row[_DB_PERSISTED_MARKER] = True
    assert turn_liveness.reconcile_steer_tickets(agent) == {"adm-staged": "needs_confirmation"}

    # Once dispatched, reconcile reports needs_confirmation even for an unpersisted row.
    row.pop(_DB_PERSISTED_MARKER, None)
    note_model_dispatch(agent)
    assert turn_liveness.reconcile_steer_tickets(agent) == {"adm-staged": "needs_confirmation"}


def test_native_codex_steer_records_ticket_and_never_invites_resend():
    from types import SimpleNamespace

    agent = _Agent()
    agent._interrupt_requested = False
    agent.api_mode = "codex_app_server"
    agent._codex_session = SimpleNamespace(request_steer=lambda _text: True)
    assert agent.redirect("use option D", ticket="adm-native") is True

    # Real watchdog interrupt: accepted native steer appears in the notice, never invites resend,
    # and settlement never requeues it.
    notice = _stall_and_abort_with_real_interrupt(agent)
    assert "You can retry your message." not in notice
    assert "adm-native" in notice
    assert agent.steer_evidence("adm-native") == "needs_confirmation"
    assert agent.withdraw_steer("adm-native") is False


def test_inflight_native_codex_steer_never_invites_resend_when_watchdog_fires_concurrently():
    from types import SimpleNamespace

    entered = threading.Event()
    release = threading.Event()
    outcome: list[bool] = []

    def _blocking_steer(_text: str) -> bool:
        entered.set()
        assert release.wait(timeout=5.0)
        return True

    agent = _Agent()
    agent._interrupt_requested = False
    agent.api_mode = "codex_app_server"
    agent._codex_session = SimpleNamespace(request_steer=_blocking_steer)

    worker = threading.Thread(target=lambda: outcome.append(agent.redirect("in flight", ticket="adm-inflight")))
    worker.start()
    try:
        assert entered.wait(timeout=5.0)
        notice = _stall_and_abort_with_real_interrupt(agent)
        assert "You can retry your message." not in notice
        assert "adm-inflight" in notice
    finally:
        release.set()
        worker.join(timeout=5.0)
    assert outcome == [True]
    assert agent.steer_evidence("adm-inflight") == "needs_confirmation"
    assert agent.withdraw_steer("adm-inflight") is False


def test_rejected_native_codex_steer_rolls_back_ticket():
    from types import SimpleNamespace

    rejected_agent = _Agent()
    rejected_agent._interrupt_requested = False
    rejected_agent.api_mode = "codex_app_server"
    rejected_agent._codex_session = SimpleNamespace(request_steer=lambda _text: False)
    assert rejected_agent.redirect("rejected", ticket="adm-rej") is False
    assert turn_liveness.reconcile_steer_tickets(rejected_agent) == {}


def test_timed_out_native_codex_steer_preserves_unconfirmed_evidence():
    from agent.transports.codex_app_server_session import CodexAppServerSession

    class _TimeoutClient:
        def request(self, _method, _params, timeout=10):
            raise TimeoutError("ack timed out")

    session = CodexAppServerSession.__new__(CodexAppServerSession)
    session._active_turn_lock = threading.Lock()
    session._active_turn_id = "turn-1"
    session._thread_id = "thread-1"
    session._client = _TimeoutClient()
    timeout_agent = _Agent()
    timeout_agent._interrupt_requested = False
    timeout_agent.api_mode = "codex_app_server"
    timeout_agent._codex_session = session
    assert timeout_agent.redirect("timed out", ticket="adm-timeout") is True
    notice = _stall_and_abort_with_real_interrupt(timeout_agent)
    assert "You can retry your message." not in notice
    assert "adm-timeout" in notice
    assert timeout_agent.steer_evidence("adm-timeout") == "needs_confirmation"
    assert timeout_agent.withdraw_steer("adm-timeout") is False


def test_eof_after_flush_on_native_codex_steer_preserves_unconfirmed_evidence():
    """Post-dispatch EOF on CodexAppServerClient.request() sets post_dispatch=True so redirect()
    treats the outcome as ambiguous (needs_confirmation, no fallback replay)."""
    from agent.transports.codex_app_server import CodexAppServerClient
    from agent.transports.codex_app_server_session import CodexAppServerSession

    client = CodexAppServerClient.__new__(CodexAppServerClient)
    client._next_id = 1
    client._pending_lock = threading.Lock()
    client._pending = {}

    def _send_then_eof(obj):
        client._fail_pending_requests("stdout EOF after flush")

    client._send = _send_then_eof
    session = CodexAppServerSession.__new__(CodexAppServerSession)
    session._active_turn_lock = threading.Lock()
    session._active_turn_id = "turn-1"
    session._thread_id = "thread-1"
    session._client = client

    agent = _Agent()
    agent._interrupt_requested = False
    agent.api_mode = "codex_app_server"
    agent._codex_session = session
    assert agent.redirect("eof after flush", ticket="adm-eof") is True
    notice = _stall_and_abort_with_real_interrupt(agent)
    assert "You can retry your message." not in notice
    assert "adm-eof" in notice
    assert agent.steer_evidence("adm-eof") == "needs_confirmation"
    assert agent.withdraw_steer("adm-eof") is False


def test_fallback_model_response_never_confirms_native_codex_steer():
    """If a native Codex steer is ambiguous (timeout) and a fallback provider later responds without
    carrying that correction, note_model_response must keep needs_confirmation, never consumed."""
    from agent.transports.codex_app_server_session import CodexAppServerSession

    class _TimeoutClient:
        def request(self, _method, _params, timeout=10):
            raise TimeoutError("ack timed out")

    session = CodexAppServerSession.__new__(CodexAppServerSession)
    session._active_turn_lock = threading.Lock()
    session._active_turn_id = "turn-1"
    session._thread_id = "thread-1"
    session._client = _TimeoutClient()

    agent = _Agent()
    agent._interrupt_requested = False
    agent.api_mode = "codex_app_server"
    agent._codex_session = session
    assert agent.redirect("native timeout", ticket="adm-fb") is True

    # Simulate fallback provider returning a response without having carried the native steer.
    note_model_response(agent)
    assert agent.steer_evidence("adm-fb") == "needs_confirmation"
    notice = _stall_and_abort_with_real_interrupt(agent)
    assert "Sent to the model but unanswered; do not resend. Check what changed first: adm-fb." in notice
    assert "You can retry your message." not in notice
    assert agent.withdraw_steer("adm-fb") is False


def test_delayed_watchdog_notice_uses_pre_settlement_snapshot():
    """If gateway settlement withdraws tickets before _surface_committed_abort emits the warning,
    the watchdog must still emit the evidence snapshotted right after commit_abort."""
    agent = _Agent()
    agent._interrupt_requested = False
    agent._execution_thread_id = None
    agent._hard_interrupt_requested = threading.Event()
    agent._active_children_lock = threading.Lock()
    agent._active_children = []
    agent.quiet_mode = True

    agent.steer("already sent", ticket="adm-sent")
    assert agent._drain_pending_steer() == "already sent"
    agent.steer("still queued", ticket="adm-queued")

    def _settle_during_deactivate():
        # Simulate owner settlement withdrawing every ticket before _surface_committed_abort runs.
        assert agent.withdraw_steer("adm-sent") is False
        assert agent.withdraw_steer("adm-queued") is True

    agent._touch_activity("stalled request")
    agent._last_activity_ts = time.time() - 3600
    watchdog = turn_liveness.TurnLivenessWatchdog(
        agent, session_id="s-delayed", timeout_s=60, poll_s=1, stop_event=threading.Event(),
        activity_lock=agent._liveness_activity_lock(), is_turn_active=lambda: True,
        commit_abort=lambda _snap, msg: agent.interrupt(
            msg, hard_cancel=True, tool_reason="turn liveness watchdog",
        ),
        deactivate_turn=_settle_during_deactivate,
    )
    watchdog._awake_idle.measure = lambda idle: idle
    assert watchdog._tick() is False
    notice = agent.warnings[-1]
    assert "You can retry your message." not in notice
    assert "adm-sent" in notice and "adm-queued" in notice
