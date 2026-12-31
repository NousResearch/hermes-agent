"""A cron fire-claim loss is a system abort, not a user stop (#84207).

``_run_agent_with_watchdog`` aborts the turn when the one-shot run's fire claim is lost —
another actor took ownership. It interrupts the agent WITH A MESSAGE, so without an explicit
``tool_reason`` the producer is booked as ``_REASON_NEW_MESSAGE`` and the turn's exit reason
says ``interrupted_by_user``: the user never asked for the turn to stop.

The neighbouring watchdog abort in the same module already names its producer
(``tool_reason="cron inactivity watchdog"``); this pins the claim-loss abort doing the same.
"""

from __future__ import annotations

import pytest

from agent.interrupt_control import interrupt_issuer
from cron.cancellation import (SOURCE_CLAIM_LOST, SOURCE_OPERATOR, SOURCE_TRANSPORT, CancelRequest,
                               _CombinedCancelEvent, _SourcedCancelEvent, cancel_source)
from cron.scheduler import _FireOwnership, _run_agent_with_watchdog


class _Agent:
    """Records the interrupt the watchdog delivers.

    ``interrupt`` mirrors the real signature — ``tool_reason`` is keyword-only there, so the
    double must not widen it: a positional producer would pass this test and raise in the field.
    """

    def __init__(self) -> None:
        self.interrupt_message = None
        self._tool_interrupt_reason = None
        self._interrupt_requested = False

    def interrupt(self, message=None, *, tool_reason=None):
        self.interrupt_message = message
        self._interrupt_requested = True
        self._tool_interrupt_reason = tool_reason
        return True

    def run_conversation(self, prompt, task_id=None):
        return {"final_response": "", "response_len": 0}

    def get_activity_summary(self):
        return {"seconds_since_activity": 0.0}


def _oneshot_job() -> dict:
    return {
        "schedule": {"kind": "once"},
        "run_claim": {"by": "owner-1"},
        "execution_id": "exec-1",
    }


def _abort_with(cancel_event) -> _Agent:
    agent = _Agent()
    with pytest.raises(RuntimeError, match="was stopped"):
        _run_agent_with_watchdog(
            agent, "do the thing", _oneshot_job(), "job-1", "nightly", "task-1", cancel_event,
        )
    assert agent._interrupt_requested, "the abort must interrupt the agent"
    return agent


def test_fire_claim_loss_names_the_claim_loss_as_the_issuer():
    """The abort must attribute itself, so the turn does not read as ``interrupted_by_user``."""
    import threading

    cancel_event = threading.Event()
    cancel_event.set()  # the claim was taken over: the watchdog must abort the turn

    agent = _abort_with(cancel_event)

    assert "fire claim ownership was lost" in (agent.interrupt_message or "")
    # The producer is named, so the exit reason is not ``interrupted_by_user``. The recorded
    # ``tool_reason`` is the spaced slug; ``interrupt_issuer`` returns its underscore form.
    assert agent._tool_interrupt_reason == "cron fire claim lost"
    assert interrupt_issuer(agent) == "cron_fire_claim_lost"


def test_cancel_source_distinguishes_the_three_sources_by_identity():
    """Operator, claim-loss and transport are told apart by SOURCE, never by display text.

    The operator's ``--reason`` is arbitrary text: a note that merely mentions the fire claim
    must not book as a claim loss, and the default wording must not decide attribution.
    """
    import threading
    from unittest.mock import patch

    # Operator cancel: the marker carries free text, whatever it says.
    with patch("cron.cancellation.cancel_requested", return_value=True), \
            patch.object(CancelRequest, "reason", new_callable=lambda: property(
                lambda self: "note: the fire claim looked stuck")):
        operator = CancelRequest("exec-1")
        assert cancel_source(_CombinedCancelEvent(operator)) == SOURCE_OPERATOR
        agent = _abort_with(_CombinedCancelEvent(operator))
        assert agent.interrupt_message == "Cron run stopped: note: the fire claim looked stuck"
        assert agent._tool_interrupt_reason == "cron operator cancelled"
        assert interrupt_issuer(agent) == "cron_operator_cancelled"

    # Transport cancel: a plain event set from outside the run (gateway shutdown, parent exit),
    # tagged by role exactly as _FireOwnership tags it before the watchdog sees it.
    transport = threading.Event()
    transport.set()
    tagged_transport = _CombinedCancelEvent(_SourcedCancelEvent(transport, SOURCE_TRANSPORT))
    assert cancel_source(tagged_transport) == SOURCE_TRANSPORT
    agent = _abort_with(tagged_transport)
    assert agent._tool_interrupt_reason == "cron transport cancelled"
    assert interrupt_issuer(agent) == "cron_transport_cancelled"

    # The gateway session-cron shape: operator marker + transport in one combined event.
    # Marker absent -> transport; both fired -> the operator marker wins (as in bookkeeping).
    with patch("cron.cancellation.cancel_requested", return_value=False):
        session_shape = _CombinedCancelEvent(
            CancelRequest("exec-1"), _SourcedCancelEvent(transport, SOURCE_TRANSPORT))
        assert cancel_source(session_shape) == SOURCE_TRANSPORT
    with patch("cron.cancellation.cancel_requested", return_value=True), \
            patch.object(CancelRequest, "reason", new_callable=lambda: property(
                lambda self: "stop it")):
        both = _CombinedCancelEvent(CancelRequest("exec-1"), _SourcedCancelEvent(transport, SOURCE_TRANSPORT))
        assert cancel_source(both) == SOURCE_OPERATOR

    # Claim loss: the heartbeat's own event, set here, tagged through the real owner fence.
    claim_lost = threading.Event()
    claim_lost.set()
    combined = _FireOwnership({"id": "job-1"}, claim_lost=claim_lost).cancel_event
    assert cancel_source(combined) == SOURCE_CLAIM_LOST
    assert cancel_source(threading.Event()) is None
