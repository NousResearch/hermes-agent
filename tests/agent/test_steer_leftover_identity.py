"""Ticket-identity regression for leftover handback when refreshing #128052.

Froraut's tail-only placement mechanism avoids inserting into persisted history.
This test-only offer protects the newer ticket contract at the separate handback
seam; it is not a port of that PR or a gateway end-to-end reproduction.
"""

import threading

from agent.interrupt_control import (
    InterruptControlMixin, last_drained_steer_identity, pending_steer_identity_fields,
)


class _Control(InterruptControlMixin):
    def __init__(self):
        self._pending_steer = None
        self._pending_steer_lock = threading.Lock()


def test_leftover_handback_keeps_identical_text_tickets_independently_withdrawable():
    control = _Control()
    assert control.steer("same note", ticket="first") is True
    assert control.steer("same note") is True
    assert control.steer("same note", ticket="second") is True

    assert control._drain_leftover_steer() == "same note"
    assert control._drain_leftover_steer() is None
    assert control.withdraw_steer("first") is True
    assert control.withdraw_steer("first") is False
    assert control.withdraw_steer("second") is True
    assert control._drain_pending_steer() is None


def test_leftover_handback_does_not_resurrect_consumed_same_text_ticket():
    control = _Control()
    assert control.steer("same note", ticket="consumed") is True
    assert control._drain_pending_steer() == "same note"
    assert control.steer("same note") is True
    assert control.steer("same note", ticket="unread") is True

    assert control._drain_leftover_steer() == "same note"
    assert control.withdraw_steer("consumed") is False
    assert control.withdraw_steer("unread") is True
    assert control._drain_pending_steer() is None


def test_drained_leftover_identity_fields_require_a_complete_pair():
    control = _Control()
    control.steer("identified", steer_id="steer-42", session_id="session-a")
    assert control._drain_leftover_steer() == "identified"
    assert last_drained_steer_identity(control, "identified") == ("session-a", "steer-42")
    assert pending_steer_identity_fields(control, "identified") == {
        "pending_steer_session_id": "session-a",
        "pending_steer_id": "steer-42",
    }

    control.steer("unidentified")
    assert control._drain_leftover_steer() == "unidentified"
    assert last_drained_steer_identity(control, "unidentified") is None
    assert pending_steer_identity_fields(control, "unidentified") == {}
