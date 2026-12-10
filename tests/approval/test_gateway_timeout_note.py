"""The timeout note.

A gateway approval that nobody answers is a real outcome, and until now it was
invisible: the card was withdrawn, the agent reported a refusal, and a later
``/approve`` said there was nothing to approve. That reads as the user's mistake
when in fact the window had closed. These tests pin the note that fixes it.
"""

import threading
import time

from approval import gateway_wait


def test_timeout_is_recorded_with_its_window():
    gateway_wait._last_timeout.clear()
    event = threading.Event()
    state = gateway_wait._poll_event(event, "sess-note", interrupt_log="test", timeout_s=0)
    assert state == "timeout"
    info = gateway_wait.last_timeout_info("sess-note")
    assert info is not None
    assert info["timeout_s"] == 0
    assert info["seconds_ago"] >= 0


def test_answered_approval_clears_the_note():
    gateway_wait._last_timeout.clear()
    gateway_wait._last_timeout["sess-ans"] = (time.monotonic(), 60)
    event = threading.Event()
    event.set()
    assert gateway_wait._poll_event(event, "sess-ans", interrupt_log="test", timeout_s=60) == "set"
    assert gateway_wait.last_timeout_info("sess-ans") is None


def test_old_note_is_forgotten():
    gateway_wait._last_timeout["sess-old"] = (time.monotonic() - 4000, 60)
    assert gateway_wait.last_timeout_info("sess-old") is None


def test_unknown_session_has_no_note():
    assert gateway_wait.last_timeout_info("never-seen") is None
