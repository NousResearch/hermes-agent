"""The wake lane's silence guard: prose that announces silence, and the actionable
content that always overrides it.

A webhook route is an autonomous wake lane — nobody is waiting on the reply — so a
turn with nothing to report is told to answer with the silence marker. Models say it
in words instead ("Staying quiet, nothing to report"), and until this guard existed
every one of those announcements was delivered as a message. The rule is mechanical
and asymmetric: an announcement of silence is silence only while the reply carries
nothing a reader must act on.
"""

import pytest

from gateway.response_filters import (
    announces_silence,
    has_actionable_content,
    is_wake_silence_response,
    reports_an_event,
    strip_silence_markers,
    wake_lane_delivery,
)

# Prose that announces silence and carries nothing actionable: never delivered.
_PROSE_SILENCE = (
    "Staying quiet, nothing to report.",
    "Staying quiet - the ticket is unchanged.",
    "Nothing new to report this tick.",
    "Nothing new since the last tick; staying silent.",
    "No new events overnight, I will stay silent.",
    "All quiet on the inbound queue.",
    "Nothing further to add — keeping quiet.",
    "nothing new to tell you",
    "Nothing changed, remaining silent for now.",
)

# Real reports and asks: always delivered, whatever else they say.
_ACTIONABLE = (
    "Verified the deploy. Approve ap_1a2b3c4d to proceed.",
    "Please approve ap_9f8e7d6c before noon.",
    "Nothing new, but I need your decision on tonight's migration.",
    "Staying quiet, but acme needs you to rotate their key.",
    "Nothing new on the ticket — the sync failed on staging, though.",
    "Nothing new; the job is blocked on the missing credential.",
    "All quiet, but which option do you want for the retry window?",
    "Nothing new to report. Let me know if you want the digest anyway.",
    "Quiet tick, but your call on whether the lane stays subscribed.",
)


@pytest.mark.parametrize("reply", _PROSE_SILENCE)
def test_prose_announcing_silence_is_silence(reply):
    """The regression: no marker, only prose saying there is nothing to report."""
    assert announces_silence(reply)
    assert is_wake_silence_response(reply)
    assert wake_lane_delivery(reply) is None


@pytest.mark.parametrize("reply", _ACTIONABLE)
def test_actionable_content_overrides_any_announcement_of_silence(reply):
    """Never suppress anything actionable: an override, not a race between two matchers."""
    assert has_actionable_content(reply)
    assert not is_wake_silence_response(reply)
    assert wake_lane_delivery(reply) == reply


def test_approval_id_alone_is_actionable():
    """An ``ap_`` id's only use is to be pasted back, so it always delivers."""
    assert has_actionable_content("ap_1a2b3c4d")
    assert has_actionable_content("Approve ap_1a2b3c4d")


def test_question_to_the_reader_is_actionable():
    assert has_actionable_content("Nothing new. Shall we retry?")
    assert has_actionable_content("Nothing new — your call.")
    assert not has_actionable_content("Nothing new to report.")


def test_negated_status_is_not_an_actionable_status():
    """"No failures" is the absence of the bad status, not a report of it."""
    assert not has_actionable_content("All quiet, no failures today.")
    assert not has_actionable_content("Nothing new and not blocked.")
    assert has_actionable_content("The sync failed on staging.")
    assert has_actionable_content("Nothing new; the job is blocked.")


def test_a_reported_number_keeps_the_reply_delivered():
    """A count is a fact the subscription exists for, so prose silence never eats one."""
    assert not is_wake_silence_response("3 deals filtered, nothing new to report.")
    assert wake_lane_delivery("3 deals filtered, nothing new to report.") == (
        "3 deals filtered, nothing new to report."
    )


@pytest.mark.parametrize(
    "reply",
    (
        "No new events; the nightly backup completed cleanly.",
        "Staying quiet, though the migration finished an hour ago.",
        "Nothing new to report; I merged the PR and closed the ticket.",
        "All quiet, but the parser logged an error overnight.",
    ),
)
def test_prose_that_also_reports_an_event_is_delivered(reply):
    """A sentence announcing silence is weak evidence; it yields to something happening.

    Without this, "nothing new, but I merged the PR" would vanish.
    """
    assert reports_an_event(reply)
    assert wake_lane_delivery(reply) == reply


def test_a_negated_event_word_reports_nothing():
    """"no errors found" is the absence of an event, not a report of one."""
    assert not reports_an_event("All quiet, no errors found.")
    assert reports_an_event("All quiet, but one error was logged.")


def test_an_explicit_marker_is_graded_stronger_than_prose():
    """A marker is the agent declaring the turn silent, so only action overrides it.

    The marker-plus-explanation shape is the one that has been suppressed since the
    webhook lane gained a matcher; prose that merely narrates the same thing must not
    suddenly resurrect it just because the explanation mentions an event.
    """
    marked = "[SILENT]\nThe nightly backup completed cleanly, nothing else to report."
    assert is_wake_silence_response(marked)
    assert wake_lane_delivery(marked) is None

    unmarked = "The nightly backup completed cleanly, nothing else to report."
    assert wake_lane_delivery(unmarked) == unmarked


def test_a_report_with_no_actionable_signal_is_still_delivered():
    """Silence intent must be STATED; "no action needed" is the opposite of an announcement."""
    assert wake_lane_delivery("Deploy completed, no action needed.") == (
        "Deploy completed, no action needed."
    )


def test_marker_before_prose_that_announces_silence_is_not_delivered():
    """The historical shape: the marker, then the model explaining why it stayed quiet."""
    reply = (
        "[SILENT]\n\nThe new inbound was the same email quoted back a second time, on a "
        "ticket we already answered. Nothing new to reply to, so I closed it; it reopens "
        "by itself if they write back."
    )
    assert wake_lane_delivery(reply) is None


def test_marker_with_actionable_reply_is_delivered_and_the_marker_stripped():
    """The marker is a control token for the lane, never for the reader."""
    reply = "[SILENT]\nPlease approve ap_1a2b3c4d before noon."
    assert wake_lane_delivery(reply) == "Please approve ap_1a2b3c4d before noon."


def test_a_trailing_marker_on_a_real_sentence_is_stripped():
    reply = "Verified the deploy. Approve ap_1a2b3c4d to proceed. [SILENT]"
    delivered = wake_lane_delivery(reply)
    assert "ap_1a2b3c4d" in delivered
    assert "SILENT" not in delivered.upper()


def test_a_marker_inside_a_sentence_stays_prose():
    """The sentence is the reader's; cutting a marker out of its middle edits it."""
    reply = "Expected [SILENT] but found an error"
    assert wake_lane_delivery(reply) == reply
    assert strip_silence_markers(reply) == reply


def test_ordinary_replies_pass_through_untouched():
    for reply in ("Deploy finished at 14:02.", "Two tickets closed, one reopened.", ""):
        assert wake_lane_delivery(reply) == reply


def test_non_string_content_is_returned_unchanged():
    marker = object()
    assert wake_lane_delivery(marker) is marker
    assert wake_lane_delivery(None) is None
