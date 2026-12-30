"""Subagent failure lines gloss the classified `failure_reason` instead of echoing the child's raw
exception, and always name the next step (/agents). Contract tests, not snapshots.
"""

import pytest

from agent.subagents.progress import (
    describe_subagent_failure, format_subagent_complete_failure, format_subagent_failure_line,
)
from agent.subagents.steer_notice import missed_steer_note, with_missed_steer_note


def test_classified_reason_replaces_raw_exception_text():
    line = format_subagent_failure_line(
        "research pricing", "failed", error="Error code: 429 - {'error': 'rate limited'}",
        duration_seconds=12, failure_reason="rate_limit")
    assert "rate-limited" in line
    assert "Error code" not in line and "429" not in line
    assert "/agents" in line


def test_unclassified_failure_keeps_the_cleaned_error_as_cause():
    assert describe_subagent_failure(None, "Traceback...\nKeyError: 'x'") == "KeyError: 'x'"
    line = format_subagent_failure_line("g", "failed", error="KeyError: 'x'")
    assert "KeyError: 'x'" in line and "/agents" in line


def test_timeout_line_names_outcome_and_the_timeout_setting_without_duplicating_duration():
    raw = "Subagent timed out after 600s with 4 API call(s) completed — likely stuck on a slow API call."
    line = format_subagent_failure_line("scan the repo", "timeout", error=raw, duration_seconds=600)
    assert "delegation.child_timeout_seconds" in line
    assert line.count("600") == 0 and "10 min" in line
    assert "API call" not in line


STEER = "use metric units"


@pytest.mark.parametrize("event", [
    # finish_failed with no summary: the event's summary is the note alone, the real error is the preview.
    {"status": "failed", "summary": with_missed_steer_note("", STEER), "missed_steer": STEER},
    # emit_complete: summary/preview carry the clipped text followed by the note.
    {"status": "failed", "summary": with_missed_steer_note("KeyError: 'x'\ntrace", STEER), "missed_steer": STEER},
    {"status": "error", "summary": with_missed_steer_note("raw", STEER), "missed_steer": STEER,
     "failure_reason": "rate_limit"},
    {"status": "timeout", "summary": with_missed_steer_note("Timed out after 600s", STEER), "missed_steer": STEER,
     "duration_seconds": 600},
], ids=["note-only-summary", "multiline-error", "glossed", "timeout"])
def test_failure_line_names_the_typed_missed_steer_once_after_the_real_reason(event):
    """The CLI tree echo and the gateway notice render one line from a failed ``subagent.complete``: the steer
    comes from the typed field (owner wording), never displaces the error, and is not dropped by the gloss or
    the one-line error clip."""
    preview = with_missed_steer_note("KeyError: 'x'", STEER)
    line = format_subagent_complete_failure("research pricing", preview, event)
    assert line.count("steer did not land") == 1 and line.endswith(missed_steer_note(STEER))
    if event["status"] == "failed":
        assert ": KeyError: 'x'. Details: /agents" in line
    if event.get("failure_reason"):
        assert "rate-limited" in line and "raw" not in line


def test_failure_line_without_a_missed_steer_is_unchanged():
    event = {"status": "failed", "summary": "KeyError: 'x'", "duration_seconds": 12}
    assert format_subagent_complete_failure("g", "ignored", event) == format_subagent_failure_line(
        "g", "failed", error="KeyError: 'x'", duration_seconds=12)
