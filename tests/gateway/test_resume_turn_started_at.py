"""A resume reports when the live turn started, so a client never falls back to a dead turn's stamp.

The client renders a live session clock from ``turnStartedAt``. When a resume could not vouch for
the current turn's start, the client fell back to the PREVIOUS turn's stamp — which belongs to a
turn that already ended — so a resumed session showed a clock counting from hours ago ("4:00:42"
on a turn that was minutes old). The owner knows when the current turn began: it stamps a marker at
turn start, persists it, and restores it on startup. Reporting it lets every client prefer the
truth over its own stale fallback, without needing a client update.
"""
from datetime import datetime, timezone

from gateway.session_controls import _live_turn_started_at
from tui_gateway.contracts.canonical_sessions import CanonicalSnapshot


class _Entry:
    def __init__(self, started):
        self.active_turn_started_at = started


def test_live_turn_started_at_reports_the_markers_epoch_seconds():
    started = datetime(2026, 12, 18, 18, 47, 0, 903406, tzinfo=timezone.utc)

    assert _live_turn_started_at(_Entry(started)) == int(started.timestamp())


def test_live_turn_started_at_is_none_without_a_marker():
    assert _live_turn_started_at(_Entry(None)) is None


def test_live_turn_started_at_tolerates_an_entry_without_the_marker():
    assert _live_turn_started_at(object()) is None


def test_the_resume_contract_carries_the_turn_start():
    # The resume payload is validated with extra='forbid', so the field has to
    # be part of the contract or every resume fails validation.
    fields = CanonicalSnapshot.model_fields

    assert 'turn_started_at' in fields
    assert fields['turn_started_at'].annotation == (int | None)
