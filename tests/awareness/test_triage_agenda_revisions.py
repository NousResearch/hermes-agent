"""The "about you" calendar (triage and the wake) shows each event once, at its latest revision: a
move queued after the daily rebuild replaces the rebuild's old time, a cancellation removes it, and
older revisions still in the queue never show beside the newest. Agendas saved before events carried
their id still read as they did."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from awareness import queue
from awareness.queue import Change
from awareness.triage import _agenda

NOW = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
TEN, TWO, FOUR = (NOW + timedelta(hours=1)), (NOW + timedelta(hours=5)), (NOW + timedelta(hours=7))


def _rebuild_agenda(*events: dict) -> None:
    """The daily rebuild's agenda, through the rebuild's own calendar collector and serialization."""
    from awareness.people_signals import Collected, _calendar

    out = Collected()
    _calendar(lambda tool, args: {"items": list(events)}, NOW, out)
    queue.write_state(queue.STATE_AGENDA, json.dumps(sorted(out.agenda, key=lambda e: e["start"])[:30]))


def _event(event_id: str, start: datetime, updated: str, title: str = "Design review", **extra) -> dict:
    return {"id": event_id, "start": {"dateTime": start.isoformat()}, "updated": updated, "summary": title, **extra}


def _queue(event_id: str, start: datetime, updated: str, title: str = "Design review", status: str = "confirmed"):
    queue.commit_tick("googlecalendar", [Change(app="googlecalendar", item_id=f"{event_id}:{updated}", kind="event",
                                                summary={"title": title, "start": start.isoformat(),
                                                         "status": status})], None)


def test_a_move_after_the_rebuild_replaces_the_old_time():
    _rebuild_agenda(_event("evt1", TEN, "2026-12-06T08:00:00.000Z"))
    _queue("evt1", TWO, "2026-12-07T08:30:00.000Z")
    assert _agenda(NOW) == {"today": ["14:00 Design review"]}


def test_a_cancellation_after_the_rebuild_removes_the_event():
    _rebuild_agenda(_event("evt1", TEN, "2026-12-06T08:00:00.000Z"),
                    _event("evt2", FOUR, "2026-12-06T08:00:00.000Z", "Lunch"))
    _queue("evt1", TEN, "2026-12-07T08:30:00.000Z", status="cancelled")
    assert _agenda(NOW) == {"today": ["16:00 Lunch"]}


def test_older_queued_revisions_never_show_beside_the_newest():
    _queue("evt1", TEN, "2026-12-07T07:00:00.000Z")
    _queue("evt1", TWO, "2026-12-07T07:30:00.000Z")
    _queue("evt1", FOUR, "2026-12-07T08:00:00.000Z")
    _queue("evt2", TEN, "2026-12-07T07:00:00.000Z", "Standup")
    _queue("evt2", TEN, "2026-12-07T08:00:00.000Z", "Standup", status="cancelled")
    assert _agenda(NOW) == {"today": ["16:00 Design review"]}


def test_a_rebuild_newer_than_the_queued_revision_keeps_its_own_time():
    _queue("evt1", TWO, "2026-12-07T07:00:00.000Z")
    _rebuild_agenda(_event("evt1", FOUR, "2026-12-07T08:00:00.000Z"))
    assert _agenda(NOW) == {"today": ["16:00 Design review"]}


def test_an_agenda_saved_without_ids_reads_as_before():
    queue.write_state(queue.STATE_AGENDA, json.dumps([{"start": TEN.isoformat(), "title": "Design review"}]))
    _queue("evt9", TWO, "2026-12-07T08:30:00.000Z", "Other")
    assert _agenda(NOW) == {"today": ["10:00 Design review", "14:00 Other"]}
