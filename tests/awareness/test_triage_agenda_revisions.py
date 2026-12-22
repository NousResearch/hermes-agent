"""The "about you" calendar (triage and the wake) shows each event once, at its latest revision: a
move queued after the daily rebuild replaces the rebuild's old time, a cancellation removes it, and
older revisions still in the queue never show beside the newest. An event id is scoped to its
calendar: events are matched by account and id together, so the same id on another account is another
event. Agendas saved before events carried their identity still read as they did."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from awareness import queue
from awareness.queue import Change
from awareness.triage import _agenda

NOW = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
TEN, TWO, FOUR = (NOW + timedelta(hours=1)), (NOW + timedelta(hours=5)), (NOW + timedelta(hours=7))


CAL, WORK = "googlecalendar", "googlecalendar@conn_work"


def _rebuild_agenda(monkeypatch, *events: dict, by_account: dict | None = None, fail_after: set | None = None) -> None:
    """The daily rebuild's agenda, through the rebuild's own collect() over watched accounts and its
    serialization. ``fail_after``: accounts whose read raises after listing its events (a partial read)."""
    from awareness import people_signals, pull
    from awareness.consent import WatchAccount

    listed = by_account if by_account is not None else {CAL: list(events)}

    def account_reader(account, *_watch, **_live):
        def read(tool, args):
            partial = account.key in (fail_after or set())
            if partial and args.get("pageToken"):
                raise RuntimeError("the account went away mid-read")
            return {"items": listed[account.key], **({"nextPageToken": "p2"} if partial else {})}
        return "googlecalendar", read

    monkeypatch.setattr(pull, "account_reader", account_reader)
    monkeypatch.setattr(people_signals, "interactive_times", lambda store, since: [])
    out, _failed = people_signals.collect(None, NOW, [WatchAccount.parse(key) for key in listed])
    queue.write_state(queue.STATE_AGENDA, json.dumps(sorted(out.agenda, key=lambda e: e["start"])[:30]))


def _event(event_id: str, start: datetime, updated: str, title: str = "Design review", **extra) -> dict:
    return {"id": event_id, "start": {"dateTime": start.isoformat()}, "updated": updated, "summary": title, **extra}


def _queue(event_id: str, start: datetime, updated: str, title: str = "Design review", status: str = "confirmed",
           account: str = CAL):
    queue.commit_tick(account, [Change(app="googlecalendar", item_id=f"{event_id}:{updated}", kind="event",
                                                summary={"title": title, "start": start.isoformat(),
                                                         "status": status})], None)


def test_a_move_after_the_rebuild_replaces_the_old_time(monkeypatch):
    _rebuild_agenda(monkeypatch, _event("evt1", TEN, "2026-12-06T08:00:00.000Z"))
    _queue("evt1", TWO, "2026-12-07T08:30:00.000Z")
    assert _agenda(NOW) == {"today": ["14:00 Design review"]}


def test_a_cancellation_after_the_rebuild_removes_the_event(monkeypatch):
    _rebuild_agenda(monkeypatch, _event("evt1", TEN, "2026-12-06T08:00:00.000Z"),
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


def test_a_rebuild_newer_than_the_queued_revision_keeps_its_own_time(monkeypatch):
    _queue("evt1", TWO, "2026-12-07T07:00:00.000Z")
    _rebuild_agenda(monkeypatch, _event("evt1", FOUR, "2026-12-07T08:00:00.000Z"))
    assert _agenda(NOW) == {"today": ["16:00 Design review"]}


def test_an_agenda_saved_without_ids_reads_as_before():
    queue.write_state(queue.STATE_AGENDA, json.dumps([{"start": TEN.isoformat(), "title": "Design review"}]))
    _queue("evt9", TWO, "2026-12-07T08:30:00.000Z", "Other")
    assert _agenda(NOW) == {"today": ["10:00 Design review", "14:00 Other"]}


def test_the_same_event_id_on_two_accounts_is_two_events(monkeypatch):
    """Cancelled on one calendar, still on the other: only the cancelled account's copy goes."""
    _rebuild_agenda(monkeypatch, by_account={
        CAL: [_event("evt1", TEN, "2026-12-06T08:00:00.000Z", "Board sync")],
        WORK: [_event("evt1", TWO, "2026-12-06T08:00:00.000Z", "Board sync (work)")]})
    _queue("evt1", TEN, "2026-12-07T08:30:00.000Z", "Board sync", status="cancelled")
    assert _agenda(NOW) == {"today": ["14:00 Board sync (work)"]}


def test_duplicate_stored_revisions_show_only_the_newest_and_never_come_back(monkeypatch):
    """Two accounts sharing an id, one cancelled after the rebuild; the other's agenda listed the event
    at two revisions (a page boundary or two reads): only its newest stays."""
    _rebuild_agenda(monkeypatch, by_account={
        CAL: [_event("evt1", TEN, "2026-12-06T08:00:00.000Z"), _event("evt1", FOUR, "2026-12-06T09:00:00.000Z")],
        WORK: [_event("evt1", TWO, "2026-12-06T07:00:00.000Z"), _event("evt1", TEN, "2026-12-06T06:00:00.000Z")]})
    _queue("evt1", FOUR, "2026-12-07T08:30:00.000Z", status="cancelled", account=CAL)
    assert _agenda(NOW) == {"today": ["14:00 Design review"]}


def test_a_partial_read_keeps_the_account_on_what_it_listed(monkeypatch):
    _rebuild_agenda(monkeypatch, by_account={CAL: [_event("evt1", TEN, "2026-12-06T08:00:00.000Z")],
                                             WORK: [_event("evt1", TWO, "2026-12-06T08:00:00.000Z")]},
                    fail_after={WORK})
    stored = json.loads(queue.read_state(queue.STATE_AGENDA)[0])
    assert {(e["account"], e["id"]) for e in stored} == {(CAL, "evt1"), (WORK, "evt1")}
    _queue("evt1", TWO, "2026-12-07T08:30:00.000Z", status="cancelled", account=WORK)
    assert _agenda(NOW) == {"today": ["10:00 Design review"]}


def test_an_agenda_saved_with_ids_but_no_account_still_dedups_its_own_revisions():
    """The shape the previous build saved: id and revision, no account."""
    queue.write_state(queue.STATE_AGENDA, json.dumps([
        {"start": TEN.isoformat(), "title": "Design review", "id": "evt1", "updated": "2026-12-06T08:00:00.000Z"},
        {"start": TWO.isoformat(), "title": "Design review", "id": "evt1", "updated": "2026-12-06T09:00:00.000Z"},
        {"start": TWO.isoformat(), "title": "Design review"}]))
    assert _agenda(NOW) == {"today": ["14:00 Design review"]}


def test_a_rekeyed_account_keeps_its_agenda_entries_matchable(monkeypatch):
    """The account moves to its connection-id key: its stored entries move with its queue rows, so a
    cancellation queued under the new key removes the rebuild's entry; another calendar's entry with
    the same id, and entries without an account, stay as they were."""
    moved = "googlecalendar@conn_home"
    _rebuild_agenda(monkeypatch, by_account={
        CAL: [_event("evt1", TEN, "2026-12-06T08:00:00.000Z")],
        WORK: [_event("evt1", TWO, "2026-12-06T08:00:00.000Z", "Board sync (work)")]})
    stored = json.loads(queue.read_state(queue.STATE_AGENDA)[0])
    legacy = {"start": FOUR.isoformat(), "title": "Legacy"}
    queue.write_state(queue.STATE_AGENDA, json.dumps([*stored, legacy, "not an entry"]))
    queue.rekey_account(CAL, moved)
    after = json.loads(queue.read_state(queue.STATE_AGENDA)[0])
    assert after[-2:] == [legacy, "not an entry"]
    assert [e for e in after[:-2] if e["account"] == WORK] == [e for e in stored if e["account"] == WORK]
    assert {e["account"] for e in after[:-2]} == {moved, WORK}
    _queue("evt1", TEN, "2026-12-07T08:30:00.000Z", status="cancelled", account=moved)
    assert _agenda(NOW) == {"today": ["14:00 Board sync (work)", "16:00 Legacy"]}


def test_a_rekey_leaves_a_malformed_agenda_alone():
    for raw in ("not json", json.dumps({"not": "a list"})):
        queue.write_state(queue.STATE_AGENDA, raw)
        queue.rekey_account(CAL, "googlecalendar@conn_home")
        assert queue.read_state(queue.STATE_AGENDA)[0] == raw
