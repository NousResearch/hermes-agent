"""Behaviour contracts for the people who matter: with no configuration, a person the user mails and
answers quickly may break quiet hours while a stranger waits; identity stays the verified sender id
(a forged From never counts); reactions to wakes move the score; the two one-tap replies a wake
offers are recorded from the user's own turn; the derived set is readable for status."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from awareness import pull, queue
from awareness.consent import WatchAccount, set_watching
from awareness.queue import Change, ChangeState, Held, StateChange, Verdict, commit_tick
from tools.connectors.read_request import ReadRequest


def _night() -> datetime:
    """02:30 UTC (inside the learned 23:00-07:00) at least 12 hours from now, so every tick time used
    here comes after the real clock that stamps an item's triage."""
    night = datetime.now(UTC).replace(hour=2, minute=30, second=0, microsecond=0)
    while night < datetime.now(UTC) + timedelta(hours=12):
        night += timedelta(days=1)
    return night


NIGHT = _night()
ME = "Me <me@home.example>"
DANA = "Dana Lee <dana@acme.example>"


def _iso(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")


class Accounts:
    """The watched accounts as the connector read path returns them; counts each read."""

    def __init__(self, now: datetime) -> None:
        self.reads: list[str] = []
        self.sent: list[dict] = []
        self.inbox: list[dict] = []
        self.events: list[dict] = []
        self.slack: list[dict] = []
        # The user answers Dana within 20 minutes, from 07:00 to 22:00, over the last weeks.
        for day in range(1, 25):
            for hour in (7, 10, 13, 16, 19, 22):
                received = (now - timedelta(days=day)).replace(hour=hour, minute=0)
                thread = f"t{day}-{hour}"
                self.inbox.append({"messageId": f"i{thread}", "threadId": thread, "sender": DANA,
                                   "messageTimestamp": _iso(received), "labelIds": ["INBOX"]})
                self.sent.append({"messageId": f"s{thread}", "threadId": thread, "sender": ME, "to": DANA,
                                  "messageTimestamp": _iso(received + timedelta(minutes=20)), "labelIds": ["SENT"]})
        # One mail, two months ago, to someone the user never heard back from.
        self.sent.append({"messageId": "old", "threadId": "old", "sender": ME, "to": "Sam <sam@vendor.example>",
                          "messageTimestamp": _iso(now - timedelta(days=60)), "labelIds": ["SENT"]})

    def __call__(self, request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        self.reads.append(request.tool)
        args = request.arguments
        if request.tool == "GMAIL_FETCH_EMAILS":
            return {"response": {"data": {"messages": self.sent if args["label_ids"] == ["SENT"] else self.inbox}}}
        if request.tool == "GOOGLECALENDAR_EVENTS_LIST":
            return {"response": {"data": {"items": self.events}}}
        if request.tool == "SLACK_SEARCH_MESSAGES":
            return {"response": {"data": {"messages": {"matches": self.slack, "paging": {"page": 1, "pages": 1}}}}}
        raise AssertionError(request.tool)


@pytest.fixture
def accounts(monkeypatch, watch):
    world = Accounts(NIGHT)
    monkeypatch.setattr(pull, "connector_read", world)
    for app in ("gmail", "googlecalendar", "slack"):
        watch(f"{app}@c_{app}")  # one account each, its connection listed active, its watcher running
    return world


@pytest.fixture
def woken(monkeypatch):
    batches: list[list[str]] = []

    def fake_wake(store, session_id, items):
        batches.append([i.item_id for i in items])
        return SimpleNamespace(reply="Dana needs you.", silent=False, cost_usd=0.0, proposals=(), session_id=session_id, headline="")

    monkeypatch.setattr("awareness.wake.run_wake", fake_wake)
    return batches


def _flagged(item_id: str, sender: str, **extra: str) -> None:
    """A mail triage already called needs_now, waiting for its wake."""
    commit_tick("gmail", [Change(app="gmail", item_id=item_id, kind="email",
                                 summary={"from": sender, "subject": "Need your OK tonight", **extra})], None)
    queue.set_states([StateChange("gmail", item_id, ChangeState.wake, Verdict.needs_now, "waiting on you")],
                     triaged=True)


def _tick(now: datetime) -> str:
    from awareness.pipeline import run_awareness_tick

    return run_awareness_tick(now=now)


def _awareness_transcript() -> str:
    from awareness.session import open_store, session_tip

    store = open_store()
    try:
        return "\n".join(str(m.as_openai_message().get("content") or "")
                         for m in store.messages.read_conversation(session_tip(store)))
    finally:
        store.close()


def _awareness_roles() -> list:
    from awareness.session import open_store, session_tip

    store = open_store()
    try:
        return [m.role for m in store.messages.read_conversation(session_tip(store))]
    finally:
        store.close()


def _cli(**extra) -> SimpleNamespace:
    return SimpleNamespace(**{"platform": "cli", "session_id": "s1", "_delegate_depth": 0, **extra})


def test_with_no_config_dana_breaks_learned_quiet_hours_and_a_stranger_waits(accounts, woken):
    _flagged("dana", DANA, dmarc_pass="acme.example")
    _flagged("stranger", "Pat <pat@unknown.example>", dmarc_pass="unknown.example")
    _flagged("forged", DANA)  # Dana's address, but the receiving server vouched for nothing
    _tick(NIGHT + timedelta(minutes=11))
    assert woken == [["dana"]]
    waiting = {row.item_id for row in queue.list_in_states(ChangeState.wake)}
    assert waiting == {"stranger", "forged"}
    from awareness.settings import QuietSource, awareness_settings

    settings = awareness_settings()
    assert (f"{settings.quiet_start:%H:%M}", f"{settings.quiet_end:%H:%M}") == ("23:00", "07:00")
    assert settings.quiet_source is QuietSource.activity


def test_the_score_comes_from_the_accounts_and_reads_as_a_reason(accounts):
    from awareness import people

    from awareness.people_signals import refresh
    from awareness.session import open_store
    from awareness.status import status_report

    accounts.events = [
        {"id": "e1", "recurringEventId": "weekly-1on1", "summary": "Kim / me", "status": "confirmed",
         "start": {"dateTime": _iso(NIGHT - timedelta(days=3))},
         "attendees": [{"email": "me@home.example", "self": True, "responseStatus": "accepted"},
                       {"email": "kim@acme.example", "displayName": "Kim Ho"}]},
        {"id": "e2", "summary": "Room 4", "status": "confirmed", "start": {"dateTime": _iso(NIGHT)},
         "attendees": [{"email": "me@home.example", "self": True}, {"email": "room4@resource.example", "resource": True}]},
    ]
    accounts.slack = [{"ts": str((NIGHT - timedelta(days=d, hours=-9)).timestamp()), "user": "UME",
                       "channel": {"id": "D1", "is_im": True, "user": "U0RAJ"}} for d in range(1, 6)]
    store = open_store()
    try:
        refresh(store, NIGHT)
    finally:
        store.close()
    view = people.view()
    assert view.breaks_quiet({"dana@acme.example"}) and view.breaks_quiet({"u0raj"})
    assert not view.breaks_quiet({"sam@vendor.example"})  # one old mail, never answered
    assert not view.breaks_quiet({"room4@resource.example"})
    kim = next(p for p in people.people() if p.person_id == "kim@acme.example")
    assert kim.signals.one_on_ones == 1 and kim.name == "Kim Ho"
    report = status_report(now=NIGHT)
    dana = next(p for p in report.people if p.person_id == "dana@acme.example")
    assert dana.name == "Dana Lee" and "you reply within an hour" in dana.reason
    assert report.quiet_hours == "11pm-7am (from when you're usually active)"


def test_a_paused_watcher_stops_the_daily_rebuild_reading_its_account(accounts):
    from awareness.people_signals import rebuild
    from awareness.session import open_store
    from awareness.watch_jobs import watcher_job
    from cron.jobs import pause_job

    pause_job(watcher_job(WatchAccount.parse("gmail@c_gmail"))["id"])
    store = open_store()
    try:
        rebuild(store, NIGHT)
    finally:
        store.close()
    assert "GMAIL_FETCH_EMAILS" not in accounts.reads


def test_a_full_rebuild_runs_at_most_once_a_day(accounts):
    from awareness.people_signals import refresh
    from awareness.session import open_store

    store = open_store()
    try:
        for minutes in (0, 5, 600):
            refresh(store, NIGHT + timedelta(minutes=minutes))
        assert accounts.reads.count("GMAIL_FETCH_EMAILS") == 2  # SENT + INBOX, once
        refresh(store, NIGHT + timedelta(hours=25))
        assert accounts.reads.count("GMAIL_FETCH_EMAILS") == 4
    finally:
        store.close()


def _sent_mail_reads(monkeypatch, during_detail=None) -> None:
    """The Gmail watcher's history lists one message, m5, mail the user sent to Ana."""
    sent_at = int(NIGHT.timestamp() * 1000)

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        if request.tool == "GMAIL_LIST_HISTORY":
            return {"response": {"data": {"history": [{"id": "5", "messagesAdded": [{"message": {"id": "m5"}}]}],
                                          "historyId": "5"}}}
        return {"response": {"data": {"id": "m5", "labelIds": ["SENT"], "internalDate": str(sent_at), "payload": {
            "headers": [{"name": "From", "value": ME}, {"name": "To", "value": "Ana Ruiz <ana@acme.example>"},
                        {"name": "Subject", "value": "re: plan"}]}}}} if during_detail is None or during_detail() \
            else None

    monkeypatch.setattr(pull, "connector_read", read)
    set_watching(WatchAccount.parse("gmail"), True)  # what the watcher reads is a watched account
    commit_tick("gmail", [], "4")


def test_mail_the_user_sends_counts_between_rebuilds(monkeypatch):
    """The Gmail watcher's own SENT items (never queued) raise the people they went to."""
    from awareness import people

    _sent_mail_reads(monkeypatch)
    for _ in range(2):  # the second tick re-reads the same message: counted once
        pull.run_watch_tick(WatchAccount.parse("gmail"), now=NIGHT)
    ana = next(p for p in people.people() if p.person_id == "ana@acme.example")
    assert (ana.name, ana.signals.sent) == ("Ana Ruiz", 1)
    assert queue.list_changes(None) == []  # still never queued


@pytest.mark.parametrize("watched_again", [False, True], ids=["stopped", "watched-again"])
def test_mail_sent_read_by_a_tick_stopped_meanwhile_says_nothing_about_people_or_rhythm(monkeypatch, watched_again):
    """A stop (or a stop and a new watch) landing while the tick reads the user's sent mail ends that
    watch: what it read never counts for the people it went to nor for when the user is active."""
    from awareness import people
    from awareness.watch_jobs import start_watching, stop_watching

    account = WatchAccount.parse("gmail")

    def stop() -> bool:
        stop_watching(account)
        if watched_again:
            start_watching(account)
        return True

    _sent_mail_reads(monkeypatch, during_detail=stop)
    pull.run_watch_tick(account, now=NIGHT)
    assert [p for p in people.people() if p.person_id == "ana@acme.example"] == []
    assert queue.read_state(queue.STATE_ACTIVITY) is None


def test_reactions_to_wakes_raise_and_lower_the_score():
    from awareness import people

    from awareness.people import mark_engaged, note_sent, record_wake, resolve_reactions

    record_wake("w1", [("dana@acme.example", "Dana")], NIGHT)
    record_wake("w1", [("pat@x.example", "Pat")], NIGHT)
    record_wake("w1", [("ana@x.example", "Ana")], NIGHT)
    assert mark_engaged(["dana@acme.example"], NIGHT + timedelta(minutes=30)) == 1  # answered soon after
    note_sent([("Ana", "ana@x.example")], NIGHT + timedelta(minutes=40), NIGHT + timedelta(minutes=41))
    resolve_reactions(NIGHT + timedelta(minutes=45))  # the user mailed Ana right after the wake
    resolve_reactions(NIGHT + timedelta(hours=25))  # and never reacted to Pat's
    feedback = {p.person_id: p.feedback for p in people.people()}
    assert feedback["dana@acme.example"] > 0 and feedback["ana@x.example"] > 0
    assert feedback["pat@x.example"] < 0


def test_a_wake_offers_two_replies_and_the_users_choice_is_kept(accounts, woken):
    from awareness import people

    from agent.turn_context import _merge_gateway_notes

    _flagged("dana", DANA, dmarc_pass="acme.example")
    _tick(NIGHT + timedelta(minutes=11))
    offer = "Reply \"Don't interrupt me for Dana Lee\" or \"Always let Dana Lee through\""
    assert offer in _awareness_transcript()  # under the wake, where the Inbox shows it
    assert _awareness_roles() == ["assistant"]  # part of the wake's own turn, never a turn of its own
    # The user's own reply, from any of their surfaces (here the CLI), through the turn-notes seam.
    note = _merge_gateway_notes(_cli(), [{"role": "user", "content": "Don't interrupt me for Dana"}], 0, "", "")
    assert "will not interrupt the user for Dana Lee" in note
    _flagged("dana2", DANA, dmarc_pass="acme.example")
    _tick(NIGHT + timedelta(hours=10))  # daytime, past the window: still no wake for Dana
    assert woken == [["dana"]]
    assert [(r.item_id, r.held) for r in queue.list_in_states(ChangeState.digest)] == [("dana2", Held.muted)]
    # A turn nobody typed never records a choice.
    cron = SimpleNamespace(platform="cron", session_id="c1", _delegate_depth=0)
    assert _merge_gateway_notes(cron, [{"role": "user", "content": "Always let Dana through"}], 0, "", "") == ""
    assert people.view().is_muted({"dana@acme.example"})


def test_always_let_through_lets_a_low_scored_sender_break_quiet_hours(accounts, woken):
    from awareness.choices import choice_note

    _flagged("pat1", "Pat <pat@unknown.example>", dmarc_pass="unknown.example")
    _tick(NIGHT - timedelta(hours=10))  # daytime: Pat's wake goes out, offering the two replies
    assert woken == [["pat1"]]
    assert "Pat's urgent messages reach the user even during quiet hours" in choice_note(
        _cli(), "Always let Pat through.")
    _flagged("pat2", "Pat <pat@unknown.example>", dmarc_pass="unknown.example")
    _tick(NIGHT + timedelta(minutes=11))
    assert woken == [["pat1"], ["pat2"]]


def test_important_senders_still_overrides(monkeypatch, woken):
    from hermes_cli.config import load_config, save_config

    config = load_config()
    config.setdefault("awareness", {})["important_senders"] = ["pat@unknown.example"]
    save_config(config)
    _flagged("pat", "Pat <pat@unknown.example>", dmarc_pass="unknown.example")
    _tick(NIGHT.replace(hour=23, minute=30))  # the 22:00-07:00 fallback: no activity seen
    assert woken == [["pat"]]


def test_a_digest_finishing_during_a_wake_never_lands_between_the_reply_and_its_choices(
        accounts, monkeypatch, session_contended):
    """Cron runs jobs in parallel: the digest's note must not slip in after the wake's reply and before
    the choices line, which would put the choices under the digest."""
    import threading

    from awareness import pipeline
    from awareness.queue import StateChange
    from persistence.conversation.messages import NewMessage

    replied, digest_done = threading.Event(), threading.Event()
    # Set by whichever comes first: the digest meeting the wake's hold, or (unowned) finishing mid-wake.
    digest_arrived = session_contended("digest", threading.Event())
    arrival: list[str] = []

    def slow_wake(store, session_id, items):
        store.messages.append(session_id, NewMessage.from_live({"role": "assistant", "content": "Hey, Dana needs you."}))
        replied.set()
        if digest_arrived.wait(10):
            arrival.append("finished" if digest_done.is_set() else "waited for the session")
        return SimpleNamespace(reply="Hey, Dana needs you.", silent=False, cost_usd=0.0, proposals=(), session_id=session_id, headline="")

    monkeypatch.setattr("awareness.wake.run_wake", slow_wake)
    monkeypatch.setattr("awareness.digest.compose_digest", lambda data, **kw: ("Your morning digest.", True))
    commit_tick("gmail", [Change(app="gmail", item_id="fyi", kind="email", summary={"subject": "FYI"})], None)
    queue.set_states([StateChange("gmail", "fyi", ChangeState.digest)])
    _flagged("dana", DANA, dmarc_pass="acme.example")

    def digest():
        replied.wait(10)
        try:
            pipeline.run_digest(now=NIGHT + timedelta(minutes=11))
        finally:
            digest_done.set()
            digest_arrived.set()

    worker = threading.Thread(target=digest, name="digest")
    worker.start()
    _tick(NIGHT + timedelta(minutes=11))
    worker.join(10)
    assert not worker.is_alive()
    assert arrival == ["waited for the session"], arrival
    text = _awareness_transcript()
    reply, offer, note = (text.index(part) for part in ("Hey, Dana needs you.", "Always let Dana Lee through",
                                                         "Your morning digest."))
    assert reply < offer < note


def test_a_digest_stopped_while_waiting_for_a_wake_saves_and_consumes_nothing(monkeypatch):
    """Cancelled while a wake held the session, the digest must not save its message or mark its items
    digested once the wake lets go: the scheduler has already discarded its output."""
    from contextlib import contextmanager

    from awareness import pipeline
    from awareness.queue import StateChange
    from cron import builtin_jobs

    control = builtin_jobs._RunControl()

    @contextmanager
    def stopped_while_waiting(store):
        control.stop()  # the cancel lands while the digest waits for the wake's turn to end
        yield

    monkeypatch.setattr(pipeline, "_delivery_lock", stopped_while_waiting)
    monkeypatch.setattr("awareness.digest.compose_digest", lambda data, **kw: ("Your morning digest.", True))
    commit_tick("gmail", [Change(app="gmail", item_id="fyi", kind="email", summary={"subject": "FYI"})], None)
    queue.set_states([StateChange("gmail", "fyi", ChangeState.digest)])
    token = builtin_jobs._control.set(control)
    try:
        with pytest.raises(builtin_jobs.BuiltinStopped):
            pipeline.run_digest(now=NIGHT)
    finally:
        builtin_jobs._control.reset(token)
    assert "Your morning digest." not in _awareness_transcript()
    assert [i.item_id for i in queue.list_in_states(ChangeState.digest)] == ["fyi"]
