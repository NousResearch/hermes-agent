"""``status_report`` counts sorted ITEMS apart from triage calls, and today's cost apart from 24 hours:
the Desktop panel shows "Items sorted" and "Cost today", not model calls."""

from __future__ import annotations

from datetime import timedelta

from awareness import queue
from awareness.status import status_report


def test_items_sorted_and_cost_today_count_items_and_the_local_day():
    from hermes_time import now as hermes_now

    now = hermes_now()
    # One call sorted a batch shared by two accounts; its reservation row carries each one's items.
    queue.record_event("triage", account="gmail@c1", items=3, ref="call-1")
    queue.record_event("triage", account="mcp:mail", items=2, ref="call-1")
    queue.record_event("triage_cost", account="gmail@c1", items=3, cost_usd=0.003, ref="call-1")
    queue.record_event("triage_cost", account="mcp:mail", items=2, cost_usd=0.002, ref="call-1")

    report = status_report(now=now + timedelta(seconds=1))

    assert report.triage_calls == 1
    # Handed to triage (per account), but no verdict came back yet: nothing is "sorted" today.
    assert {row.account: row.triaged for row in report.accounts} == {"gmail@c1": 3, "mcp:mail": 2}
    assert report.triaged_today == 0
    assert abs(report.cost_today_usd - 0.005) < 1e-9


def test_the_panel_reads_evidence_never_setup():
    """The overview reports what happened: the interval of a feed watcher, the newest change and how it
    came, triage's reason, and never a push that only a registration claims."""
    from awareness.consent import WatchAccount
    from awareness.overview import awareness_overview
    from awareness.queue import Change, ChangeSource, commit_tick
    from awareness.watch_jobs import start_watching

    for text in ("gmail@c1", "mcp:mail"):
        start_watching(WatchAccount.parse(text))
    before = {a.key: a for a in awareness_overview().accounts}
    assert before["gmail@c1"].coverage == "feed" and before["gmail@c1"].check_every_minutes == 5
    assert before["gmail@c1"].last_received is None and before["gmail@c1"].push is None

    commit_tick("mcp:mail", [Change(app="mail", item_id="p1", kind="message", summary={})], None)
    commit_tick("gmail@c1", [Change(app="gmail", item_id="m1", kind="message", summary={})], None,
                source=ChangeSource.push)

    after = {a.key: a for a in awareness_overview().accounts}
    assert after["gmail@c1"].last_received_via == "push" and after["gmail@c1"].last_received
    assert after["mcp:mail"].last_received_via == "pull"
    assert after["gmail@c1"].push is None  # the Portal never confirmed a watch: nothing claims push is set up


def test_the_model_is_credited_only_with_verdicts_a_call_really_returned(monkeypatch):
    """Sorted counts and the named model come from completed verdicts: a reservation or a failed call
    credits nothing, a partial answer credits only the items it answered, code-sorted mail is sorted
    but credits no model, and the configured model is never named for work it did not do."""
    from awareness import pipeline, triage
    from awareness.queue import Change, Held, commit_tick, take_for_triage
    from awareness.triage import TriageResult

    queue.record_event(queue.EVENT_SORTED_IN_CODE, account="gmail@c1", items=4)
    queue.write_state(queue.STATE_TRIAGE_MODEL, "configured-or-last-tried")
    report = status_report()
    assert (report.triaged_today, report.triaged_by_model_today, report.sorted_by_model) == (4, 0, "")

    from contextlib import contextmanager
    from types import SimpleNamespace

    @contextmanager
    def unmetered(store, session_id):
        yield SimpleNamespace(usd=0.0)

    monkeypatch.setattr(pipeline, "_measured", unmetered)

    def run_batch(tag, result):
        commit_tick("gmail@c1", [Change(app="gmail", item_id=f"{tag}{n}", kind="message", summary={})
                                 for n in range(3)], None)
        once = iter([True])
        monkeypatch.setattr(pipeline, "_triage_due", lambda now, wait: next(once, False))
        monkeypatch.setattr(triage, "triage_batch", lambda batch, now: result)
        pipeline._triage_all(None, "s1", _now())

    # A failed call: reserved ("triage" event) and counted against the limit, but it sorted nothing.
    run_batch("f", TriageResult(ok=False, verdicts={}, model="failed-model"))
    report = status_report()
    assert (report.triaged_today, report.triaged_by_model_today, report.sorted_by_model) == (4, 0, "")
    assert take_for_triage(limit=10) == []  # its items went to the digest, unsorted (held triage_unavailable)

    # A partial answer: two of three items got verdicts; the third is held unanswered, not credited.
    run_batch("p", TriageResult(ok=True, verdicts={0: (queue.Verdict.digest, "a newsletter"),
                                              2: (queue.Verdict.ignore, "a receipt")}, model="real-model"))
    report = status_report()
    assert (report.triaged_today, report.triaged_by_model_today, report.sorted_by_model) == (6, 2, "real-model")
    assert Held.unanswered.value in queue._UNSORTED_HELD


def _now():
    from hermes_time import now
    return now()


def test_a_push_from_an_earlier_watch_is_not_proof_after_turning_it_on_again(monkeypatch):
    """Stop, then watch again: what arrived under the earlier consent is not evidence for the new watch,
    so push reads registered (never delivering) until a change arrives by push again."""
    import itertools
    from datetime import UTC, datetime

    from awareness import push, watch_jobs
    from awareness.consent import WatchAccount
    from awareness.overview import awareness_overview
    from awareness.queue import Change, ChangeSource, commit_tick
    from awareness.watch_jobs import start_watching, stop_watching

    clock = itertools.count()
    monkeypatch.setattr(queue, "_hermes_now", lambda: datetime(2026, 12, 21, 10, 0, next(clock), tzinfo=UTC))

    account = WatchAccount.parse("gmail@c1")
    def mirror(acct, on):  # the Portal accepts the watch: what mirror_watch records on success
        queue.write_state(push._mirrored_key(acct.key), "webhook")
        return "webhook"

    def withdraw(acct):  # the Portal drops it: forget the registration, as withdraw_watch does
        push.forget_mirror(acct.key)
        return push.WITHDRAWN

    monkeypatch.setattr(watch_jobs, "mirror_watch", mirror)
    monkeypatch.setattr(watch_jobs, "withdraw_watch", withdraw)
    start_watching(account)
    commit_tick("gmail@c1", [Change(app="gmail", item_id="m1", kind="message", summary={})], None,
                source=ChangeSource.push)
    assert {a.key: a for a in awareness_overview().accounts}["gmail@c1"].push == "delivering"

    stop_watching(account)
    start_watching(account)

    row = {a.key: a for a in awareness_overview().accounts}["gmail@c1"]
    assert row.push == "registered" and row.last_received_via != "push"

    commit_tick("gmail@c1", [Change(app="gmail", item_id="m2", kind="message", summary={})], None,
                source=ChangeSource.push)
    assert {a.key: a for a in awareness_overview().accounts}["gmail@c1"].push == "delivering"



def test_a_check_in_account_is_not_called_checked_by_the_shared_check_in_stamp(monkeypatch):
    """The check-in's one "last ran" stamp covers every check-in account at once; until this account
    has its own successful read, it reads not checked yet (never a borrowed success)."""
    from awareness import checkin
    from awareness.consent import WatchAccount
    from awareness.overview import awareness_overview
    from awareness.watch_jobs import start_watching

    account = WatchAccount.parse("mcp:notes")
    start_watching(account)
    monkeypatch.setattr(checkin, "checkin_accounts", lambda: [account])
    queue.write_state("checkin_last", "2026-12-21T09:00:00+00:00")

    row = {a.key: a for a in awareness_overview().accounts}["mcp:notes"]
    assert row.coverage == "checkin"
    assert (row.last_check_at, row.last_status, row.last_ok_at) == (None, None, None)

    queue.record_event("tick", account="mcp:notes", items=0)  # its own successful read
    row = {a.key: a for a in awareness_overview().accounts}["mcp:notes"]
    assert row.last_status == "ok" and row.last_check_at and row.last_ok_at
