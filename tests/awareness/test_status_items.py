"""``status_report`` counts sorted ITEMS apart from triage calls, and today's cost apart from 24 hours:
the Desktop panel shows "Items sorted" and "Cost today", not model calls."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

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


def test_sorted_counts_and_the_model_come_from_the_settled_triage_events(monkeypatch):
    """Through the real triage step and #165747's producer (``triage_done``, written after each call):
    a reservation credits nothing, a failed call 0 and no model, a partial answer only what it
    answered, code-sorted mail counts as sorted but names no model, the configured model is never
    named for work it did not do, and unwatching the account (its queue rows retired) keeps today's."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from awareness import pipeline, triage
    from awareness.consent import WatchAccount
    from awareness.queue import Change, Verdict, commit_tick
    from awareness.triage import TriageResult
    from awareness.watch_jobs import start_watching, stop_watching
    from hermes_time import now

    @contextmanager
    def unmetered(store, session_id):
        yield SimpleNamespace(usd=0.0)

    monkeypatch.setattr(pipeline, "_measured", unmetered)
    account = WatchAccount.parse("mcp:mail")
    start_watching(account)
    queue.record_event(queue.EVENT_SORTED_IN_CODE, account="mcp:mail", items=4)
    queue.write_state(queue.STATE_TRIAGE_MODEL, "configured-or-last-tried")

    def sorted_today():
        report = status_report()
        return report.triaged_today, report.triaged_by_model_today, report.sorted_by_model

    def run_batch(tag, result):
        commit_tick("mcp:mail", [Change(app="mail", item_id=f"{tag}{n}", kind="message", summary={})
                                 for n in range(3)], None)
        once = iter([True])
        monkeypatch.setattr(pipeline, "_triage_due", lambda now_, wait: next(once, False))
        monkeypatch.setattr(triage, "triage_batch", lambda batch, now: result)
        pipeline._triage_all(None, "s1", now())

    queue.record_event("triage", account="mcp:mail", items=3, ref="reserved-only")
    assert sorted_today() == (4, 0, "")

    run_batch("f", TriageResult(ok=False, verdicts={}, model="failed-model"))
    assert sorted_today() == (4, 0, "")

    run_batch("p", TriageResult(ok=True, verdicts={0: (Verdict.digest, "a newsletter"),
                                                   2: (Verdict.ignore, "a receipt")}, model="real-model"))
    assert sorted_today() == (6, 2, "real-model")

    stop_watching(account)
    assert sorted_today() == (6, 2, "real-model")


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

    monkeypatch.setattr(watch_jobs, "mirror_watch", mirror)
    monkeypatch.setattr(watch_jobs, "withdraw_owed", lambda acct: push.WITHDRAWN)  # the Portal drops it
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


def _grant(text):
    """A stored grant and its watcher job, as consent left them (no Portal involved)."""
    from awareness.consent import WatchAccount, set_watching
    from awareness.watch_jobs import ensure_watcher_job

    account = WatchAccount.parse(text)
    set_watching(account, True)
    return account, ensure_watcher_job(account)


def test_an_account_is_active_only_when_running_watches_says_so():
    """Same eligibility as running_watches(): a disabled or missing watcher job is inactive (no
    cadence, coverage or push guessed); a paused one stays paused, not inactive."""
    from cron.jobs import pause_job, remove_job, update_job

    from awareness.overview import awareness_overview
    from awareness.watch_jobs import running_watches

    _grant("mcp:running")
    _, off_job = _grant("mcp:disabled")
    _, paused_job = _grant("mcp:paused")
    _, gone_job = _grant("mcp:gone")
    update_job(off_job["id"], {"enabled": False})
    pause_job(paused_job["id"])
    remove_job(gone_job["id"])

    rows = {a.key: a for a in awareness_overview().accounts}
    assert running_watches() == {"mcp:running"}
    assert (rows["mcp:running"].inactive, rows["mcp:running"].check_every_minutes) == (False, 5)
    for key in ("mcp:disabled", "mcp:gone"):
        assert (rows[key].inactive, rows[key].paused, rows[key].check_every_minutes, rows[key].coverage,
                rows[key].push) == (True, False, None, "", None)
    assert (rows["mcp:paused"].inactive, rows["mcp:paused"].paused, rows["mcp:paused"].check_every_minutes) == (
        False, True, None)


def test_a_feed_account_is_checked_only_by_a_read_of_it_that_worked():
    """The scheduler running the watcher job is not a check: until a read of this account worked it
    reads not checked yet; then its last check is that read; a later failed run shows the failure
    beside when it last worked."""
    from cron.jobs import update_job

    from awareness.overview import awareness_overview
    from awareness.pull import note_read

    _, job = _grant("mcp:feed")
    ran = queue._hermes_now().isoformat()
    update_job(job["id"], {"last_run_at": ran, "last_status": "ok"})

    def row():
        return {a.key: a for a in awareness_overview().accounts}["mcp:feed"]

    assert (row().last_check_at, row().last_status, row().last_ok_at) == (None, None, None)

    note_read("mcp:feed")
    read = row()
    assert read.last_status == "ok" and read.last_check_at == read.last_ok_at and read.last_check_at != ran

    later = (datetime.fromisoformat(read.last_ok_at) + timedelta(minutes=5)).isoformat()
    update_job(job["id"], {"last_run_at": later, "last_status": "error"})
    failed = row()
    assert (failed.last_status, failed.last_check_at, failed.last_ok_at) == ("error", later, read.last_ok_at)


@pytest.mark.parametrize("stopped, kept", [("gmail", "gmail@conn_1"), ("gmail@conn_1", "gmail")])
def test_an_exact_stop_removes_only_that_grant_and_its_job_and_cursor(stopped, kept):
    """A bare legacy "gmail" grant beside an id-keyed gmail@conn_1 (whose label is also "gmail"):
    the exact stop of either removes that grant, its job and its cursor, and nothing of the other.
    Rechecked by label, the survivor would keep the stopped key's job alive, and that orphan's next
    run would move the stopped key's cursor and rows onto the surviving grant."""
    from awareness.consent import WatchAccount, watched_accounts
    from awareness.queue import commit_tick, read_cursor
    from awareness.watch_jobs import watcher_job
    from hermes_cli.connectors_cmd import set_account_watch

    _grant("gmail")
    _grant("gmail@conn_1")
    commit_tick("gmail", [], "cursor-of-gmail")
    commit_tick("gmail@conn_1", [], "cursor-of-conn_1")

    change = set_account_watch(stopped, False, exact=True)

    assert change.changed and change.on is False
    assert [a.key for a in watched_accounts()] == [kept]
    assert watcher_job(WatchAccount.parse(stopped)) is None
    assert watcher_job(WatchAccount.parse(kept)) is not None
    assert read_cursor(stopped) is None
    assert read_cursor(kept) == f"cursor-of-{kept.replace('gmail@', '')}"
