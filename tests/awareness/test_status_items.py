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
    assert report.triaged_today == 5
    assert {row.account: row.triaged for row in report.accounts} == {"gmail@c1": 3, "mcp:mail": 2}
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
