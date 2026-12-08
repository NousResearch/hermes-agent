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


def test_last_worked_is_the_latest_tick_per_account():
    from awareness.queue import last_event_at

    queue.record_event("tick", account="mcp:mail", items=1)
    queue.record_event("tick", account="mcp:mail", items=0)
    queue.record_event("notice", account="mcp:broken", ref="inc-1")

    worked = last_event_at("tick")

    assert set(worked) == {"mcp:mail"}  # an account whose reads all failed never worked
    assert worked["mcp:mail"] == max(e["at"] for e in queue.events_since("1970-01-01T00:00:00+00:00")
                                     if e["kind"] == "tick")
