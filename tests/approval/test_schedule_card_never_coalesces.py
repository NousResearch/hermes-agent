"""Two job cards naming the same job each reach the user (shoaibyazdani on 9d6161c8).

A schedule card's identity is only ``<cronjob_manage> (schedule "<name>")``, so two cards proposing
different jobs under one name used to share one prompt, and the follower adopted the leader's answer
without its job selection: a batched follower then saved every job, not the ones the user ticked.
"""
import threading

import pytest

from approval import context as approval_context
from approval import gate as mod
from approval import schedule_card
from tests.waiting import wait_until

SESSION_KEY = "schedule-never-coalesces"


@pytest.fixture
def gateway_session(monkeypatch):
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    mod._session_approved.clear()
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION_KEY)
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 60})
    yield
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()


def test_two_job_cards_with_one_name_are_two_prompts_and_each_keeps_its_own_selection(gateway_session):
    notified = []
    mod.register_gateway_notify(SESSION_KEY, notified.append)
    jobs = [{"index": 1, "name": "Pack", "summary": "a"}, {"index": 2, "name": "Leave", "summary": "b"}]
    results = {}

    def ask(tag, description):
        results[tag] = schedule_card.ask_schedule_card(display_target='<cronjob_manage> (schedule "Pack")',
                                             description=description, pattern_key="cron_create",
                                             kind="schedule", once_only=False, jobs=jobs)

    threads = [threading.Thread(target=ask, args=("first", "Schedule these 2 jobs: Lisbon"), daemon=True),
               threading.Thread(target=ask, args=("second", "Schedule these 2 jobs: Porto"), daemon=True)]
    threads[0].start()
    wait_until(lambda: len(notified) == 1, what="the first card")
    threads[1].start()
    wait_until(lambda: len(notified) == 2, what="the second card, never folded into the first")
    first, second = (n["request_id"] for n in notified)
    mod.resolve_gateway_approval(SESSION_KEY, "session", request_id=first, include=[1])
    mod.resolve_gateway_approval(SESSION_KEY, "once", request_id=second, include=[2])
    for thread in threads:
        thread.join(10)
    assert {k: (r["approved"], r.get("include"), bool(r.get("coalesced"))) for k, r in results.items()} == {
        "first": (True, [1], False), "second": (True, [2], False)}
