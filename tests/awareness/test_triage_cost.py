"""Behaviour contracts for what one triage call costs: the reply names an ignored item by its id alone
(only needs_now and digest items carry a reason, the two the user is shown), the call asks for no
model reasoning unless the user configured some, and fields only Hermes's code reads stay out of the
items the model is sent."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from awareness.queue import ChangeSource, ChangeState, QueuedChange, Verdict
from awareness.triage import triage_batch

NOW = datetime(2026, 12, 7, 11, 0, tzinfo=UTC)


def _item(item_id: str, **summary: str) -> QueuedChange:
    return QueuedChange(account="gmail", app="gmail", item_id=item_id, kind="email", summary=summary,
                        received_at=NOW.isoformat(), source=ChangeSource.pull, state=ChangeState.drained)


def _answering(monkeypatch, body: str) -> list[dict]:
    calls: list[dict] = []

    def call(task, *, messages, **kwargs):
        calls.append({"messages": messages, **kwargs})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))], usage=None)

    monkeypatch.setattr("agent.auxiliary_client.call_llm", call)
    return calls


ITEMS = [_item("a", **{"from": "Dana <dana@acme.example>", "subject": "Need your OK in 10 min"}),
         _item("b", **{"from": "Deals <deals@shop.example>", "subject": "Sale"}),
         _item("c", **{"from": "Sam <sam@acme.example>", "subject": "Offsite notes"})]


def test_an_ignored_item_is_answered_by_its_id_alone(monkeypatch):
    _answering(monkeypatch, json.dumps({"needs_now": {"0": "Dana is waiting on a decision"},
                                        "ignore": [1], "digest": {"2": "Notes, nothing due"}}))
    result = triage_batch(ITEMS, now=NOW)
    assert result.ok
    assert [result.verdict(i) for i in range(3)] == [
        (Verdict.needs_now, "Dana is waiting on a decision"), (Verdict.ignore, ""), (Verdict.digest, "Notes, nothing due")]



def test_triage_asks_for_no_reasoning_unless_the_user_set_some(monkeypatch):
    from hermes_cli.config import load_config, save_config

    calls = _answering(monkeypatch, json.dumps({"ignore": [0, 1, 2]}))
    triage_batch(ITEMS, now=NOW)
    config = load_config()
    config.setdefault("auxiliary", {}).setdefault("awareness", {})["reasoning_effort"] = "low"
    save_config(config)
    triage_batch(ITEMS, now=NOW)
    assert calls[0].get("reasoning_config") == {"enabled": False}  # thinking is billed as output
    assert calls[1].get("reasoning_config") is None  # the user's setting decides


def test_fields_only_hermes_reads_stay_out_of_the_items_sent(monkeypatch):
    calls = _answering(monkeypatch, json.dumps({"ignore": [0, 1]}))
    triage_batch([_item("a", **{"from": "Dana <dana@acme.example>", "subject": "Q", "snippet": "s", "thread": "t9",
                                "labels": "INBOX,UNREAD,CATEGORY_UPDATES", "dmarc_pass": "acme.example"}),
                  QueuedChange(account="slack", app="slack", item_id="b", kind="dm",
                               summary={"from": "dana", "user_id": "U123", "channel": "D1", "text": "hi"},
                               received_at=NOW.isoformat(), source=ChangeSource.pull, state=ChangeState.drained)],
                 now=NOW)
    sent = json.loads(calls[0]["messages"][1]["content"].rsplit("```json\n", 1)[1].split("\n```", 1)[0])
    mail, dm = ({k: v for k, v in row.items() if k not in ("id", "account", "app", "kind", "arrived")} for row in sent)
    assert mail == {"from": "Dana <dana@acme.example>", "subject": "Q", "snippet": "s", "labels": "CATEGORY_UPDATES",
                    "dmarc_pass": "acme.example"}
    assert dm == {"from": "dana", "channel": "D1", "text": "hi"}


def test_a_trickle_of_mail_is_sorted_once_per_window_and_still_wakes_one_window_after_it_arrived(monkeypatch):
    """Two mails seven minutes apart, the default 10-minute window, 5-minute ticks: one triage call for
    both, and the urgent one wakes 10 minutes after it was queued (it waited one window, not two)."""
    from awareness import pipeline
    from awareness.queue import Change, commit_tick
    from hermes_cli.config import load_config, save_config

    config = load_config()
    config.setdefault("awareness", {})["quiet_hours"] = {"start": "00:00", "end": "00:00"}
    save_config(config)
    t0 = datetime.now(UTC).replace(microsecond=0)
    clock = {"now": t0}
    monkeypatch.setattr("awareness.queue._hermes_now", lambda: clock["now"])
    sorted_batches: list[int] = []

    def call(task, *, messages, **kwargs):
        items = json.loads(messages[1]["content"].rsplit("```json\n", 1)[1].split("\n```", 1)[0])
        sorted_batches.append(len(items))
        urgent = {str(i): "Dana is waiting" for i, row in enumerate(items) if "now" in row["subject"]}
        body = json.dumps({"needs_now": urgent, "ignore": [i for i in range(len(items)) if str(i) not in urgent]})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))], usage=None)

    monkeypatch.setattr("agent.auxiliary_client.call_llm", call)
    woke_at: list[datetime] = []
    monkeypatch.setattr("awareness.wake.run_wake", lambda store, sid, items: woke_at.append(clock["now"]) or SimpleNamespace(
        reply="told", silent=False, cost_usd=0.0, proposals=(), session_id=sid, headline=""))

    def tick(minutes: int) -> None:
        clock["now"] = t0 + timedelta(minutes=minutes)
        pipeline.run_awareness_tick(now=clock["now"])

    commit_tick("gmail", [Change(app="gmail", item_id="m1", kind="email", summary={"subject": "Need you now"})], "1")
    tick(5)
    clock["now"] = t0 + timedelta(minutes=7)
    commit_tick("gmail", [Change(app="gmail", item_id="m2", kind="email", summary={"subject": "Sale"})], "2")
    for minutes in (10, 15, 20):
        tick(minutes)
    assert sorted_batches == [2]  # m2 rode m1's call (m2 alone waits for the next window's)
    assert woke_at == [t0 + timedelta(minutes=10)]
