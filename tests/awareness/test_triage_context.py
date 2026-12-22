"""Behaviour contract for triage's "about you" context: each batch's user message carries the user's
local time, the people who matter (with why) and today's and tomorrow's calendar, within ~300 tokens,
while the system prompt stays byte-identical; an item is marked as from a person who matters only
when its sender is verified (DMARC pass / Slack user id), never by name."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from awareness import queue
from awareness.queue import ChangeSource, ChangeState, QueuedChange
from awareness.triage import triage_batch

NOW = datetime(2026, 12, 7, 11, 0, tzinfo=UTC)


def _item(item_id: str, **summary: str) -> QueuedChange:
    return QueuedChange(account="gmail", app="gmail", item_id=item_id, kind="email", summary=summary,
                        received_at=NOW.isoformat(), source=ChangeSource.pull, state=ChangeState.drained)


def _sent_messages(monkeypatch, items) -> list[list[dict]]:
    sent: list[list[dict]] = []

    def call(task, *, messages, **kwargs):
        sent.append(messages)
        body = json.dumps({"digest": {str(i): "r" for i in range(len(items))}})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))], usage=None)

    monkeypatch.setattr("agent.auxiliary_client.call_llm", call)
    return sent


def _about(message: dict) -> dict:
    return json.loads(message["content"].split("```\n", 1)[1].split("\n```", 1)[0])


def test_each_batch_tells_triage_about_the_user_and_the_system_prompt_stays_put(monkeypatch):
    items = [_item("a", **{"from": "Dana Lee <dana@acme.example>", "subject": "quick one", "dmarc_pass": "acme.example"}),
             _item("b", **{"from": "Dana Lee <dana@acme.example>", "subject": "quick one"}),  # forged: no DMARC pass
             _item("c", **{"from": "Pat <pat@x.example>", "subject": "hello", "dmarc_pass": "x.example"})]
    sent = _sent_messages(monkeypatch, items)
    triage_batch(items, now=NOW)
    from awareness.people import Signals, replace_signals

    replace_signals({"dana@acme.example": ("Dana Lee", Signals(sent=12, last_sent=NOW.timestamp() - 3600,
                                                                latencies=[600.0, 900.0]))}, NOW)
    queue.write_state(queue.STATE_AGENDA, json.dumps([
        {"start": (NOW + timedelta(hours=2)).isoformat(), "title": "1:1 with Dana"},
        {"start": (NOW + timedelta(days=1)).isoformat(), "title": "Dentist"},
        {"start": (NOW + timedelta(days=3)).isoformat(), "title": "Next week's thing"}]))
    triage_batch(items, now=NOW)
    before, after = sent
    assert before[0] == after[0]  # the system prompt: byte-identical, whatever the user's context
    about = _about(after[1])
    assert about["timezone"] and about["local_time"] == "Monday 11:00"
    assert about["people_who_matter"] == [{"name": "Dana Lee", "why": "you reply within an hour and you've "
                                                                      "emailed them 12 times in 90 days"}]
    assert about["calendar"] == {"today": ["13:00 1:1 with Dana"], "tomorrow": ["11:00 Dentist"]}
    rows = json.loads(after[1]["content"].split("```json\n", 1)[1].rsplit("\n```", 1)[0])
    assert [row.get("from_person_who_matters", False) for row in rows] == [True, False, False]


def test_the_block_stays_under_its_budget(monkeypatch):
    from awareness import people
    from awareness.people import Signals, replace_signals
    from awareness.triage import ABOUT_MAX_CHARS

    replace_signals({f"p{i}@acme.example": (f"Person Number {i} With A Long Name", Signals(
        sent=20, last_sent=NOW.timestamp(), latencies=[60.0])) for i in range(40)}, NOW)
    queue.write_state(queue.STATE_AGENDA, json.dumps([
        {"start": (NOW + timedelta(hours=1, minutes=i)).isoformat(), "title": "A very long meeting title " * 4}
        for i in range(20)]))
    sent = _sent_messages(monkeypatch, [_item("a", subject="x")])
    triage_batch([_item("a", subject="x")], now=NOW)
    text = sent[0][1]["content"].split("```\n", 1)[1].split("\n```", 1)[0]
    assert len(text) <= ABOUT_MAX_CHARS and _about(sent[0][1])["people_who_matter"]
    assert len(people.people_status()) == 20


def test_the_wake_gets_the_same_about_you_block_so_it_can_name_the_meeting(monkeypatch):
    """"Priya wants to move today's 15:00 1:1": the wake reads the calendar triage read."""
    from awareness import wake
    from awareness.triage import about_user
    from hermes_time import now as hermes_now

    soon = hermes_now().replace(second=0, microsecond=0) + timedelta(hours=1)
    queue.write_state(queue.STATE_AGENDA, json.dumps([{"start": soon.isoformat(), "title": "1:1 with Priya"}]))
    item = QueuedChange(account="gmail", app="gmail", item_id="m1", kind="email",
                        summary={"from": "Priya <priya@acme.example>", "subject": "Can we push ours?",
                                 "dmarc_pass": "acme.example"},
                        received_at=hermes_now().isoformat(), source=ChangeSource.pull, state=ChangeState.wake,
                        verdict=queue.Verdict.needs_now, reason="")
    staged = json.loads(wake._items_json([item]))
    assert staged["about_you"] == json.loads(about_user(hermes_now()))
    assert any("1:1 with Priya" in e for day in staged["about_you"]["calendar"].values() for e in day)
    assert staged["items"][0]["subject"] == "Can we push ours?"
