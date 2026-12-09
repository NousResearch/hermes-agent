"""Behaviour contracts for what one triage call costs: the reply names an ignored item by its id alone
(only needs_now and digest items carry a reason, the two the user is shown), the call asks for no
model reasoning unless the user configured some, and fields only Hermes's code reads stay out of the
items the model is sent."""

from __future__ import annotations

import json
from datetime import UTC, datetime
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
