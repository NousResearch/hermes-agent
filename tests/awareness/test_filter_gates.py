"""Behaviour contracts for the free filter's two code-only gates: turning watching on baselines (the
existing mailbox is never news, only a short catch-up window of it is sorted), and clear machine mail
is dropped before triage and counted as sorted without a model call."""

from __future__ import annotations

from datetime import timedelta

import pytest

from awareness import pull, queue
from awareness.consent import WatchAccount, set_watching
from awareness.filters import CATCH_UP
from awareness.queue import list_changes, read_cursor
from hermes_time import now as hermes_now
from tools.connectors.read_request import ReadRequest


@pytest.fixture(autouse=True)
def _watched():
    """The ticks here read accounts the user watches: a tick keeps what it read only for a watched one."""
    for entry in ("gmail",):
        set_watching(WatchAccount.parse(entry), True)


def _ms(delta: timedelta) -> str:
    return str(int((hermes_now() - delta).timestamp() * 1000))


def _message(mid: str, headers: dict, labels=("INBOX",), **extra) -> dict:
    return {"id": mid, "threadId": mid, "labelIds": list(labels), **extra,
            "payload": {"headers": [{"name": k, "value": v} for k, v in {"Subject": mid, **headers}.items()]}}


def test_turning_watching_on_wakes_on_nothing_older_than_the_catch_up_window(monkeypatch):
    existing = [_message("fresh", {"From": "Dana <dana@acme.example>"}, internalDate=_ms(timedelta(minutes=30))),
                _message("old", {"From": "Dana <dana@acme.example>"}, internalDate=_ms(timedelta(days=3))),
                _message("edge", {"From": "Dana <dana@acme.example>"}, internalDate=_ms(CATCH_UP + timedelta(minutes=5))),
                _message("undated", {"From": "Dana <dana@acme.example>"})]
    later = _message("next", {"From": "Dana <dana@acme.example>"}, internalDate=_ms(timedelta(days=9)))

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        if request.tool == "GMAIL_GET_PROFILE":
            return {"response": {"data": {"historyId": "500"}}}
        if request.tool == "GMAIL_FETCH_EMAILS":
            return {"response": {"data": {"messages": existing}}}
        if request.tool == "GMAIL_LIST_HISTORY":
            return {"response": {"data": {"history": [{"id": "501", "messagesAdded": [{"message": {"id": "next"}}]}],
                                          "historyId": "501"}}}
        if request.tool == "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID":
            return {"response": {"data": {m["id"]: m for m in (*existing, later)}[request.arguments["message_id"]]}}
        raise AssertionError(request.tool)

    monkeypatch.setattr(pull, "connector_read", read)
    pull.run_watch_tick(WatchAccount.parse("gmail"))
    assert {c.item_id for c in list_changes(None, limit=50)} == {"fresh"}
    assert read_cursor("gmail") == "500"  # the watermark: the newest existing item
    # After the baseline the feed is the watermark: anything new is news, whatever its date says.
    pull.run_watch_tick(WatchAccount.parse("gmail"))
    assert {c.item_id for c in list_changes(None, limit=50)} == {"fresh", "next"}


def test_bulk_mail_is_dropped_before_triage_and_counted_as_sorted_but_alerts_reach_triage(monkeypatch):
    """List and bulk mail and Gmail's bulk tabs never reach a model; a no-reply sender or the Updates
    tab alone does (a sign-in code arrives that way), and so does a reply in a thread from any tab."""
    person = "Priya Raman <priya@corp.example>"
    mail = {
        "list": _message("list", {"From": person, "List-Unsubscribe": "<mailto:u@corp.example>"}),
        "bulk": _message("bulk", {"From": person, "Precedence": "bulk"}),
        "noreply": _message("noreply", {"From": "Shop <no-reply@shop.example>"}),
        "signin": _message("signin", {"From": "Google <no-reply@accounts.google.example>"},
                           labels=("INBOX", "CATEGORY_UPDATES")),
        "promo": _message("promo", {"From": person}, labels=("INBOX", "CATEGORY_PROMOTIONS")),
        "forum": _message("forum", {"From": person}, labels=("INBOX", "CATEGORY_FORUMS")),
        "reply": _message("reply", {"From": person, "In-Reply-To": "<a@corp.example>"},
                          labels=("INBOX", "CATEGORY_UPDATES")),
        "plain": _message("plain", {"From": person}),
    }

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        if request.tool == "GMAIL_LIST_HISTORY":
            return {"response": {"data": {"history": [{"id": str(n), "messagesAdded": [{"message": {"id": mid}}]}
                                                      for n, mid in enumerate(mail, 1)], "historyId": "9"}}}
        if request.tool == "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID":
            return {"response": {"data": mail[request.arguments["message_id"]]}}
        raise AssertionError(request.tool)

    monkeypatch.setattr(pull, "connector_read", read)
    queue.commit_tick("gmail", [], "0")
    pull.run_watch_tick(WatchAccount.parse("gmail"))
    assert {c.item_id for c in list_changes(None, limit=50)} == {"noreply", "signin", "reply", "plain"}
    sorted_in_code = [e for e in queue.events_since((hermes_now() - timedelta(hours=1)).isoformat())
                      if e["kind"] == queue.EVENT_SORTED_IN_CODE]
    assert [(e["account"], e["items"]) for e in sorted_in_code] == [("gmail", 4)]
