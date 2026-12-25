"""The adapters: what counts as new, and where the cursor stands after a read that could not finish."""

import json
import time
from datetime import UTC, datetime, timedelta

import pytest

from awareness import feeds
from tools.connectors.read import ConnectorReadError


def _reader(answer):
    """A ``Reader`` over *answer(tool, arguments)*."""
    read = feeds.Reader("app", None, lambda: False)
    return type("Scripted", (), {"__call__": lambda self, tool, **args: feeds._payload({"data": answer(tool, args)}),
                                 "data_use": read.data_use})()


def _kept(page):
    return [item.id for item in page.items if not item.skip]


def test_gmail_stops_the_cursor_before_a_message_it_could_not_read(apps):
    read = feeds.Reader("mcp:mail", None, lambda: False)
    apps.add("a")
    apps.add("b", broken=True)
    page = feeds.gmail(read, "0", 0.0)
    assert (_kept(page), page.cursor) == (["a"], "1")
    with pytest.raises(ConnectorReadError):
        feeds.gmail(read, "1", 0.0)


@pytest.mark.parametrize("wrote, kept", [(True, ["m"]), (False, [])])
def test_bulk_mail_is_kept_only_in_a_thread_the_user_wrote_in(wrote, kept):
    headers = [{"name": "List-Unsubscribe", "value": "<x>"}, {"name": "In-Reply-To", "value": "<y>"}]
    answers = {"GMAIL_LIST_HISTORY": {"historyId": "2", "history": [{"id": "2", "messagesAdded": [{"message": {"id": "m"}}]}]},
               "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID": {"labelIds": ["INBOX"], "threadId": "t", "payload": {"headers": headers}},
               "GMAIL_FETCH_MESSAGE_BY_THREAD_ID": {"messages": [{"labelIds": ["SENT"] if wrote else ["INBOX"]}]}}
    assert _kept(feeds.gmail(_reader(lambda tool, _: answers[tool]), "1", 0.0)) == kept


def test_an_expired_gmail_cursor_restarts_from_the_last_good_check():
    def answer(tool, args):
        if tool == "GMAIL_LIST_HISTORY":
            raise ConnectorReadError("PROVIDER_ERROR", "404 Requested entity was not found.")
        if tool == "GMAIL_GET_PROFILE":
            return {"historyId": "900"}
        assert args["query"] == "in:inbox after:1000"
        return {"messages": [{"messageId": "m", "labelIds": ["INBOX"], "subject": "s", "messageText": "t"}]}

    page = feeds.gmail(_reader(answer), "5", 1000.0)
    assert (_kept(page), page.cursor) == (["m"], "900")


def test_calendar_resumes_its_pages_and_ignores_a_mere_answer_to_an_invitation():
    start = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    event = {"id": "e", "sequence": 1, "status": "confirmed", "start": {"dateTime": start}, "summary": "Review",
             "organizer": {"email": "dana@acme.example"}}
    asked = []
    expired = None

    def answer(_tool, args):
        asked.append(args)
        number = int(args.get("pageToken") or 0)
        if number == expired:
            raise ConnectorReadError("PROVIDER_ERROR", "400 Invalid page token value.")
        rows = [{**event, "updated": f"2026-01-01T00:00:0{number % 10}Z"}, {**event, "id": f"own{number}", "organizer": {"self": True}}]
        return {"items": rows, **({"nextPageToken": str(number + 1)} if number < 6 else {})}

    first = feeds.googlecalendar(_reader(answer), feeds.googlecalendar(_reader(answer), None, 0.0).cursor, 0.0)
    assert len(set(_kept(first))) == 1  # every later copy only changed "updated"
    second = feeds.googlecalendar(_reader(answer), first.cursor, 0.0)
    assert "page" not in json.loads(second.cursor)
    assert asked[-1]["updatedMin"] == asked[1]["updatedMin"] and int(asked[-1]["pageToken"]) == 6
    expired = 5  # the page kept in the first cursor: the same question starts over instead of failing for good
    assert _kept(feeds.googlecalendar(_reader(answer), first.cursor, 0.0)) and asked[-1]["pageToken"] == "4"


def test_slack_rereads_a_little_for_late_messages_but_never_before_the_start():
    base = time.time()

    def message(age, **extra):
        return {"ts": f"{base - age:.6f}", "text": "hi", "username": "dana", "channel": {"id": "D1", "is_im": True}, **extra}

    listed = [message(100)]
    read = _reader(lambda _tool, _args: {"messages": {"matches": listed, "paging": {"pages": 1}}})
    cursor = feeds.slack(read, None, 0.0).cursor
    listed[:0] = [message(10), message(20, channel={"id": "C1", "name": "general"})]
    page = feeds.slack(read, cursor, 0.0)
    assert _kept(page) == [f"D1:{listed[0]['ts']}"]
    listed.insert(1, message(15))  # indexed late, older than the newest one seen
    assert len(_kept(feeds.slack(read, page.cursor, 0.0))) == 2
