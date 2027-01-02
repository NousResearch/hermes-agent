"""The adapters: what counts as new, and where the cursor stands after a read that could not finish."""

import json
import time
from datetime import UTC, datetime, timedelta

import pytest

from awareness import feeds
from tools.connectors.read import ConnectorReadError


def _reader(answer):
    """A ``Reader`` over *answer(tool, arguments)*."""
    return type("Scripted", (feeds.Reader,), {
        "__call__": lambda self, tool, **args: feeds._payload({"data": answer(tool, args)})})("app", None, lambda: False)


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


_GROUP = {"List-Id": "<inquiries.acme.example>", "Precedence": "list", "List-Unsubscribe": "<x>"}


@pytest.mark.parametrize("sender, label, headers, kept", [
    ("Dana <dana@acme.example>", "CATEGORY_FORUMS", _GROUP, ["m"]),  # a colleague, through the company's Google Group
    ("Lee <lee@customer.example>", "CATEGORY_FORUMS", _GROUP, ["m"]),
    ("Lee <lee@customer.example>", "CATEGORY_PERSONAL", {"List-Id": "<x.other.example>", "Precedence": "list"}, ["m"]),
    ("Status <alerts@host.example>", "CATEGORY_UPDATES", {}, ["m"]),  # Gmail files outage and payment alerts there
    ("News <news@shop.example>", "CATEGORY_UPDATES", {"List-Unsubscribe": "<x>"}, []),
    ("News <news@shop.example>", "CATEGORY_PROMOTIONS", {}, []),
    ("News <news@notacme.example>", "CATEGORY_UPDATES", {"Precedence": "bulk"}, [])])
def test_mail_through_a_group_of_the_users_own_domain_is_not_bulk(sender, label, headers, kept):
    sent = {"Delivered-To": "me@acme.example", **headers}
    mail = {"labelIds": ["INBOX", label], "sender": sender,
            "payload": {"headers": [{"name": name, "value": value} for name, value in sent.items()]}}
    answers = {"GMAIL_LIST_HISTORY": {"historyId": "2", "history": [{"id": "2", "messagesAdded": [{"message": {"id": "m"}}]}]},
               "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID": mail}
    assert _kept(feeds.gmail(_reader(lambda tool, _: answers[tool]), "1", 0.0)) == kept


@pytest.mark.parametrize("subject, text, kept", [
    ("482917 is your sign-in code", "This code expires in 10 minutes.", False),
    ("Your verification code", "G-731904. Don't share it with anyone.", False),
    ("Door", "The security code is 4821, it expires in a week. I'm outside! " + "See you. " * 80, True),
    ("Door", "I'm outside, the security code is 4821", True),
    ("New sign-in to your account", "Lagos, 2026. If you did not request this, secure your account.", True),
    ("Was this you?", "A security code was used to pay $2,480.00. If you didn't ask for it, call us.", True),
    ("Security alert: OTP disabled", "Two-factor OTP authentication was removed from your account on Jan 15, 2026. "
     "If you did not request this, secure your account immediately.", True),
    ("Was this you?", "A security code was used on card ending in 4242 to pay $2,480.00. If you didn't ask for it, call us.", True),
    ("Wire transfer verification code", "Verification code 847291 is valid for 15 minutes to confirm your $50,000 wire "
     "transfer. If you did not request this, freeze your account.", True),
    ("Your login code", "Enter this code to sign in: 482 917. It expires in 10 minutes.", False),
])
def test_only_a_sign_in_code_is_dropped_before_the_sorting(subject, text, kept):
    item = feeds._mail(_reader(lambda *_: {}), "m", {"labelIds": ["INBOX"], "subject": subject, "messageText": text})
    assert (item.skip, item.summary) == ("sign-in code", {}) if not kept else not item.skip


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


def test_mail_from_a_long_break_is_all_read_before_the_cursor_moves_on():
    """Gmail forgot the changes since the cursor; the mail received since fills more pages than one check reads."""
    total, stale = 180, set()

    def answer(tool, args):
        if tool == "GMAIL_LIST_HISTORY":
            if args["start_history_id"] != "900":
                raise ConnectorReadError("PROVIDER_ERROR", "404 Requested entity was not found.")
            return {"historyId": "901", "history": []}
        if tool == "GMAIL_GET_PROFILE":
            return {"historyId": "900"}
        assert args["query"] == "in:inbox after:1000"  # the same question on every check
        first = int(args.get("page_token") or 0)
        if first in stale:
            raise ConnectorReadError("PROVIDER_ERROR", "400 Invalid pageToken")
        rows = [{"messageId": f"m{n}", "labelIds": ["INBOX"]} for n in range(first, min(first + args["max_results"], total))]
        return {"messages": rows, **({"nextPageToken": str(first + len(rows))} if first + len(rows) < total else {})}

    first = feeds.gmail(_reader(answer), "5", 1000.0)
    second = feeds.gmail(_reader(answer), first.cursor, 2000.0)
    assert 0 < len(first.items) < total
    assert {*_kept(first), *_kept(second)} == {f"m{n}" for n in range(total)}
    assert feeds.gmail(_reader(answer), second.cursor, 3000.0).cursor == "901"
    stale.add(len(first.items))  # the kept page expired: ask again from the first page
    assert "m0" in _kept(feeds.gmail(_reader(answer), first.cursor, 2000.0))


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


def test_a_cancelled_occurrence_names_its_meeting_and_the_users_own_is_dropped():
    """Google sends such an occurrence with no title and no organizer; both are on the series."""
    begins = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    series = {"mine": {"summary": "Gym", "organizer": {"self": True}},
              "dana": {"summary": "Budget review", "organizer": {"email": "dana@acme.example"}}}
    asked = []

    def answer(tool, args):
        if tool == "GOOGLECALENDAR_EVENTS_GET":
            asked.append(args)
            if args["event_id"] not in series:
                raise ConnectorReadError("PROVIDER_ERROR", "404 notFound")
            return {"id": args["event_id"], **series[args["event_id"]]}
        return {"items": [{"id": f"{name}_{n}", "status": "cancelled", "recurringEventId": name,
                           "originalStartTime": {"dateTime": begins}} for name in ("mine", "dana", "gone") for n in (1, 2)]}

    page = feeds.googlecalendar(_reader(answer), json.dumps({"floor": begins, "since": begins}), 0.0)
    told = [item.summary for item in page.items if not item.skip]
    assert [(row["subject"], row["from"], row["change"], row["starts"]) for row in told] == [
        ("Budget review", "dana@acme.example", "cancelled", begins)] * 2
    assert len(asked) == 3  # one lookup per series


def test_a_cancelled_meeting_is_not_dropped_because_its_series_could_not_be_read_just_then():
    begins = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    down = [ConnectorReadError("PROVIDER_ERROR", "503 The service is currently unavailable.")]

    def answer(tool, _args):
        if tool == "GOOGLECALENDAR_EVENTS_GET":
            if down:
                raise down[0]
            return {"id": "dana", "summary": "Budget review", "organizer": {"email": "dana@acme.example"}}
        return {"items": [{"id": "dana_1", "status": "cancelled", "recurringEventId": "dana",
                           "originalStartTime": {"dateTime": begins}}]}

    cursor = json.dumps({"floor": begins, "since": begins})
    with pytest.raises(ConnectorReadError):  # the cursor stays, so the next check reads it again
        feeds.googlecalendar(_reader(answer), cursor, 0.0)
    down[0] = ConnectorReadError("NOT_READ_ONLY", "not marked as read-only")  # no later try can help: do not hold back the rest
    assert _kept(feeds.googlecalendar(_reader(answer), cursor, 0.0)) == []
    down.clear()
    assert [item.summary["subject"] for item in feeds.googlecalendar(_reader(answer), cursor, 0.0).items] == ["Budget review"]


def test_a_new_room_or_link_is_a_change():
    begins = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    event = {"id": "e", "sequence": 1, "status": "confirmed", "start": {"dateTime": begins}, "summary": "Review",
             "organizer": {"email": "dana@acme.example"}}
    versions = [event, {**event, "location": "Room 4"}, {**event, "description": "Join: https://meet.example/x"}]
    answered = {**event, "updated": "2026-01-01T00:00:00Z", "attendees": [{"self": True, "responseStatus": "accepted"}]}
    cursor = json.dumps({"floor": begins, "since": begins})
    ids = [feeds.googlecalendar(_reader(lambda *_, row=row: {"items": [row]}), cursor, 0.0).items[0].id
           for row in [*versions, answered]]
    assert len(set(ids[:3])) == 3 and ids[3] == ids[0]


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


def test_slack_stops_listing_an_old_message_before_its_row_is_dropped():
    """A told item's row lives a week; a quiet workspace must not list it as new after that."""
    base = time.time()
    old = {"ts": f"{base - 5 * 86400:.6f}", "text": "hi", "channel": {"id": "D1", "is_im": True}}
    read = _reader(lambda _tool, _args: {"messages": {"matches": [old], "paging": {"pages": 1}}})
    page = feeds.slack(read, f"{base - 9 * 86400:.6f} {base - 9 * 86400:.6f}", 0.0)
    assert len(_kept(page)) == 1
    assert _kept(feeds.slack(read, page.cursor, 0.0)) == []


def test_slack_reads_a_whole_backlog_over_several_checks():
    base = time.time()
    listed = []
    read = _reader(lambda _tool, args: {"messages": {
        "matches": listed[(args["page"] - 1) * args["count"]:args["page"] * args["count"]],
        "paging": {"pages": -(-len(listed) // args["count"])}}})

    def message(number):
        return {"ts": f"{base + 3 * number:.6f}", "text": "hi", "channel": {"id": "D1", "is_im": True}}

    listed[:] = [message(0)]
    cursor, seen = feeds.slack(read, None, 0.0).cursor, set()
    listed[:] = [message(number) for number in range(1150, -1, -1)]
    for check in range(4):
        page = feeds.slack(read, cursor, 0.0)
        cursor = page.cursor
        seen.update(_kept(page))
        listed.insert(0, message(1151 + check))  # still arriving meanwhile
    assert seen == {f"D1:{message(number)['ts']}" for number in range(1, 1154)}


@pytest.mark.parametrize("lines, expected", [
    (["mx.google.com; spf=pass smtp.mailfrom=a.example; dmarc=pass (p=REJECT) header.from=bank.example"], "verified bank.example"),
    (["mx.google.com; dmarc=fail (p=NONE) header.from=bank.example", "mx.google.com; dmarc=pass header.from=bank.example"],
     "failed: may be forged"),
    (["mx.evil.example; dmarc=pass header.from=bank.example"], "not checked"), ([], "not checked"),
    # Google repeats the sender's own text in the SPF and DKIM parts.
    *(([f"mx.google.com; {echo}; dmarc=fail (p=REJECT) header.from=bank.example"], "failed: may be forged") for echo in (
        "spf=pass smtp.mailfrom=dmarc=pass@evil.example", "dkim=pass header.i=@evil.example header.s=dmarc=pass",
        "spf=pass (domain of x (y); dmarc=pass header.from=bank.example) smtp.mailfrom=evil.example",
        'spf=pass smtp.mailfrom="a; dmarc=pass header.from=bank.example"@evil.example')),
    (["mx.google.com; spf=pass (domain of a); dmarc=pass header.from=bank.example (@evil.example permitted)"
      " smtp.mailfrom=a); dmarc=pass header.from=bank.example (@evil.example"], "not checked"),
    (["mx.google.com; spf=none; dmarc=temperror header.from=bank.example"], "not checked")])
def test_only_googles_own_result_verifies_a_sender(lines, expected):
    """Anyone can put an Authentication-Results line in a mail; Google adds its own above them."""
    headers = [{"name": "Authentication-Results", "value": line} for line in lines]
    assert feeds.sender_check({"payload": {"headers": headers}}) == expected


def test_history_pages_without_a_new_mail_do_not_keep_gmail_at_the_same_place():
    """Thousands of archived mails can fill more pages than one read takes."""
    def answer(tool, args):
        if tool == "GMAIL_LIST_HISTORY":
            return {"history": [], "nextPageToken": "more", "historyId": "900"}
        if tool == "GMAIL_GET_PROFILE":
            return {"historyId": "900"}
        assert args["query"] == "in:inbox after:1000"
        return {"messages": [{"messageId": "new", "labelIds": ["INBOX"], "subject": "Hi", "messageText": "hello"}]}

    page = feeds.gmail(_reader(answer), "1", 1000.0)
    assert ([item.id for item in page.items], page.cursor, page.rest) == (["new"], "900", "")
