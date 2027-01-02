"""Reading what is new in one account: an adapter each for Gmail, Google Calendar and Slack.

An adapter takes a reader, the saved cursor and when the account was last read, and returns the new items with
the cursor after them. No cursor yet: it records where the account stands now and returns nothing older. Reads
go through ``read_connector`` (tools their source labels read-only, on the one watched account); an MCP server
offering the same feed tools uses the same adapters.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from email.utils import parseaddr
from typing import Any, Callable, Mapping, Optional

from tools.connectors.read import ConnectorReadError, read_connector

BODY_CHARS = 1500
_READ_TIMEOUT = 45.0
_MAX_PAGES = 5
_MAX_MESSAGES = 25  # full messages read per check; the cursor waits for the rest
# Google's own wording for a cursor older than the changes it keeps, and for a message deleted meanwhile.
_GONE = re.compile(r"\bnotFound\b|Requested entity was not found|updatedMinTooLongAgo|minimum modification time lies")


@dataclass(frozen=True)
class Item:
    id: str
    summary: dict[str, str]
    skip: str = ""  # why the code filter dropped it; kept as an id only, so it is not read twice
    at: Optional[float] = None
    unread: bool = False  # Hermes gave up on it: goes into the summary unsorted


@dataclass
class Page:
    items: list[Item]
    cursor: str
    app: str = ""
    data_use: set[str] = field(default_factory=set)
    rest: str = ""  # what this read left: "now" (go on at once) or "later" (it could not be read yet)


def _payload(data: Any) -> dict[str, Any]:
    """The app's own answer: hosted results nest it in ``data``, an MCP result carries it as JSON text."""
    if isinstance(data, Mapping) and isinstance(data.get("content"), list):
        structured = data.get("structuredContent")
        text = structured.get("result") if isinstance(structured, Mapping) else None
        if structured and not isinstance(text, str):
            data = structured
        else:
            text = text or "".join(str(block.get("text") or "") for block in data["content"])
            try:
                data = json.loads(text)
            except ValueError:
                raise ConnectorReadError("INVALID_RESPONSE", "The app's answer could not be read.") from None
    while isinstance(data, Mapping) and isinstance(data.get("data"), Mapping):
        data = data["data"]
    return dict(data) if isinstance(data, Mapping) else {}


class Reader:
    """Calls one account's read tools until *stop* says the check is over. *give_up*: the item the cursor stands at has
    failed for long, so it is passed over if it still cannot be read, or nothing after it is ever read."""

    def __init__(self, source: str, connection_id: Optional[str], stop: Callable[[], bool], give_up: bool = False) -> None:
        self.source, self.connection_id, self.stop, self.give_up = source, connection_id, stop, give_up
        self.item_failed = False  # the app answers, but not for one item
        self.data_use: set[str] = set()

    def __call__(self, tool: str, **arguments: Any) -> dict[str, Any]:
        if self.stop():
            raise ConnectorReadError("TIMEOUT", "The check ran out of time.")
        result = read_connector(self.source, tool, {k: v for k, v in arguments.items() if v is not None},
                                timeout=_READ_TIMEOUT, account=self.connection_id)
        self.data_use.update(result.get("data_use") or ())
        return _payload(result["data"])

    def passes_over(self, exc: ConnectorReadError) -> bool:
        """Whether the item that failed with *exc* is given up."""
        self.item_failed = not exc.sign_in and not self.stop()
        return self.give_up and self.item_failed


def _list(value: Any) -> list[dict[str, Any]]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _epoch(value: Any) -> Optional[float]:
    """Epoch milliseconds, epoch seconds or ISO 8601, as epoch seconds."""
    try:
        number = float(value)
        return number / 1000 if number > 1e11 else number
    except (TypeError, ValueError):
        pass
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return (parsed if parsed.tzinfo else parsed.astimezone()).timestamp()


# --- Gmail ---------------------------------------------------------------------------------------

_OWN_LABELS = {"SENT": "own mail", "DRAFT": "draft", "SPAM": "spam", "TRASH": "trash"}
# Not CATEGORY_UPDATES: Gmail files outage, payment and signing mails there too.
_BULK_LABELS = {"CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL", "CATEGORY_FORUMS"}
# Where a reply's quoted history or a signature starts: the sender's own words end there.
_QUOTED = re.compile(r"^(on .{4,200} wrote:|-{2,} ?original message ?-{2,}|_{8,}|sent from my .+|-- ?)$", re.IGNORECASE)


def clean_body(text: str) -> str:
    """The message's own words: markup, quoted history and signature cut, whitespace folded, bounded."""
    if re.search(r"</?(html|body|div|p|br|table)\b", text, re.IGNORECASE):
        text = re.sub(r"(?is)<(script|style|head)\b.*?</\1>", " ", text)
        text = re.sub(r"<[^>]{0,2000}>", "\n", text)
    kept: list[str] = []
    for line in text.splitlines():
        if _QUOTED.match(line.strip()):
            break
        if not line.lstrip().startswith(">"):
            kept.append(line)
    folded = " ".join(" ".join(kept).split())
    return folded if len(folded) <= BODY_CHARS else folded[:BODY_CHARS].rsplit(" ", 1)[0] + " ..."


def _is_bulk(labels: list[str], headers: Mapping[str, str], sender: str, mailbox: str) -> bool:
    """Newsletters and the like. A Google Group adds list headers to every mail, a colleague's too: nothing from the
    domain of *mailbox* or one of its groups is bulk, and ``List-Id`` or ``Precedence: list`` alone say nothing."""
    own = mailbox.rpartition("@")[2].strip().lower()
    origins = (parseaddr(sender)[1].rpartition("@")[2], headers.get("list-id", "").rpartition("<")[2].strip("<> "))
    if own and any(f".{origin.lower()}".endswith(f".{own}") for origin in origins):
        return False
    return (not _BULK_LABELS.isdisjoint(labels) or "list-unsubscribe" in headers
            or headers.get("precedence", "").strip().lower() in ("bulk", "junk"))


# A one-time code is only of use where it was asked for, and is no model's business. All three must be there, the
# number right beside the word for it, so a person's "the door code is 4821" and a warning that holds a year or a
# card number still get sorted. So does a code that moves money: it can be the only sign of a theft.
_CODE = re.compile(r"\b(?:(?:sign|log)[- ]?in|verification|one[- ]time|authentication|security) (?:pass)?code\b"
                   r"|\bone[- ]time pass(?:word|code)\b|\bOTP\b", re.IGNORECASE)
_DIGITS = r"(?<![\w$€£.,-])(?:[A-Z]{1,3}-)?\d(?:[ -]?\d){3,7}(?![\w,-]|\.\d)"
_CODE_VALUE = re.compile(rf"\b(?:(?:pass)?code|password|OTP)\b(?: (?:to|for) [\w ]{{1,30}}?)?(?: is)?[\s:.]*{_DIGITS}"
                         rf"|{_DIGITS} (?:is|as) your\b", re.IGNORECASE)
_CODE_TERMS = re.compile(r"\b(?:expires? in|valid for|(?:did not|didn[’']t) (?:request|ask for|try to)"
                         r"|(?:do not|don[’']t|never) share)\b", re.IGNORECASE)
_MOVES_MONEY = re.compile(r"\b(?:wire|transfer|payment|purchase|transaction)\b", re.IGNORECASE)
_CODE_MAIL_CHARS = 600


def _is_code_mail(subject: str, text: str) -> bool:
    both = f"{subject}\n{text}"
    return len(text) <= _CODE_MAIL_CHARS and not _MOVES_MONEY.search(both) and all(
        part.search(both) for part in (_CODE, _CODE_VALUE, _CODE_TERMS))


def _user_wrote_in(read: Reader, thread_id: str) -> bool:
    try:
        thread = read("GMAIL_FETCH_MESSAGE_BY_THREAD_ID", user_id="me", thread_id=thread_id)
    except ConnectorReadError as exc:
        return exc.code != "TOOL_NOT_FOUND"  # unknown: let the sorting see it rather than drop it
    return any("SENT" in (message.get("labelIds") or ()) for message in _list(thread.get("messages")))


_RESULT_CHARS = 4000
_DMARC = re.compile(r"\s*dmarc=(\w+)", re.IGNORECASE)
_DOMAIN = re.compile(r"\bheader\.from=([\w.-]+)", re.IGNORECASE)


def _clauses(result: str) -> list[str]:
    """An Authentication-Results value split at ``;``, without quoted text and comments: Google repeats the sender's
    own words there. Empty when they cannot be told apart."""
    result = re.sub(r'"[^"]*"', "", re.sub(r"\\.", "", result)) if len(result) <= _RESULT_CHARS else "("
    left = 1
    while left:  # innermost first, so nested comments go too
        result, left = re.subn(r"\([^()]*\)", " ", result)
    return [] if re.search(r'["()]', result) else result.split(";")


def sender_check(mail: Mapping[str, Any]) -> str:
    """Google's own DMARC result. Google writes it above everything the sender sent, so only the first line counts:
    a sender can add more, also in Google's name. No clear result is never a pass."""
    first = next((str(h.get("value", "")) for h in _list(_dict(mail.get("payload")).get("headers"))
                  if str(h.get("name", "")).lower() == "authentication-results"), "")
    server, *clauses = _clauses(first) or [""]
    if server.strip().lower() != "mx.google.com":
        return "not checked"
    results = [(found[1].lower(), clause) for clause in clauses if (found := _DMARC.match(clause))]
    if any(result == "fail" for result, _ in results):
        return "failed: may be forged"
    if first.lower().count("dmarc=") != 1 or not results or results[0][0] != "pass":  # twice: one is the sender's text
        return "not checked"
    domain = _DOMAIN.search(results[0][1])
    return f"verified {domain[1] if domain else ''}".strip()


def _mail(read: Reader, message_id: str, mail: Mapping[str, Any]) -> Item:
    labels = [str(label) for label in mail.get("labelIds") or ()]
    if own := next((reason for label, reason in _OWN_LABELS.items() if label in labels), None):
        return Item(message_id, {}, skip=own)
    sent = [(str(h.get("name", "")).lower(), str(h.get("value", "")))
            for h in _list(_dict(mail.get("payload")).get("headers"))]
    headers = dict(sent)
    sender = str(mail.get("sender") or headers.get("from") or "")
    mailbox = next((value for name, value in sent if name == "delivered-to"), "")  # the first one is Gmail's own
    if _is_bulk(labels, headers, sender, mailbox) and not (
            headers.get("in-reply-to") and _user_wrote_in(read, str(mail.get("threadId") or ""))):
        return Item(message_id, {}, skip="newsletter or bulk mail")
    text = clean_body(str(mail.get("messageText") or mail.get("snippet") or _dict(mail.get("preview")).get("body") or ""))
    subject = str(mail.get("subject") or headers.get("subject") or "")[:200]
    if _is_code_mail(subject, text):
        return Item(message_id, {}, skip="sign-in code")
    return Item(message_id, {
        "from": sender[:200],
        "sender_check": sender_check(mail),
        "subject": subject, "text": text}, at=_epoch(mail.get("internalDate") or mail.get("messageTimestamp")))


def _read_mail(read: Reader, message_id: str, listed: Mapping[str, Any]) -> Item:
    if any(label in _OWN_LABELS for label in listed.get("labelIds") or ()):
        return _mail(read, message_id, listed)
    try:
        return _mail(read, message_id, read("GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID", user_id="me", message_id=message_id,
                                            format="full"))
    except ConnectorReadError as exc:
        if _GONE.search(str(exc)):
            return Item(message_id, {}, skip="deleted")
        if read.passes_over(exc):
            return Item(message_id, {"subject": "(a mail Hermes could not read)",
                                     "text": "Reading it failed again and again for at least an hour."}, unread=True)
        raise


def _mailbox_position(read: Reader) -> str:
    history_id = read("GMAIL_GET_PROFILE", user_id="me").get("historyId")
    if not history_id:
        raise ConnectorReadError("INVALID_RESPONSE", "Gmail did not say where the mailbox stands.")
    return str(history_id)


def _mail_since(read: Reader, state: dict[str, Any]) -> Page:
    """Gmail no longer keeps the changes after the cursor: read the mail received since the last good check
    (``query``), over several checks if need be, then go on from where the mailbox stood at the start (``then``)."""
    items: list[Item] = []
    token = state.get("page")
    for _ in range(_MAX_PAGES):
        try:
            found = read("GMAIL_FETCH_EMAILS", user_id="me", query=state["query"], max_results=_MAX_MESSAGES,
                         include_payload=True, page_token=token)
        except ConnectorReadError:
            if token and token == state.pop("page", None):  # a kept page may expire: ask again from the first
                return _mail_since(read, state)
            raise
        items += [_mail(read, str(m.get("messageId") or m.get("id")), m) for m in _list(found.get("messages"))]
        token = found.get("nextPageToken")
        if not token:
            return Page(items, state["then"])
    return Page(items, json.dumps({**state, "page": token}), rest="now")


def gmail(read: Reader, cursor: Optional[str], since: float) -> Page:
    if cursor is None:
        return Page([], _mailbox_position(read))
    if cursor.startswith("{"):
        return _mail_since(read, json.loads(cursor))
    records: list[dict[str, Any]] = []
    token, latest = None, cursor
    for _ in range(_MAX_PAGES):
        try:
            page = read("GMAIL_LIST_HISTORY", user_id="me", start_history_id=cursor, history_types=["messageAdded"],
                        max_results=100, page_token=token)
        except ConnectorReadError as exc:
            if _GONE.search(str(exc)):
                return _mail_since(read, {"query": f"in:inbox after:{int(since)}", "then": _mailbox_position(read)})
            raise
        records += _list(page.get("history"))
        token = page.get("nextPageToken")
        if not token:
            latest = str(page.get("historyId") or cursor)
            break
    if token and not records:  # only other changes, such as archiving: read by date, or the next read ends here again
        return _mail_since(read, {"query": f"in:inbox after:{int(since)}", "then": _mailbox_position(read)})
    items: dict[str, Item] = {}
    done = cursor
    for record in records:  # oldest first: the cursor only passes a record whose messages were all read
        try:
            for message in (_dict(added.get("message")) for added in _list(record.get("messagesAdded"))):
                message_id = str(message.get("id") or "")
                if message_id and message_id not in items:
                    items[message_id] = _read_mail(read, message_id, message)
        except ConnectorReadError:
            if done == cursor:
                raise
            return Page(list(items.values()), done, rest="later")
        done = str(record.get("id") or done)
        read.give_up = False  # the next one has not failed for long yet
        if len(items) >= _MAX_MESSAGES and record is not records[-1]:
            return Page(list(items.values()), done, rest="now")
    return Page(list(items.values()), done if token else latest, rest="now" if token else "")


# --- Google Calendar -----------------------------------------------------------------------------

_REFUSED = {"TOOL_NOT_FOUND", "NOT_READ_ONLY", "PAID_TOOL"}  # asking again changes nothing
_CLOCK_SLACK = timedelta(minutes=5)  # this computer's clock against Google's; repeats are dropped by item id


def _event(event: Mapping[str, Any], now: datetime) -> Optional[Item]:
    start, original = _dict(event.get("start")), _dict(event.get("originalStartTime"))
    begins = str(start.get("dateTime") or start.get("date") or original.get("dateTime") or original.get("date") or "")
    status = str(event.get("status") or "")
    # An answer to an invitation changes none of these, so it is not a new change.
    told = "" if status == "cancelled" else json.dumps([event.get(key) for key in ("summary", "location", "description")])
    item_id = (f"{event.get('id')}:{event.get('sequence', 0)}:{begins}:{status}:"
               f"{hashlib.sha256(told.encode()).hexdigest()[:12]}")
    organizer = _dict(event.get("organizer"))
    if organizer.get("self") or _dict(event.get("creator")).get("self"):
        return Item(item_id, {}, skip="own event")
    if status == "cancelled" and not organizer and not event.get("summary"):
        return Item(item_id, {}, skip="cancelled, without details")
    if not begins and status != "cancelled":
        return None
    end = _dict(event.get("end"))
    ends = _epoch(end.get("dateTime") or end.get("date") or begins)
    if ends is not None and ends < now.timestamp() and not event.get("recurrence"):
        return Item(item_id, {}, skip="past event")
    return Item(item_id, {
        "from": str(organizer.get("displayName") or organizer.get("email") or "")[:200],
        "subject": str(event.get("summary") or "(no title)")[:200],
        "change": "cancelled" if status == "cancelled" else "new or changed",
        "starts": begins, "where": str(event.get("location") or "")[:200],
        "text": clean_body(str(event.get("description") or ""))}, at=_epoch(event.get("updated")))


def _with_series(read: Reader, event: dict[str, Any], known: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Google sends a cancelled occurrence without title or organizer: take them from its series."""
    series_id = str(event.get("recurringEventId") or "")
    if event.get("status") != "cancelled" or not series_id or event.get("summary") or event.get("organizer"):
        return event
    if series_id not in known:
        try:
            known[series_id] = read("GOOGLECALENDAR_EVENTS_GET", calendar_id="primary", event_id=series_id)
        except ConnectorReadError as exc:
            if exc.code not in _REFUSED and not _GONE.search(str(exc)) and not read.passes_over(exc):
                raise  # without its series the cancellation would be dropped: read it again next time
            known[series_id] = {}
    return {**{key: known[series_id].get(key) for key in ("summary", "organizer", "creator", "location")}, **event}


def googlecalendar(read: Reader, cursor: Optional[str], since: float) -> Page:
    """Every event edited since the cursor, unexpanded: a series is one item, however long it runs."""
    now = datetime.now(UTC)
    state: dict[str, Any] = json.loads(cursor) if cursor else {"floor": _iso(now), "since": _iso(now)}
    query = state.get("query") or {
        "calendarId": "primary", "singleEvents": False, "showDeleted": True, "maxResults": 100 if cursor else 1,
        "updatedMin": max(state["floor"], _iso(datetime.fromisoformat(state["since"]) - _CLOCK_SLACK))}
    started, token = state.get("started") or _iso(now), state.get("page")
    items: list[Item] = []
    series: dict[str, dict[str, Any]] = {}
    for _ in range(_MAX_PAGES):
        try:
            page = read("GOOGLECALENDAR_EVENTS_LIST", **query, pageToken=token)
        except ConnectorReadError as exc:
            if token and token == state.pop("page", None):  # a kept page may expire: ask again from the first
                return googlecalendar(read, json.dumps(state), since)
            if not _GONE.search(str(exc)) or state.get("restarted"):
                raise
            week_ago = _iso(now - timedelta(days=7))  # changes before it are no longer kept
            return googlecalendar(read, json.dumps({"floor": week_ago, "since": week_ago, "restarted": True}), since)
        if not cursor:
            return Page([], json.dumps(state))
        items += [item for event in _list(page.get("items")) if (item := _event(_with_series(read, event, series), now))]
        token = page.get("nextPageToken")
        if not token:
            return Page(items, json.dumps({"floor": state["floor"], "since": started}))
    # More pages than one check reads: the next one goes on with the same question.
    return Page(items, json.dumps({**state, "query": query, "page": token, "started": started}), rest="now")


# --- Slack ---------------------------------------------------------------------------------------

_INDEX_LAG = 600.0  # Slack's search may list a message minutes after it was sent
_LOOK_BACK = 86400.0  # never further than this, so a told message is not listed again once its row is dropped


def _slack_page(read: Reader, number: int, size: int) -> tuple[list[dict[str, Any]], int]:
    found = _dict(read("SLACK_SEARCH_MESSAGES", query="to:me", sort="timestamp", sort_dir="desc", count=size,
                       page=number).get("messages"))
    return _list(found.get("matches")), int(_dict(found.get("paging")).get("pages") or 1)


def _slack_cursor(floor: float, newest: float) -> str:
    return f"{floor:.6f} {max(newest, time.time() - _LOOK_BACK):.6f}"


def slack(read: Reader, cursor: Optional[str], since: float) -> Page:
    """Slack's ``to:me`` search, newest first: direct messages and mentions, never the user's own."""
    if cursor is None:
        newest = _slack_page(read, 1, 1)[0]
        start = float(newest[0].get("ts") or 0) if newest else time.time()
        return Page([], f"{start:.6f} {start:.6f}")
    # "<start> <newest seen>", plus "<page> <newest of this backlog>" while a backlog takes several checks.
    floor, last, *backlog = (float(part) for part in cursor.split())
    after = max(floor, last - _INDEX_LAG)
    items: list[Item] = []
    first, newest_seen = (int(backlog[0]), backlog[1]) if backlog else (1, last)
    # New messages push the older ones to later pages, so going on from the last page read skips none.
    for number in range(first, first + _MAX_PAGES):
        matches, pages = _slack_page(read, number, 100)
        for match in matches:
            ts, channel = float(match.get("ts") or 0), _dict(match.get("channel"))
            if ts <= after:
                return Page(items, _slack_cursor(floor, newest_seen))
            newest_seen = max(newest_seen, ts)
            direct = bool(channel.get("is_im") or channel.get("is_mpim"))
            text = str(match.get("text") or "")
            items.append(Item(f"{channel.get('id')}:{match.get('ts')}", {
                "from": str(match.get("username") or match.get("user") or "")[:200],
                "where": "direct message" if direct else f"#{channel.get('name') or ''}"[:200],
                "text": clean_body(text)}, skip="" if direct or "<@" in text else "not to the user", at=ts))
        if number >= pages:
            return Page(items, _slack_cursor(floor, newest_seen))
    return Page(items, f"{floor:.6f} {last:.6f} {number} {newest_seen:.6f}", rest="now")


FEEDS: Mapping[str, Callable[[Reader, Optional[str], float], Page]] = {
    "gmail": gmail, "googlecalendar": googlecalendar, "slack": slack}


def poll(read: Reader, app: Optional[str], cursor: Optional[str], since: float) -> Page:
    """What is new, or :class:`ConnectorReadError`. ``app`` None: an MCP server not read before, whose tools
    tell which app it is."""
    for name in (app,) if app else FEEDS:
        try:
            page = FEEDS[name](read, cursor, since)
        except ConnectorReadError as exc:
            if app is None and exc.code == "TOOL_NOT_FOUND":
                continue
            raise
        page.app, page.data_use = name, read.data_use
        return page
    raise ConnectorReadError("NO_FEED", "This MCP server has no mail, calendar or chat tools Hermes can watch.")
