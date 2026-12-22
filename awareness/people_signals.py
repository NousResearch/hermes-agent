"""Reading the signals ``awareness.people`` and ``awareness.rhythm`` score from, through the
watchers' own read path (``connector_read``, read-only tools on the allowlist), at no model cost.

- Gmail: the user's SENT mail (90 days): recipients, when, and how long after the person's own mail
  in the same thread the reply went; their INBOX mail's STARRED / IMPORTANT labels.
- Calendar: attendees of the user's 1:1s and recurring meetings (the last 4 weeks and the next 2
  days), and today's and tomorrow's events for triage's "about you" block.
- Slack: the DM partners of the user's own messages (``from:me``).
- state.db: when the user's own Hermes sessions started and were last active.

``refresh`` runs once per Awareness tick: a full rebuild when the last one is a day old (an hour
after a failed one), then the reactions to earlier wakes. A watched account that cannot be read is
skipped; nothing here ever fails the tick.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from email.utils import getaddresses, parseaddr, parsedate_to_datetime
from typing import Any, Callable, Mapping, Optional, Sequence

from awareness import people, queue, rhythm
from awareness.consent import WatchAccount, watched_accounts
from awareness.people import Signals, clean_name
from awareness.watchers import path_get, path_values
from persistence.conversation.sessions import SessionWindow

__all__ = ["Collected", "collect", "interactive_times", "is_interactive", "refresh", "sent_from_watcher"]

logger = logging.getLogger(__name__)

REBUILD_EVERY = timedelta(hours=24)
RETRY_AFTER = timedelta(hours=1)
MAIL_DAYS, MEETING_DAYS, ACTIVITY_DAYS = 90, 28, 30
_PAGES = 3
_SLACK_ID = re.compile(r"^[UW][A-Z0-9]{2,}$")

Read = Callable[[str, Mapping[str, Any]], Any]


@dataclass
class Collected:
    found: dict[str, tuple[str, Signals]] = field(default_factory=dict)
    moments: list[tuple[datetime, str]] = field(default_factory=list)  # (local time, source)
    # {"start", "title", "account", "id", "updated"}: an event id is scoped to its calendar, so each
    # entry names the account it was read from (``triage._agenda`` matches on both).
    agenda: list[dict[str, str]] = field(default_factory=list)
    account: str = ""  # the key of the account being read: what its agenda entries are tagged with
    # Accounts whose watch ended (or watcher paused) while they were read: read no further, and the
    # rebuild that read them publishes nothing (``pull.WatchEnded``).
    cut: set[str] = field(default_factory=set)

    def add(self, person_id: str, name: str, signals: Signals) -> None:
        person_id = person_id.strip().lower()
        if not person_id:
            return
        old_name, old = self.found.get(person_id, ("", Signals()))
        self.found[person_id] = (old_name or name, old.merge(signals))


def _when(value: Any, zone: Any) -> Optional[datetime]:
    """An ISO stamp, epoch milliseconds, epoch seconds or an RFC 2822 date, in ``zone``."""
    if value in (None, ""):
        return None
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        number = None
    try:
        if number is not None:
            moment = datetime.fromtimestamp(number / 1000 if number > 1e11 else number, zone)
        elif "T" in text or text[:4].isdigit():
            moment = datetime.fromisoformat(text)
        else:
            moment = parsedate_to_datetime(text)
    except (TypeError, ValueError, OverflowError):
        return None
    return (moment if moment.tzinfo else moment.replace(tzinfo=zone)).astimezone(zone)


def _header(message: Mapping[str, Any], name: str) -> str:
    return str(path_get(message, ("payload", "headers", {"name": name}, "value")) or "")


@dataclass(frozen=True)
class _Mail:
    thread: str
    at: datetime
    sender: str  # lowercase address
    recipients: tuple[tuple[str, str], ...]  # (name, lowercase address)
    labels: frozenset[str]


def _mail(message: Mapping[str, Any], zone: Any) -> Optional[_Mail]:
    at = _when(message.get("messageTimestamp") or message.get("internalDate") or _header(message, "Date"), zone)
    if at is None:
        return None
    sender = parseaddr(str(message.get("sender") or _header(message, "From")))[1].strip().lower()
    to = ",".join(str(v) for v in (message.get("to"), _header(message, "To"), _header(message, "Cc")) if v)
    recipients = tuple((clean_name(n), a.strip().lower()) for n, a in getaddresses([to]) if a.count("@") == 1)
    labels = message.get("labelIds")
    return _Mail(thread=str(message.get("threadId") or message.get("messageId") or message.get("id") or ""), at=at,
                 sender=sender, recipients=recipients,
                 labels=frozenset(str(x) for x in labels) if isinstance(labels, list) else frozenset())


def _messages(read: Read, label: str, zone: Any) -> list[_Mail]:
    found: list[_Mail] = []
    page: Optional[str] = None
    for _ in range(_PAGES):
        args: dict[str, Any] = {"user_id": "me", "label_ids": [label], "query": f"newer_than:{MAIL_DAYS}d",
                                "max_results": 100, "include_payload": False}
        if page:
            args["page_token"] = page
        response = read("GMAIL_FETCH_EMAILS", args)
        found.extend(m for m in (_mail(x, zone) for x in path_values(response, ("messages", "*"))
                                 if isinstance(x, Mapping)) if m is not None)
        page = path_get(response, ("nextPageToken",))
        if not page:
            break
    return found


def _gmail(read: Read, now: datetime, out: Collected) -> None:
    zone = now.tzinfo
    sent, inbox = _messages(read, "SENT", zone), _messages(read, "INBOX", zone)
    me = {m.sender for m in sent if m.sender}
    by_thread: dict[str, list[_Mail]] = {}
    for mail in inbox:
        by_thread.setdefault(mail.thread, []).append(mail)
        flagged = Signals(starred=int("STARRED" in mail.labels), important=int("IMPORTANT" in mail.labels))
        if mail.sender and mail.sender not in me and (flagged.starred or flagged.important):
            out.add(mail.sender, "", flagged)
    for mail in sent:
        out.moments.append((mail.at, "mail"))
        recipients = [(n, a) for n, a in mail.recipients if a not in me]
        targets = {a for _, a in recipients}
        answered = max((m for m in by_thread.get(mail.thread, ()) if m.at < mail.at and m.sender in targets),
                       key=lambda m: m.at, default=None)
        for name, address in recipients:
            latency = [(mail.at - answered.at).total_seconds()] if answered and answered.sender == address else []
            out.add(address, name, Signals(sent=1, last_sent=mail.at.timestamp(), latencies=latency))


def _calendar(read: Read, now: datetime, out: Collected) -> None:
    page: Optional[str] = None
    one_on_one: dict[str, set[str]] = {}
    series: dict[str, set[str]] = {}
    names: dict[str, str] = {}
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for _ in range(_PAGES):
        args: dict[str, Any] = {"calendarId": "primary", "timeMin": (now - timedelta(days=MEETING_DAYS)).isoformat(),
                                "timeMax": (today + timedelta(days=2)).isoformat(), "singleEvents": True,
                                "maxResults": 250}
        if page:
            args["pageToken"] = page
        response = read("GOOGLECALENDAR_EVENTS_LIST", args)
        for event in path_values(response, ("items", "*")):
            if isinstance(event, Mapping) and event.get("status") != "cancelled":
                _event(event, now, today, out, one_on_one, series, names)
        page = path_get(response, ("nextPageToken",))
        if not page:
            break
    for address in set(one_on_one) | set(series):
        out.add(address, names.get(address, ""), Signals(one_on_ones=len(one_on_one.get(address, ())),
                                                         recurring=len(series.get(address, ()))))


def _event(event: Mapping[str, Any], now: datetime, today: datetime, out: Collected,
           one_on_one: dict[str, set[str]], series: dict[str, set[str]], names: dict[str, str]) -> None:
    start = _when(path_get(event, ("start", "dateTime")) or path_get(event, ("start", "date")), now.tzinfo)
    if start is not None and today <= start < today + timedelta(days=2):
        # The event's identity (account and id) and revision too: a move or cancellation queued after
        # this read replaces it (``triage._agenda``).
        out.agenda.append({"start": start.isoformat(), "title": " ".join(str(event.get("summary") or "").split())[:60],
                           "account": out.account, "id": str(event.get("id") or ""),
                           "updated": str(event.get("updated") or "")})
    attendees = [a for a in (event.get("attendees") or []) if isinstance(a, Mapping) and not a.get("resource")]
    mine = next((a for a in attendees if a.get("self")), None)
    if mine is None or mine.get("responseStatus") == "declined":
        return
    others = [a for a in attendees if not a.get("self") and str(a.get("email") or "").count("@") == 1]
    key = str(event.get("recurringEventId") or event.get("id") or "")
    for attendee in others:
        address = str(attendee["email"]).lower()
        names.setdefault(address, clean_name(str(attendee.get("displayName") or "")))
        if len(others) == 1:
            one_on_one.setdefault(address, set()).add(key)
        elif event.get("recurringEventId"):
            series.setdefault(address, set()).add(key)


def _slack(read: Read, now: datetime, out: Collected) -> None:
    for page in range(1, _PAGES):
        response = read("SLACK_SEARCH_MESSAGES", {"query": "from:me", "sort": "timestamp", "sort_dir": "desc",
                                                  "count": 100, "page": page})
        for match in path_values(response, ("messages", "matches", "*")):
            if not isinstance(match, Mapping):
                continue
            at = _when(match.get("ts"), now.tzinfo)
            if at is not None:
                out.moments.append((at, "slack"))
            channel = match.get("channel") if isinstance(match.get("channel"), Mapping) else {}
            partner = str(channel.get("user") or channel.get("name") or "")
            if channel.get("is_im") and _SLACK_ID.match(partner) and partner != match.get("user"):
                out.add(partner, "", Signals(slack_answered=1))
        paging = path_get(response, ("messages", "paging"))
        if not (isinstance(paging, Mapping) and int(paging.get("pages") or 0) > page):
            break


_COLLECTORS: Mapping[str, Callable[[Read, datetime, Collected], None]] = {
    "gmail": _gmail, "googlecalendar": _calendar, "slack": _slack}


def is_interactive(record: Any) -> bool:
    """A session a person typed in, judged by the shared vocabulary (``agent.session_source``'s
    ``ATTENDED_SOURCES``: CLI, TUI, Desktop, ACP). A canonical gateway stores a Desktop or TUI chat as
    ``source='local'`` with its surface in ``created_source`` (gui reads as desktop); cron, awareness
    and subagent rows are none of these."""
    from agent.session_source import ATTENDED_SOURCES
    from gateway.session_policy import created_surface

    surface = created_surface(record.source) or created_surface(record.created_source)
    return surface in ATTENDED_SOURCES


def interactive_times(store: Any, since: float) -> list[float]:
    """When the user's own sessions (``is_interactive``) started and were last active, at or after
    ``since`` (epoch seconds), newest first."""
    times: set[float] = set()
    for entry in store.sessions.search_sessions(window=SessionWindow(limit=500)):
        if not is_interactive(entry.session):
            continue
        times |= {t for t in (entry.session.started_at, entry.last_active or entry.session.started_at) if t and t >= since}
    return sorted(times, reverse=True)


def _sessions(store: Any, now: datetime, out: Collected) -> None:
    """When the user's own Hermes sessions started and were last active."""
    since = (now - timedelta(days=ACTIVITY_DAYS)).timestamp()
    out.moments.extend((datetime.fromtimestamp(t, now.tzinfo), "sessions") for t in interactive_times(store, since))


def collect(store: Any, now: datetime, accounts: Sequence[WatchAccount],
            watches: Optional[Mapping[str, Optional[str]]] = None) -> tuple[Collected, int]:
    """Signals from every readable watched account and the user's sessions; how many accounts failed.

    ``watches``: the watch each account was in before anything was read (:func:`_watches`; now when
    not given). This runs in the shared Awareness job, so a stop removing an account's watcher job
    cancels nothing here: every read of an account first rechecks its consent, that watch and its
    running watcher (``pull.account_reader(live=True)``), and an account found stopped (also stopped
    and watched again), unwatched or paused is read no further (``out.cut``)."""
    from awareness.pull import NoFeed, WatchPaused, account_reader  # health: allow PLC0415 -- awareness.pull imports this module (its SENT hook)

    if watches is None:
        watches = _watches(accounts)
    out = Collected()
    failed = 0
    for account in accounts:
        try:
            # Set before any read: entries an account listed before its read failed still name it.
            out.account = account.key
            app, read = account_reader(account, watches.get(account.key), live=True)
            collector = _COLLECTORS.get(app)
            if collector is not None:
                collector(read, now, out)
        except WatchPaused:  # also WatchEnded: the user's stop or pause, not a failed read
            out.cut.add(account.key)
            logger.info("awareness people: %s stopped or paused while it was read; read no further", account.key)
        except NoFeed:
            # No change feed to learn people from (the check-in covers the account): not a failure.
            logger.debug("awareness people: %s has no feed to read", account.key)
        except Exception:  # health: allow BLE001 -- an unreadable account leaves its signals out, never fails the tick
            failed += 1
            logger.info("awareness people: %s could not be read", account.key, exc_info=True)
    _sessions(store, now, out)
    return out, failed


def _due(now: datetime) -> bool:
    for key, every in ((queue.STATE_PEOPLE_BUILT, REBUILD_EVERY), (queue.STATE_PEOPLE_TRIED, RETRY_AFTER)):
        stored = queue.read_state(key)
        if stored is not None and now - datetime.fromisoformat(stored[0]) < every:
            return False
    return True


def _running_accounts() -> list[WatchAccount]:
    """The watched accounts whose watcher runs: a watcher the user paused or turned off (or whose job
    is gone) stops every background read of its account, this too."""
    from awareness.watch_jobs import running_watches

    running = running_watches()
    return [account for account in watched_accounts() if account.key in running]


def _watches(accounts: Sequence[WatchAccount]) -> dict[str, Optional[str]]:
    """Which watch each account is (``queue.watch_generation``): a stop or a re-key changes it."""
    return {account.key: queue.watch_generation(account.key) for account in accounts}


def rebuild(store: Any, now: datetime) -> bool:
    """The full rebuild; False when no watched account could be read, or when the watches changed while
    it read (a stop, a re-key, a pause): it then publishes nothing and is retried after ``RETRY_AFTER``.

    The reads go over the network outside any lock; the watches they began in are compared under
    ``watch_change_lock`` (the lock stops and ``watch_jobs._move`` change under), and people, rhythm
    and the agenda are written under it only when nothing changed, so stale reads never overwrite
    what a stop retired or a re-key migrated."""
    from awareness.consent import watch_change_lock

    accounts = _running_accounts()
    began = _watches(accounts)  # before any read
    queue.write_state(queue.STATE_PEOPLE_TRIED, now.isoformat())
    out, failed = collect(store, now, accounts, began)
    if accounts and failed == len(accounts):
        return False
    if out.cut:  # read only in part: never published, the retry reads the watches as they are then
        return False
    with watch_change_lock():
        if _watches(_running_accounts()) != began:
            logger.info("awareness people: the watched accounts changed during the rebuild; retried later")
            return False
        people.replace_signals(out.found, now)
        rhythm.replace_activity(rhythm.Activity.count(out.moments))
        queue.write_state(queue.STATE_AGENDA, json.dumps(sorted(out.agenda, key=lambda e: e["start"])[:30]))
        queue.write_state(queue.STATE_PEOPLE_BUILT, now.isoformat())
    logger.info("awareness people: %d people, %d active moments", len(out.found), len(out.moments))
    return True


def refresh(store: Any, now: datetime) -> None:
    """Once per Awareness tick: rebuild when due, then settle reactions to earlier wakes."""
    try:
        if _due(now):
            rebuild(store, now)
        people.resolve_reactions(now)
    except Exception:  # health: allow BLE001 -- people are a hint for rationing; the tick goes on without new ones
        logger.warning("awareness people: refresh failed", exc_info=True)


def sent_from_watcher(items: Sequence[Mapping[str, Any]], now: datetime) -> None:
    """Mail the user sent that the Gmail watcher read (its SENT items, which are never queued):
    counted for the people they went to and for when the user is active."""
    moments = []
    for item in items:
        labels = item.get("labelIds")
        if not (isinstance(labels, list) and "SENT" in labels):
            continue
        mail = _mail(item, now.tzinfo)
        if mail is None:
            continue
        if people.note_sent([(n, a) for n, a in mail.recipients if a != mail.sender], mail.at, now):
            moments.append((mail.at, "mail"))
    rhythm.add_activity(moments)
