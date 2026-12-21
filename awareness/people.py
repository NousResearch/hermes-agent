"""People who matter: a per-profile score computed in code (no model call) from what the watched
accounts already show, the default set of senders who may break quiet hours.

Signals (read by ``awareness.people_signals`` through ``connector_read``, the watchers' own read path):
whom the user mails and how often, how recently and how fast they reply (Gmail SENT, 90 days), the
mail they star or Gmail marks important, the attendees of their recurring meetings and 1:1s
(Calendar), and the Slack DM partners they answer. A full rebuild runs from the Awareness tick at most
once a day; between rebuilds, mail the user sends (seen by the Gmail watcher) and their reactions to
wakes update scores in place:

- a person the user replies about, mails, or answers in the Awareness session soon after a wake about
  them is raised; one whose wake the user ignores for a day is lowered;
- "Don't interrupt me for <name>" / "Always let <name> through" (``awareness.choices``) is the user's
  own word and beats every score.

Identity is unchanged: a person is a lowercase mail address or a Slack user id, and an incoming item
is matched only through ``QueuedChange.sender_ids`` (an address with the receiving server's DMARC
pass, a Slack user id). ``awareness.important_senders`` still lets its entries through, as an
undocumented override.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from email.utils import parseaddr
from enum import Enum
from typing import Iterable, Mapping, Optional, Sequence

from awareness import queue
from awareness.queue import QueuedChange

__all__ = ["IMPORTANT_AT", "Choice", "PeopleView", "Person", "PersonStatus", "Signals", "clean_name",
    "find_person", "mark_engaged", "note_sent", "pending_wake_people", "people", "people_status",
    "record_wake", "replace_signals", "resolve_reactions", "score", "set_choice", "view", "wake_people"]

IMPORTANT_AT = 3.0  # a score at or above this breaks quiet hours
MAX_IMPORTANT = 25  # the top people only: a huge address book never makes everyone important
ENGAGED_WITHIN = timedelta(hours=2)  # a reaction this soon after a wake counts as acting on it
IGNORED_AFTER = timedelta(hours=24)  # no reaction for this long: the wake was ignored
_RAISE, _LOWER, _FEEDBACK_BOUND = 1.0, 0.75, 3.0
_MAX_LATENCIES = 20


class Choice(str, Enum):
    """The user's own word about a person (stored as its value; "" = none)."""

    always = "always"
    never = "never"


@dataclass
class Signals:
    """What the accounts say about one person, as plain counts (stored as JSON)."""

    sent: int = 0            # mails the user sent them (90 days)
    last_sent: float = 0.0   # epoch seconds of the newest
    latencies: list[float] = field(default_factory=list)  # seconds from their mail to the user's reply
    starred: int = 0         # their mails the user starred
    important: int = 0       # their mails Gmail marked important (counts only next to the user's own signals)
    one_on_ones: int = 0     # 1:1 meetings (a recurring series counts once)
    recurring: int = 0       # other recurring meeting series they share with the user
    slack_answered: int = 0  # the user's messages in a Slack DM with them

    def merge(self, other: Signals) -> Signals:
        return Signals(sent=self.sent + other.sent, last_sent=max(self.last_sent, other.last_sent),
                       latencies=sorted(self.latencies + other.latencies)[:_MAX_LATENCIES],
                       starred=self.starred + other.starred, important=self.important + other.important,
                       one_on_ones=self.one_on_ones + other.one_on_ones, recurring=self.recurring + other.recurring,
                       slack_answered=self.slack_answered + other.slack_answered)

    @classmethod
    def load(cls, raw: str) -> Signals:
        data = json.loads(raw or "{}")
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**known)

    def dump(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @property
    def median_latency(self) -> Optional[float]:
        if not self.latencies:
            return None
        ordered = sorted(self.latencies)
        return ordered[len(ordered) // 2]

    @property
    def own(self) -> bool:
        """Whether the user themselves did anything with this person (mail, star, meeting, DM)."""
        return bool(self.sent or self.starred or self.one_on_ones or self.recurring or self.slack_answered)


def _latency_points(median: Optional[float]) -> float:
    if median is None:
        return 0.0
    return 1.5 if median <= 3600 else 1.0 if median <= 4 * 3600 else 0.5 if median <= 86400 else 0.0


def score(signals: Signals, now: float) -> float:
    """How much this person matters, from the signals alone (``IMPORTANT_AT`` breaks quiet hours)."""
    if not signals.own:
        return 0.0
    points = min(3.0, 1.2 * math.log2(1 + signals.sent)) if signals.sent else 0.0
    if signals.last_sent:
        age = now - signals.last_sent
        points += 1.0 if age <= 14 * 86400 else 0.5 if age <= 45 * 86400 else 0.0
    points += _latency_points(signals.median_latency)
    points += min(1.5, 0.5 * signals.starred) + min(1.0, 0.25 * signals.important)
    points += min(2.5, 1.5 * signals.one_on_ones) + min(1.5, 0.5 * signals.recurring)
    points += min(3.0, 1.2 * math.log2(1 + signals.slack_answered)) if signals.slack_answered else 0.0
    return round(points, 3)


# Reason code -> its English text (``{sent}``: mails sent in 90 days). Surfaces with their own
# translations (the Desktop panel) render the codes; the CLI renders this text.
REASON_TEXT: dict[str, str] = {
    "always": "you asked Hermes to always let them through",
    "never": "you asked Hermes not to interrupt you for them",
    "reply_hour": "you reply within an hour",
    "reply_hours": "you reply within a few hours",
    "one_on_ones": "you have 1:1s with them",
    "slack": "you answer their Slack messages",
    "emailed_often": "you've emailed them {sent} times in 90 days",
    "recurring": "you share recurring meetings",
    "starred": "you star their mail",
    "acted": "you acted quickly on Hermes's alerts about them",
    "emailed": "you've emailed them",
}


def _reason_codes(signals: Signals, feedback: float, choice: str) -> list[str]:
    """Why, strongest first, as ``REASON_TEXT`` codes."""
    if choice == Choice.always:
        return ["always"]
    if choice == Choice.never:
        return ["never"]
    median = signals.median_latency
    found = []
    if median is not None and median <= 3600:
        found.append("reply_hour")
    elif median is not None and median <= 4 * 3600:
        found.append("reply_hours")
    checks = (("one_on_ones", signals.one_on_ones), ("slack", signals.slack_answered >= 2),
              ("emailed_often", signals.sent >= 3), ("recurring", signals.recurring),
              ("starred", signals.starred), ("acted", feedback > 0))
    found += [code for code, hit in checks if hit]
    return found or (["emailed"] if signals.sent else [])


@dataclass(frozen=True)
class Person:
    person_id: str
    name: str
    score: float
    feedback: float
    choice: str
    signals: Signals

    @property
    def total(self) -> float:
        return self.score + self.feedback

    @property
    def label(self) -> str:
        return self.name or self.person_id

    @property
    def reason_codes(self) -> tuple[str, ...]:
        return tuple(_reason_codes(self.signals, self.feedback, self.choice)[:2])

    @property
    def reason(self) -> str:
        return " and ".join(REASON_TEXT[code].format(sent=self.signals.sent) for code in self.reason_codes)


def _person(row) -> Person:
    return Person(person_id=row["person_id"], name=row["name"], score=float(row["score"]),
                  feedback=float(row["feedback"]), choice=row["choice"], signals=Signals.load(row["signals"]))


def people() -> list[Person]:
    """Everyone Hermes has a row for, most important first."""
    with queue.transaction() as conn:
        rows = conn.execute("SELECT * FROM awareness_people").fetchall()
    return sorted((_person(row) for row in rows), key=lambda p: (-(p.total), p.person_id))


def _important(everyone: Sequence[Person]) -> list[Person]:
    derived = [p for p in everyone if p.choice != Choice.never and p.total >= IMPORTANT_AT][:MAX_IMPORTANT]
    chosen = [p for p in everyone if p.choice == Choice.always and p not in derived]
    return chosen + derived


@dataclass(frozen=True)
class PeopleView:
    """Who may break quiet hours (``important``) and who never interrupts (``muted``), by sender id."""

    important: frozenset[str] = frozenset()
    muted: frozenset[str] = frozenset()

    def breaks_quiet(self, sender_ids: Iterable[str]) -> bool:
        return bool(self.important & {str(s).lower() for s in sender_ids})

    def is_muted(self, sender_ids: Iterable[str]) -> bool:
        return bool(self.muted & {str(s).lower() for s in sender_ids})


def view() -> PeopleView:
    everyone = people()
    return PeopleView(important=frozenset(p.person_id for p in _important(everyone)),
                      muted=frozenset(p.person_id for p in everyone if p.choice == Choice.never))


@dataclass(frozen=True)
class PersonStatus:
    name: str
    person_id: str
    reason: str
    choice: str
    reasons: tuple[str, ...] = ()  # REASON_TEXT codes, for surfaces that translate them
    sent: int = 0  # mails sent to them in 90 days (the "emailed_often" count)


def people_status(*, limit: int = 20) -> list[PersonStatus]:
    """The people Hermes treats as important, with why (read-only, for status surfaces)."""
    return [PersonStatus(name=p.label, person_id=p.person_id, reason=p.reason, choice=p.choice,
                         reasons=p.reason_codes, sent=p.signals.sent)
            for p in _important(people())[:limit]]


def _upsert(conn, person_id: str, name: str, signals: Signals, now: datetime) -> None:
    conn.execute(
        """INSERT INTO awareness_people (person_id, name, signals, score, updated_at) VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(person_id) DO UPDATE SET name=CASE WHEN excluded.name != '' THEN excluded.name ELSE name END,
             signals=excluded.signals, score=excluded.score, updated_at=excluded.updated_at""",
        (person_id, name, signals.dump(), score(signals, now.timestamp()), now.isoformat()))


def replace_signals(found: Mapping[str, tuple[str, Signals]], now: datetime) -> None:
    """A full rebuild: every person's signals become ``found``'s (people no longer seen keep their
    row, with no signals, so their feedback and the user's choice survive)."""
    with queue.transaction() as conn:
        conn.execute("UPDATE awareness_people SET signals='{}', score=0, updated_at=?", (now.isoformat(),))
        for person_id, (name, signals) in found.items():
            _upsert(conn, person_id, name, signals, now)


def note_sent(recipients: Sequence[tuple[str, str]], at: datetime, now: datetime) -> int:
    """Mail the user sent at ``at`` to ``recipients`` (``(name, address)``), seen between rebuilds;
    a message no newer than the person's last counted one is a re-read and counts nothing."""
    counted = 0
    with queue.transaction() as conn:
        for name, address in recipients:
            row = conn.execute("SELECT signals FROM awareness_people WHERE person_id=?", (address,)).fetchone()
            signals = Signals.load(row["signals"]) if row else Signals()
            if at.timestamp() <= signals.last_sent:
                continue
            signals.sent, signals.last_sent = signals.sent + 1, at.timestamp()
            _upsert(conn, address, name, signals, now)
            counted += 1
    return counted


def set_choice(person_id: str, choice: Choice) -> None:
    """Record the user's word; a pending wake about them is settled by it (no further learning)."""
    with queue.transaction() as conn:
        conn.execute("UPDATE awareness_people SET choice=? WHERE person_id=?", (choice.value, person_id))
        conn.execute("UPDATE awareness_wake_people SET outcome=? WHERE person_id=? AND outcome IS NULL",
                     ("kept" if choice is Choice.always else "dismissed", person_id))


_UNSAFE = re.compile(r"[\"“”<>\[\]\r\n\t`]")


def clean_name(raw: str) -> str:
    """A display name fit to quote in a reply suggestion (a sender writes their own)."""
    return " ".join(_UNSAFE.sub(" ", str(raw or "")).split())[:40]


def _identity(item: QueuedChange) -> Optional[tuple[str, str]]:
    """``(person_id, name)`` of a verified sender (``sender_ids``), or None."""
    ids = item.sender_ids
    if not ids:
        return None
    user_id = str(item.summary.get("user_id") or "").strip().lower()
    person_id = user_id if user_id in ids else min(ids)
    display, address = parseaddr(str(item.summary.get("from") or ""))
    name = clean_name(display) or (clean_name(str(item.summary.get("from") or "")) if user_id else "")
    return person_id, name or clean_name(address.split("@", 1)[0])


def wake_people(items: Sequence[QueuedChange]) -> list[tuple[str, str]]:
    """The verified senders of a wake's items, first seen first."""
    found: dict[str, str] = {}
    for item in items:
        identity = _identity(item)
        if identity is not None and identity[0] not in found:
            found[identity[0]] = identity[1]
    return list(found.items())


def record_wake(wake_id: str, about: Sequence[tuple[str, str]], now: datetime) -> None:
    """Who a wake was about; their reactions are resolved by later ticks and turns."""
    with queue.transaction() as conn:
        for person_id, name in about:
            conn.execute("""INSERT INTO awareness_people (person_id, name, updated_at) VALUES (?, ?, ?)
                            ON CONFLICT(person_id) DO UPDATE SET name=CASE WHEN name = '' THEN excluded.name ELSE name END""",
                         (person_id, name, now.isoformat()))
            conn.execute("INSERT OR IGNORE INTO awareness_wake_people (wake_id, person_id, name, at) VALUES (?, ?, ?, ?)",
                         (wake_id, person_id, name, now.isoformat()))


def _adjust(conn, person_id: str, delta: float) -> None:
    conn.execute("UPDATE awareness_people SET feedback=MIN(?, MAX(?, feedback + ?)) WHERE person_id=?",
                 (_FEEDBACK_BOUND, -_FEEDBACK_BOUND, delta, person_id))


def pending_wake_people() -> list[dict]:
    """Wake rows with no outcome yet, newest first."""
    with queue.transaction() as conn:
        rows = conn.execute("SELECT * FROM awareness_wake_people WHERE outcome IS NULL ORDER BY at DESC").fetchall()
    return [dict(row) for row in rows]


def mark_engaged(person_ids: Iterable[str], now: datetime, outcome: str = "replied") -> int:
    """The user reacted to pending wakes about ``person_ids`` within ``ENGAGED_WITHIN``: each such
    person is raised once; returns how many were."""
    raised = 0
    with queue.transaction() as conn:
        for person_id in set(person_ids):
            fresh = [row["wake_id"] for row in conn.execute(
                "SELECT wake_id, at FROM awareness_wake_people WHERE person_id=? AND outcome IS NULL", (person_id,))
                     if now - datetime.fromisoformat(row["at"]) <= ENGAGED_WITHIN]
            for wake_id in fresh:
                conn.execute("UPDATE awareness_wake_people SET outcome=? WHERE wake_id=? AND person_id=?",
                             (outcome, wake_id, person_id))
            if fresh:
                _adjust(conn, person_id, _RAISE)
                raised += 1
    return raised


def resolve_reactions(now: datetime) -> None:
    """Each tick: a pending wake whose person the user has mailed since (within ``ENGAGED_WITHIN``)
    was acted on; one older than ``IGNORED_AFTER`` with no reaction was ignored."""
    with queue.transaction() as conn:
        for row in conn.execute("""SELECT w.wake_id, w.person_id, w.at, p.signals FROM awareness_wake_people w
                                   LEFT JOIN awareness_people p ON p.person_id = w.person_id
                                   WHERE w.outcome IS NULL""").fetchall():
            at = datetime.fromisoformat(row["at"])
            last_sent = Signals.load(row["signals"] or "{}").last_sent
            if at.timestamp() < last_sent <= (at + ENGAGED_WITHIN).timestamp():
                outcome, delta = "acted", _RAISE
            elif now - at > IGNORED_AFTER:
                outcome, delta = "ignored", -_LOWER
            else:
                continue
            conn.execute("UPDATE awareness_wake_people SET outcome=? WHERE wake_id=? AND person_id=?",
                         (outcome, row["wake_id"], row["person_id"]))
            _adjust(conn, row["person_id"], delta)


def find_person(name: str) -> Optional[Person]:
    """The person the user means by ``name`` (case-insensitive: their name, first name, address or id),
    preferring whoever a recent wake was about; None when nobody, or more than one, fits."""
    wanted = " ".join(name.lower().split())
    everyone = people()
    with queue.transaction() as conn:
        recent = [row["person_id"] for row in conn.execute(
            "SELECT person_id FROM awareness_wake_people ORDER BY at DESC LIMIT 50").fetchall()]

    def fits(person: Person) -> bool:
        label = person.name.lower()
        return wanted in (label, person.person_id, label.split(" ", 1)[0] if label else "")

    for person_id in dict.fromkeys(recent):
        match = next((p for p in everyone if p.person_id == person_id and fits(p)), None)
        if match is not None:
            return match
    matches = [p for p in everyone if fits(p)]
    return matches[0] if len(matches) == 1 else None
