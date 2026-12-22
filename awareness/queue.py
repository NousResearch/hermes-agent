"""The per-profile change queue: one row per changed item a watcher saw, plus each watcher's cursor.

Both tables live in the profile's ``cron/executions.db`` (the file the watchers' own run ledger and
incidents already use), so one transaction commits a tick's items AND its new cursor: a crash or a
failed insert leaves the old cursor in place and the next tick reads the same changes again, and the
``(account, item_id)`` key makes that re-read a no-op instead of a duplicate.
"""

from __future__ import annotations

from collections import defaultdict

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from email.utils import parseaddr
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import AbstractSet, Any, Iterator, Mapping, Optional, Sequence

from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now

__all__ = [
    "Change",
    "ChangeSource",
    "ChangeState",
    "EventRevision",
    "Held",
    "QueuedChange",
    "StateChange",
    "Verdict",
    "advance_cursor",
    "change_of",
    "claim_interval",
    "commit_tick",
    "count_changes_since",
    "coverage_gap_key",
    "delete_state",
    "detail_progress_key",
    "drain_changes",
    "event_series_key",
    "events_since",
    "has_rows_in_flight",
    "hold_untriaged",
    "known_item_ids",
    "latest_evidence",
    "latest_of_app",
    "list_changes",
    "list_in_states",
    "moved_out_key",
    "note_coverage_gap",
    "prune",
    "read_cursor",
    "read_state",
    "recent_changes",
    "record_event",
    "rekey_account",
    "release_for_triage",
    "resume_key",
    "retire_account",
    "set_states",
    "take_for_triage",
    "transaction",
    "window_slice_key",
    "write_state",
]

_lock = threading.RLock()


class ChangeSource(str, Enum):
    push = "push"
    pull = "pull"


class ChangeState(str, Enum):
    """``new`` (queued) -> ``drained`` (taken by triage) -> ``wake`` (needs you now, waiting for its
    window) | ``digest`` | ``ignored``; a ``wake`` row ends ``woken`` (a wake told the user) or moves
    to ``digest`` (held by the daily cap); a ``digest`` row ends ``digested``."""

    new = "new"
    drained = "drained"
    wake = "wake"
    digest = "digest"
    ignored = "ignored"
    woken = "woken"
    digested = "digested"


class Verdict(str, Enum):
    needs_now = "needs_now"
    digest = "digest"
    ignore = "ignore"


class Held(str, Enum):
    """Why a needs_now item went to the digest instead of a wake."""

    cap = "cap"
    triage_unavailable = "triage_unavailable"
    triage_limit = "triage_limit"  # past awareness.max_triage_calls_per_tick / _per_day: never sorted
    muted = "muted"  # the user said "Don't interrupt me for <name>"
    unanswered = "unanswered"  # triage answered the batch but not this item: not sorted, never a guess


@dataclass(frozen=True)
class Change:
    """One changed item as a watcher extracted it: ids and a few short fields, never a body."""

    app: str
    item_id: str
    kind: str
    summary: Mapping[str, str] = field(default_factory=dict)


def _dmarc_pass(domains: Optional[str], address: str) -> bool:
    """Whether the watcher recorded a DMARC pass (``dmarc_pass``: checked domains) for ``address``."""
    return address.rsplit("@", 1)[-1] in {d.strip() for d in str(domains or "").split(",") if d.strip()}


@dataclass(frozen=True)
class QueuedChange:
    account: str
    app: str
    item_id: str
    kind: str
    summary: Mapping[str, str]
    received_at: str
    source: ChangeSource
    state: ChangeState
    verdict: Optional[Verdict] = None
    reason: str = ""
    held: Optional[Held] = None
    triaged_at: Optional[str] = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> QueuedChange:
        return cls(account=row["account"], app=row["app"], item_id=row["item_id"], kind=row["kind"],
                   summary=json.loads(row["summary"] or "{}"), received_at=row["received_at"],
                   source=ChangeSource(row["source"]), state=ChangeState(row["state"]),
                   verdict=Verdict(row["verdict"]) if row["verdict"] else None, reason=row["reason"] or "",
                   held=Held(row["held"]) if row["held"] else None, triaged_at=row["triaged_at"])

    @property
    def sender(self) -> str:
        return self.summary.get("from") or self.summary.get("organizer") or self.summary.get("user") or ""

    @property
    def sender_ids(self) -> frozenset[str]:
        """What identifies the sender for ``awareness.important_senders``, counting only identities
        the provider vouches for: a Slack user id (assigned by Slack), and a mail ``From`` address
        only when the watcher recorded the provider's DMARC pass for its domain (``dmarc_pass``). Never a
        display name, never an unauthenticated address or a calendar organizer (both are the
        sender's own claim)."""
        ids: set[str] = set()
        address = parseaddr(str(self.summary.get("from") or ""))[1].strip().lower()
        if address.count("@") == 1 and " " not in address and _dmarc_pass(self.summary.get("dmarc_pass"), address):
            ids.add(address)
        user_id = str(self.summary.get("user_id") or "").strip().lower()
        if user_id:
            ids.add(user_id)
        return frozenset(ids)

    @property
    def title(self) -> str:
        return self.summary.get("subject") or self.summary.get("title") or self.summary.get("text") or ""


def _db_path() -> Path:
    # Same file as cron.executions / cron.incidents (their test override included).
    from cron import executions

    return Path(executions.EXECUTIONS_FILE or (get_hermes_home().resolve() / "cron" / "executions.db"))


def _initialize_schema(conn: sqlite3.Connection) -> None:
    from hermes_cli.sqlite_util import add_column_if_missing

    conn.execute(
        """CREATE TABLE IF NOT EXISTS awareness_changes (
             account     TEXT NOT NULL,
             app         TEXT NOT NULL,
             item_id     TEXT NOT NULL,
             kind        TEXT NOT NULL,
             summary     TEXT NOT NULL DEFAULT '{}',
             received_at TEXT NOT NULL,
             source      TEXT NOT NULL,
             state       TEXT NOT NULL DEFAULT 'new',
             PRIMARY KEY (account, item_id)
           )""")
    for column in ("verdict", "reason", "held", "triaged_at", "handled_at"):
        add_column_if_missing(conn, "awareness_changes", column, f"{column} TEXT")
    # A triage's lease on the ``drained`` rows it took (epoch seconds): another tick never takes them
    # while it runs; one that died leaves it to expire, and its rows are taken again.
    add_column_if_missing(conn, "awareness_changes", "claimed_until", "claimed_until REAL NOT NULL DEFAULT 0")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_awareness_changes_state ON awareness_changes(state)")
    # What the awareness pipeline did, for `hermes awareness status` (one row per event and account).
    conn.execute(
        """CREATE TABLE IF NOT EXISTS awareness_events (
             at       TEXT NOT NULL,
             kind     TEXT NOT NULL,
             account  TEXT NOT NULL DEFAULT '',
             items    INTEGER NOT NULL DEFAULT 0,
             filtered INTEGER NOT NULL DEFAULT 0,
             cost_usd REAL NOT NULL DEFAULT 0,
             ref      TEXT NOT NULL DEFAULT ''
           )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_awareness_events_at ON awareness_events(at)")
    # The model that actually answered (a ``triage_done`` row), never the configured one.
    add_column_if_missing(conn, "awareness_events", "model", "model TEXT NOT NULL DEFAULT ''")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS awareness_cursors (
             account    TEXT PRIMARY KEY,
             cursor     TEXT NOT NULL,
             updated_at TEXT NOT NULL
           )""")
    # People who matter (awareness.people): one row per person, keyed by the identity sender_ids
    # matches (a lowercase mail address or a Slack user id). ``score`` is recomputed from ``signals``;
    # ``feedback`` (learned from reactions to wakes) and ``choice`` (the user's own word) survive rebuilds.
    conn.execute(
        """CREATE TABLE IF NOT EXISTS awareness_people (
             person_id  TEXT PRIMARY KEY,
             name       TEXT NOT NULL DEFAULT '',
             signals    TEXT NOT NULL DEFAULT '{}',
             score      REAL NOT NULL DEFAULT 0,
             feedback   REAL NOT NULL DEFAULT 0,
             choice     TEXT NOT NULL DEFAULT '',
             updated_at TEXT NOT NULL
           )""")
    # Who each wake was about, and how the user reacted (NULL outcome: not known yet).
    conn.execute(
        """CREATE TABLE IF NOT EXISTS awareness_wake_people (
             wake_id   TEXT NOT NULL,
             person_id TEXT NOT NULL,
             name      TEXT NOT NULL DEFAULT '',
             at        TEXT NOT NULL,
             outcome   TEXT,
             PRIMARY KEY (wake_id, person_id)
           )""")
    # Messages main Hermes's chat could not take yet (``awareness.posts``): one row each, posted in
    # ``seq`` order by whoever claims them (a tick, the digest, the gateway's drain).
    conn.execute(
        """CREATE TABLE IF NOT EXISTS awareness_posts (
             seq           INTEGER PRIMARY KEY AUTOINCREMENT,
             post_id       TEXT NOT NULL UNIQUE,
             text          TEXT NOT NULL,
             headline      TEXT NOT NULL DEFAULT '',
             source        TEXT NOT NULL DEFAULT '',
             created_at    TEXT NOT NULL,
             claimed_until REAL NOT NULL DEFAULT 0
           )""")
    # Small profile-wide values: when the user last spoke to Hermes, the last digest's text.
    conn.execute(
        """CREATE TABLE IF NOT EXISTS awareness_state (
             key        TEXT PRIMARY KEY,
             value      TEXT NOT NULL,
             updated_at TEXT NOT NULL
           )""")
    # The chat a waiting post was bound to just before it was submitted (its logical id): while that chat
    # exists every retry goes there, so an admission that lands late or unconfirmed is replayed, never
    # doubled in another chat; '' until bound, or again after its acquirer's own definitive refusal.
    add_column_if_missing(conn, "awareness_posts", "chat_id", "chat_id TEXT NOT NULL DEFAULT ''")
    # The attempt that newly bound it, while no other attempt has used the binding: only that attempt
    # may release it. Any other attempt submitting on it clears this ('' = nobody may release it).
    add_column_if_missing(conn, "awareness_posts", "bound_by", "bound_by TEXT NOT NULL DEFAULT ''")
    # A home channel's post (``awareness.posts.home_output``): the job's ``deliver`` value and exact chat
    # it was meant for ('' = main Hermes's chat), and the run that last handed it to the scheduler.
    for column in ("deliver", "route", "attempt", "attempt_job"):
        add_column_if_missing(conn, "awareness_posts", column, f"{column} TEXT NOT NULL DEFAULT ''")
    # How many of its sends provably delivered nothing in a row, and the time (epoch seconds) before
    # which no run hands it over again: the next run retries a first failure, later ones back off.
    add_column_if_missing(conn, "awareness_posts", "failures", "failures INTEGER NOT NULL DEFAULT 0")
    add_column_if_missing(conn, "awareness_posts", "retry_at", "retry_at REAL NOT NULL DEFAULT 0")


def post_target(post_id: str) -> str:
    """The chat waiting post ``post_id`` is bound to ('' when none, or no such row)."""
    with transaction() as conn:
        row = conn.execute("SELECT chat_id FROM awareness_posts WHERE post_id = ?", (post_id,)).fetchone()
    return str(row[0] or "") if row is not None else ""


def bind_post_target(post_id: str, chat_id: str, *, expected: str, attempt: str) -> str:
    """Bind waiting post ``post_id`` to ``chat_id`` for ``attempt``, just before it submits there.
    ``'acquired'``: this attempt moved the binding from ``expected`` (what it read) and owns it.
    ``'shared'``: already bound to ``chat_id`` (inherited, or a concurrent attempt's), so its owner,
    if any, may no longer release it; also when no such row waits. ``''``: bound elsewhere."""
    with transaction() as conn:
        row = conn.execute("SELECT chat_id FROM awareness_posts WHERE post_id = ?", (post_id,)).fetchone()
        if row is None:
            return "shared"
        if row[0] == chat_id:
            conn.execute("UPDATE awareness_posts SET bound_by = '' WHERE post_id = ?", (post_id,))
            return "shared"
        if row[0] != expected:
            return ""
        conn.execute("UPDATE awareness_posts SET chat_id = ?, bound_by = ? WHERE post_id = ?", (chat_id, attempt, post_id))
        return "acquired"


def unbind_post_target(post_id: str, chat_id: str, attempt: str) -> None:
    """Release ``post_id``'s binding to ``chat_id`` after ``attempt``'s own definitive refusal, only while
    ``attempt`` still owns it (no other attempt has submitted on it since)."""
    with transaction() as conn:
        conn.execute("UPDATE awareness_posts SET chat_id = '', bound_by = '' "
                     "WHERE post_id = ? AND chat_id = ? AND bound_by = ?", (post_id, chat_id, attempt))


def release_post_target(post_id: str, chat_id: str) -> bool:
    """Release ``post_id``'s binding to ``chat_id`` whoever bound it, once its outcome there is known:
    nothing was admitted there and no attempt there can still commit (the caller checked both). Only
    while it is still bound to ``chat_id``; True when released."""
    with transaction() as conn:
        return conn.execute("UPDATE awareness_posts SET chat_id = '', bound_by = '' WHERE post_id = ? AND chat_id = ?",
                            (post_id, chat_id)).rowcount > 0


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """One immediate transaction on the profile's awareness tables (for awareness.people)."""
    with _transaction() as conn:
        yield conn


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    from cron.jobs import _ensure_cron_dir
    from hermes_cli.sqlite_util import open_db, transaction

    path = _db_path()
    _ensure_cron_dir(path.parent)
    conn = open_db(path, db_label="cron/executions.db", synchronous_full=True, initialize=_initialize_schema)
    with _lock, transaction(conn, immediate=True) as tx:
        yield tx


# awareness_state keys.
# An awareness_events kind: automated mail the free filter dropped before triage (``items`` of them).
EVENT_SORTED_IN_CODE = "sorted_in_code"
STATE_LAST_SEEN = "user_last_seen"  # when the user last sent Hermes a message (the come-back note)
STATE_LAST_DIGEST = "last_digest_text"  # the last daily digest, reused by the come-back note
STATE_TRIAGE_MODEL = "triage_model"  # the model the last triage call ran on (`hermes awareness status`)
STATE_PEOPLE_BUILT = "people_built_at"  # the last full people rebuild (at most daily)
STATE_PEOPLE_TRIED = "people_tried_at"  # the last rebuild attempt (a failed one retries after an hour)
STATE_ACTIVITY = "activity_hours"  # when the user is active: counts per local hour (awareness.rhythm)
STATE_PENDING_POSTS = "pending_posts"  # messages the chat's owner could not take yet (awareness.pipeline)
STATE_AGENDA = "agenda"  # today's and tomorrow's calendar events as the last rebuild read them


def read_state(key: str) -> Optional[tuple[str, str]]:
    """``(value, updated_at)`` of a profile-wide awareness value, or None."""
    with _transaction() as conn:
        row = conn.execute("SELECT value, updated_at FROM awareness_state WHERE key=?", (key,)).fetchone()
    return (row["value"], row["updated_at"]) if row is not None else None


def write_state(key: str, value: str) -> Optional[str]:
    """Store ``value`` under ``key``; returns the value it replaced (one transaction, so two
    surfaces racing on the same first message see one previous value each, never the same)."""
    with _transaction() as conn:
        return write_state_in(conn, key, value)


def write_state_in(conn: sqlite3.Connection, key: str, value: str) -> Optional[str]:
    """``write_state`` inside the caller's transaction (``transaction()``)."""
    row = conn.execute("SELECT value FROM awareness_state WHERE key=?", (key,)).fetchone()
    conn.execute("""INSERT INTO awareness_state (key, value, updated_at) VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
                 (key, value, _hermes_now().isoformat()))
    return row["value"] if row is not None else None


def state_keys(prefix: str) -> list[str]:
    """Every awareness_state key starting with ``prefix``."""
    with _transaction() as conn:
        rows = conn.execute("SELECT key FROM awareness_state WHERE substr(key, 1, ?) = ? ORDER BY key",
                            (len(prefix), prefix)).fetchall()
    return [row["key"] for row in rows]


def delete_state(key: str) -> None:
    with _transaction() as conn:
        conn.execute("DELETE FROM awareness_state WHERE key=?", (key,))


EVENT_STARTS_KEEP = 2000  # events per account whose last seen start is kept (upcoming ones only)


def event_starts_key(account: str) -> str:
    """The awareness_state key of an account's last seen start per calendar event."""
    return f"event_starts:{account}"


# An event as last seen: (start, revision ``updated``, cancelled), stored as a JSON list of those three
# (the format every version reads). A cancelled event is kept (at its start, for pruning) so an edit
# from before the cancellation, delivered late, is still known as older.
EventStart = tuple[str, str, bool]
# An occurrence of a series as last seen: (its ``recurringEventId``, its ``originalStartTime``), the
# provider's provenance (never parsed from an id), stored beside the starts (``event_series_key``) so the
# starts keep the format earlier versions read.
Occurrence = tuple[str, str]


# The series index's reserved entry (never an event id: ids carry no colon): the kept events, and the
# series of kept occurrences, the user organizes, as ``{"ids": [...]}`` (a value no reader takes for an
# occurrence), so a cancellation that no longer says who organizes it is still known as the user's own.
_OWN = ":own"
# Its other reserved entry: the kept events' own titles, and their series' current name with the
# revision that said it, as ``{"by_id": {id: title}, "series": {id: [title, updated, from_master]}}``,
# so a cancellation listed as a stub (no title) is still named by what Hermes last saw.
_TITLES = ":titles"
TITLE_CHARS = 200  # as a summary field is cut


def event_series_key(account: str) -> str:
    """The awareness_state key of which series each saved occurrence belongs to, and its original slot."""
    return f"event_series:{account}"


def _load_starts(raw: Optional[str], series_raw: Optional[str] = None
                 ) -> tuple[dict[str, EventStart], dict[str, Occurrence]]:
    """The saved starts (a start alone, or a list of two or three fields; a fourth, the series, as one
    development build wrote) and the saved occurrences."""
    known: dict[str, EventStart] = {}
    occurrences: dict[str, Occurrence] = {}
    for event_id, value in _json_dict(raw).items():
        if isinstance(value, str) and value:  # the first format: a start alone
            known[str(event_id)] = (value, "", False)
        elif isinstance(value, list) and len(value) in (2, 3, 4) and isinstance(value[0], str) and value[0]:
            known[str(event_id)] = (value[0], str(value[1] or ""), bool(value[2]) if len(value) >= 3 else False)
            if len(value) == 4 and isinstance(value[3], str) and value[3]:
                occurrences[str(event_id)] = (value[3], "")
    for event_id, value in _json_dict(series_raw).items():
        if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0]:
            occurrences[str(event_id)] = (value[0], str(value[1] or ""))
    return known, occurrences


def _load_own(series_raw: Optional[str]) -> set[str]:
    """The saved events and series the user organizes (the series index's reserved entry)."""
    value = _json_dict(series_raw).get(_OWN)
    ids = value.get("ids") if isinstance(value, dict) else None
    return {str(i) for i in ids if isinstance(i, str) and i} if isinstance(ids, list) else set()


# A series' name as evidence said it: (title, the revision that said it, whether its own item said it).
# A title of "" records that the newest evidence disagreed (no name, never an older one again).
SeriesName = tuple[str, str, bool]


@dataclass
class _Titles:
    """Each event's own title as last seen, and each series' current name (``SeriesName``)."""

    events: dict[str, str] = field(default_factory=dict)
    series: dict[str, SeriesName] = field(default_factory=dict)

    def name(self, event_id: str, series: str) -> str:
        """Its own title, else its series' current name ("" when neither is known)."""
        return self.events.get(event_id) or (self.series[series][0] if series in self.series else "")


def _load_titles(series_raw: Optional[str]) -> _Titles:
    """The saved titles of kept events and names of their series (the series index's reserved entry);
    a title of whitespace only is none."""
    value = _json_dict(series_raw).get(_TITLES)
    value = value if isinstance(value, dict) else {}
    by_id, series = value.get("by_id"), value.get("series")
    titles = _Titles()
    for key, title in (by_id.items() if isinstance(by_id, dict) else ()):
        if isinstance(title, str) and title.strip():
            titles.events[str(key)] = title.strip()[:TITLE_CHARS]
    for key, said in (series.items() if isinstance(series, dict) else ()):
        if isinstance(said, list) and len(said) == 3 and isinstance(said[0], str) and isinstance(said[1], str):
            titles.series[str(key)] = (said[0].strip()[:TITLE_CHARS], said[1], bool(said[2]))
    return titles


def _series_names(titles: _Titles, accepted: Sequence[EventRevision]) -> None:
    """Update each series' name from this run's accepted revisions (``titles.series``, in place). Its
    evidence: its own item, or a revision of its regular occurrences (at their original slots, not
    cancelled) that at least two distinct of them (by event id: copies of one, as repeated pushes
    deliver, are one) share and agree on; a lone occurrence (a custom exception, or one whose siblings
    were not listed) and a moved one never name their siblings. The newest evidence
    wins (its own item on a tie); evidence that disagrees clears the name rather than guess, and an
    older revision never takes it back."""
    groups: dict[tuple[str, str], set[str]] = {}
    members: dict[tuple[str, str], set[str]] = {}  # the distinct occurrences that said it
    found: dict[str, list[SeriesName]] = {}
    for revision in accepted:
        title = revision.title.strip()[:TITLE_CHARS]
        if revision.recurring and not revision.series and title and not revision.cancelled:
            found.setdefault(revision.event_id, []).append((title, revision.updated, True))
        elif revision.series and title and not revision.cancelled and revision.updated:
            start, slot = _as_time(revision.start, UTC), _as_time(revision.original_start, UTC)
            if start is not None and start == slot:
                key = (revision.series, revision.updated)
                groups.setdefault(key, set()).add(title)
                members.setdefault(key, set()).add(revision.event_id)
    for (series, updated), said in groups.items():
        if len(members[(series, updated)]) >= 2:
            found.setdefault(series, []).append((next(iter(said)) if len(said) == 1 else "", updated, False))
    for series, candidates in found.items():
        for candidate in candidates:
            held = titles.series.get(series)
            if held is None or revision_newer(candidate[1], held[1]) or (
                    candidate[1] == held[1] and candidate[2] and not held[2]):
                titles.series[series] = candidate


def _json_dict(raw: Optional[str]) -> dict:
    try:
        data = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def revision_newer(updated: str, than: str) -> bool:
    """Whether revision ``updated`` is later than ``than`` (an unknown one is older than any)."""
    if not than:
        return bool(updated)
    if not updated:
        return False
    try:
        return datetime.fromisoformat(updated) > datetime.fromisoformat(than)
    except ValueError:
        return updated > than


@dataclass(frozen=True)
class EventRevision:
    """A calendar event as one run saw it (a listed or pushed revision), in the order the run saw it.
    ``item_id`` is its row's key when the run queues it; None for one it only notes (filtered, or the
    first baseline's older events), which still says where the event was for a later move."""

    event_id: str
    start: str
    updated: str
    cancelled: bool = False
    item_id: Optional[str] = None
    # Set (the filter window's end, ISO) on a revision whose new start is past the window: its row is
    # inserted only when it moved an event last seen starting before then (``filters.calendar_moved_out``).
    moved_out_of: str = ""
    # An occurrence's ``recurringEventId``; ``recurring``: the item is a series itself (it carries a
    # recurrence, no ``recurringEventId``), whose start is its first occurrence's.
    series: str = ""
    recurring: bool = False
    # An occurrence's ``originalStartTime``: where the series put it. Used as where a moved-out
    # occurrence was only when Hermes never saw it (the provider's own record, never a guess), and to
    # tell a regular occurrence (at its slot) from an exception (moved on its own).
    original_start: str = ""
    # Set (the filter window's end, ISO) on a cancellation listed without its start (an occurrence
    # cancelled on its own may carry only its id, revision, series and ``originalStartTime``): its row is
    # inserted only when where it was, its last seen start (else that ``originalStartTime``), was
    # upcoming inside the window; that start is then the row's own (``filters.calendar_cancelled_slot``).
    cancelled_within: str = ""
    # Whether the user organizes it, as the item says (None: it says nothing, as a cancellation stub
    # may not): kept from what it said before, so the user's own cancellation is never news.
    own: Optional[bool] = None
    # Only a first sighting (the rolling window's slice): saved for an event Hermes never saw, never
    # over what it last saw, and never judged (a change is judged when the change feed reads it).
    seed_only: bool = False
    # Its title as listed ("" when the item says none, as a cancellation stub does): kept beside its
    # start, so a later stub is still named.
    title: str = ""


def _series_moved_out(known: Mapping[str, EventStart], occurrences: Mapping[str, Occurrence],
                      revision: EventRevision, now_iso: str, exceptions: frozenset[str] = frozenset()
                      ) -> tuple[Optional[str], list[str]]:
    """For a series revision whose first start is past the window, judged against the starts saved
    before this run (so its old occurrences' cancellations listed earlier in the run change nothing):
    the earliest start of its regular occurrences that were upcoming inside that window, and their ids
    (no longer there: forgotten). A regular occurrence is one of this series (its own
    ``recurringEventId``) still at its original slot; an exception (moved on its own, e.g. pulled into
    the window from past it) is no evidence and is kept, as is one this run makes an exception
    (``exceptions``, :func:`_fresh_exceptions`). (None, []) when there is none."""
    now, horizon = datetime.fromisoformat(now_iso), datetime.fromisoformat(revision.moved_out_of)
    regular: list[tuple[datetime, str]] = []
    for event_id, (series, original) in occurrences.items():
        saved = known.get(event_id)
        if series != revision.event_id or saved is None or saved[2] or event_id in exceptions:
            continue
        when = _as_time(saved[0], now.tzinfo)
        slot = _as_time(original, now.tzinfo) if original else when
        if when is not None and slot == when and now <= when <= horizon:
            regular.append((when, event_id))
    if not regular:
        return None, []
    return known[min(regular)[1]][0], [event_id for _when, event_id in regular]


def _fresh_exceptions(known: Mapping[str, EventStart], revisions: Sequence[EventRevision]) -> frozenset[str]:
    """The occurrences this run leaves as exceptions (start off their ``originalStartTime``), whatever
    the order their revisions and their series' come in: each occurrence's latest revision in the run
    that is not older than the one it holds (saved, or earlier in the run), as the judging's stale
    guard has it. A seed-only look and a cancellation never make one."""
    latest: dict[str, tuple[str, bool]] = {}
    for revision in revisions:
        if revision.seed_only or not revision.series:
            continue
        held = latest[revision.event_id][0] if revision.event_id in latest else \
            (known[revision.event_id][1] if revision.event_id in known else "")
        if held and revision.updated != held and not revision_newer(revision.updated, held):
            continue  # older than what it holds: never its state
        start, original = _as_time(revision.start, UTC), _as_time(revision.original_start, UTC)
        latest[revision.event_id] = (revision.updated, not revision.cancelled and start is not None
                                     and original is not None and start != original)
    return frozenset(event_id for event_id, (_updated, exception) in latest.items() if exception)


def _prior_start(before: Optional[EventStart], revision: EventRevision) -> str:
    """Where the event was: its last seen start, or, for an occurrence moved past the window that
    Hermes never saw, its ``originalStartTime``; "" when neither (a cancelled one has no move)."""
    if before is not None:
        return before[0] if not before[2] and revision.start else ""
    return revision.original_start if revision.series and revision.moved_out_of and revision.start else ""


@dataclass
class _Judged:
    """What judging a run's revisions found: the earlier start of each move by item key, the item keys
    not to queue (stale, or a moved series' own cancelled occurrences), and the series so moved."""

    moves: dict[str, str]
    skip: set[str]
    moved_series: set[str]
    # Each startless cancellation's start where it was, by item key ("" when not known or already
    # cancelled: nothing to tell).
    slots: dict[str, str] = field(default_factory=dict)
    # Each queued cancellation's title as last seen (its own, else its series' name), by item key.
    titles: dict[str, str] = field(default_factory=dict)


def _judge_revisions(known: dict[str, EventStart], occurrences: dict[str, Occurrence],
                     revisions: Sequence[EventRevision], now_iso: str, own: Optional[set[str]] = None,
                     titles: Optional[_Titles] = None) -> _Judged:
    """Inside the committing transaction, against the account's events as last committed (``known`` and
    ``occurrences``, updated in place, in order): the earlier start of each queued revision that moved
    an event Hermes had seen at another start, by item key, and the item keys of revisions older than
    one already seen (never queued: the calendar has moved past them). The same revision again is
    neither stale nor a move, and never takes back the move an earlier copy of it in the same run
    already found. A series moved past the window moves from its earliest saved regular occurrence,
    judged against the starts as saved before this run; that series' old occurrences cancelled in the
    same run are that one move, not rows of their own; in a later run, the saved series supersedes
    them (:func:`_superseded`). A seed-only revision only fills in an event never seen. ``own`` (updated
    in place by each revision noted): the events and series the user organizes; a startless
    cancellation of one of them has nothing to tell. ``titles`` (likewise updated): each event's title
    as last seen and each series' name (:func:`_series_names`), which name a queued cancellation that
    lists none."""
    own = set() if own is None else own
    titles = _Titles() if titles is None else titles
    accepted: list[EventRevision] = []  # noted, in order: this run's evidence of series names
    unnamed: dict[str, EventRevision] = {}  # queued cancellations listing no title, named at the end
    before_run, occurrences_before_run = dict(known), dict(occurrences)
    fresh = _fresh_exceptions(before_run, revisions)
    masters = _newest_masters(before_run, revisions)
    judged = _Judged({}, set(), set())
    gone: dict[str, str] = {}  # a moved series' regular occurrences -> that series

    def superseded(revision: EventRevision) -> bool:
        return _superseded(known, occurrences, masters, revision)

    for revision in revisions:
        if revision.seed_only:
            if revision.event_id not in known and revision.start and not superseded(revision):
                _note(known, occurrences, revision, own, titles)
                accepted.append(revision)
            continue
        before = known.get(revision.event_id)
        if (before is not None and before[1] and revision.updated != before[1]
                and not revision_newer(revision.updated, before[1])) or superseded(revision):
            if revision.item_id:
                judged.skip.add(revision.item_id)  # an older revision delivered late
            continue
        if revision.item_id and revision.recurring and revision.moved_out_of and not revision.cancelled \
                and revision.item_id not in judged.moves:
            first, regular = _series_moved_out(before_run, occurrences_before_run, revision, now_iso, fresh)
            if first:
                judged.moves[revision.item_id] = first
                judged.moved_series.add(revision.event_id)
                # dropped at the end of the run: a late revision still meets its saved one
                gone.update(dict.fromkeys(regular, revision.event_id))
        elif revision.item_id and (prior := _prior_start(before, revision)) and revision.start != prior \
                and not revision.cancelled and (before is None or revision.updated != before[1]):
            judged.moves.setdefault(revision.item_id, prior)
        if revision.item_id and revision.cancelled_within and revision.item_id not in judged.slots:
            # Where it was: its last seen start; never seen, its series' slot; already cancelled, or the
            # user's own meeting: no news.
            judged.slots[revision.item_id] = "" if own & {revision.event_id, revision.series} else \
                revision.original_start if before is None else before[0] if not before[2] else ""
        if revision.item_id and revision.cancelled and not revision.title.strip():
            unnamed.setdefault(revision.item_id, revision)
        _note(known, occurrences, revision, own, titles)
        accepted.append(revision)

    def after_move(updated: str, series: str) -> bool:
        """Edited after its series' move (newer than the newest master): its own, never the move's."""
        held = masters.get(series) or known.get(series)
        return held is not None and bool(held[1]) and revision_newer(updated, held[1])

    for event_id, series in gone.items():  # a cancellation listed before the series kept it as cancelled: gone too
        if not ((saved := known.get(event_id)) and after_move(saved[1], series)):
            known.pop(event_id, None)
            occurrences.pop(event_id, None)
    _series_names(titles, accepted)
    judged.titles = {item_id: titles.name(r.event_id, r.series) for item_id, r in unnamed.items()}
    judged.skip |= {r.item_id for r in revisions if r.item_id and r.cancelled
                    and not after_move(r.updated, r.series or gone.get(r.event_id, "")) and (
        r.event_id in gone or (r.series in judged.moved_series and not _exception(occurrences_before_run, before_run, r)))}
    return judged


def _newest_masters(known: Mapping[str, EventStart], revisions: Sequence[EventRevision]) -> dict[str, EventStart]:
    """Each event's newest revision in the run that is not older than the one saved (the stale guard's
    rule), whatever the order: what an occurrence of a series is judged against, so a series' master
    listed after its occurrences still supersedes them. A seed-only look, an occurrence and an item with
    no start are never a master."""
    newest: dict[str, EventStart] = {}
    for revision in revisions:
        if revision.seed_only or revision.series or not revision.start:
            continue
        held = newest.get(revision.event_id) or known.get(revision.event_id)
        if held is not None and held[1] and not revision_newer(revision.updated, held[1]):
            continue
        newest[revision.event_id] = (revision.start, revision.updated, revision.cancelled)
    return newest


def _superseded(known: Mapping[str, EventStart], occurrences: Mapping[str, Occurrence],
                masters: Mapping[str, EventStart], revision: EventRevision) -> bool:
    """Whether an occurrence revision is outdated by its series: at its original slot (or cancelled
    there), that slot before the series' first start, and the revision no newer than the series'
    (``revision_newer``: one with no revision is older than any). The series is its newest master,
    in the run (``masters``, any order) or as saved. A series' first start is its earliest slot, so one
    that has moved past this slot no longer has it; a revision read before that move would otherwise
    bring the old meeting back. An exception (off its slot, as listed or as saved), an edit newer than
    the series, and any occurrence of a series with no known revision are never superseded. Bounded
    by the saved starts: the series' own entry is the version kept."""
    held = (masters.get(revision.series) or known.get(revision.series)) if revision.series else None
    return not _exception(occurrences, known, revision) and \
        _slot_superseded(held, revision.original_start, revision.start, revision.updated)


def _slot_superseded(master: Optional[EventStart], original: str, start: str, updated: str) -> bool:
    """Whether an occurrence at ``start`` (none: a cancellation without one) of revision ``updated``,
    whose series put it at ``original``, is a regular slot its series ``master`` no longer has: at that
    slot, the slot before the master's first start, and no newer than the master (``revision_newer``:
    none is older than any). False for an exception (off its slot), a newer edit, or an unknown master."""
    if master is None or not master[1]:
        return False
    slot = _as_time(original, UTC)
    if slot is None or revision_newer(updated, master[1]):
        return False
    first, when = _as_time(master[0], UTC), _as_time(start, UTC)
    return first is not None and slot < first and when in (None, slot)


def _exception(occurrences: Mapping[str, Occurrence], known: Mapping[str, EventStart], revision: EventRevision) -> bool:
    """Whether the occurrence was, as last saved, an exception (its start off its original slot)."""
    saved, occurrence = known.get(revision.event_id), occurrences.get(revision.event_id)
    if saved is None or occurrence is None or not occurrence[1]:
        return False
    return _as_time(saved[0], UTC) != _as_time(occurrence[1], UTC)


def _note(known: dict[str, EventStart], occurrences: dict[str, Occurrence], revision: EventRevision,
          own: Optional[set[str]] = None, titles: Optional[_Titles] = None) -> None:
    if titles is not None and revision.title.strip():  # a stub that names nothing keeps the title known
        titles.events[revision.event_id] = revision.title.strip()[:TITLE_CHARS]
    if own is not None and revision.own is not None:  # an item that says nothing keeps what was known
        # An occurrence's organizer is its series' too: a stub of one never seen is still known.
        for event_id in filter(None, (revision.event_id, revision.series)):
            (own.add if revision.own else own.discard)(event_id)
    start = revision.start
    if not start and revision.cancelled:
        # A cancellation listed without its start is kept where it was (its last seen start, else its
        # series' slot), so an edit from before it, delivered late, is still known as older.
        held = known.get(revision.event_id)
        start = held[0] if held is not None else revision.original_start
    if not start:
        known.pop(revision.event_id, None)  # nothing to keep it by
        return
    known[revision.event_id] = (start, revision.updated, revision.cancelled)
    if revision.series:
        occurrences[revision.event_id] = (revision.series, revision.original_start)


def _save_starts(conn: sqlite3.Connection, account: str, known: Mapping[str, EventStart],
                 occurrences: Mapping[str, Occurrence], now_iso: str, own: AbstractSet[str] = frozenset(),
                 titles: Optional[_Titles] = None) -> None:
    """Upcoming events only (a day of slack), at most ``EVENT_STARTS_KEEP`` (the soonest), each as the
    three-field list every version reads; the kept occurrences' series beside them, which of the kept
    events and those series the user organizes, and their titles (bounded by them, never more). A
    regular slot its saved series no longer has (:func:`_slot_superseded`) is never kept: it neither
    takes the cap nor is evidence of a later series move."""
    horizon = _day_before(now_iso)
    kept = sorted(((k, v) for k, v in known.items() if _start_after(v[0], horizon) and not (
        k in occurrences and _slot_superseded(known.get(occurrences[k][0]), occurrences[k][1], v[0], v[1]))),
                  key=lambda kv: (kv[1][0], kv[0]))[:EVENT_STARTS_KEEP]
    series: dict[str, Any] = {k: list(occurrences[k]) for k, _v in kept if k in occurrences}
    kept_ids = {k for k, _v in kept}
    bound = kept_ids | {v[0] for v in series.values()}
    if mine := sorted(own & bound):
        series[_OWN] = {"ids": mine}
    titles = titles or _Titles()
    named = {k: v for k, v in titles.events.items() if k in kept_ids and v}
    names = {k: list(v) for k, v in titles.series.items() if k in bound}
    if named or names:
        series[_TITLES] = {"by_id": named, "series": names}
    for key, value in ((event_starts_key(account), {k: list(v) for k, v in kept}), (event_series_key(account), series)):
        conn.execute("INSERT OR REPLACE INTO awareness_state (key, value, updated_at) VALUES (?, ?, ?)",
                     (key, json.dumps(value, sort_keys=True), now_iso))


def _unseen_title(start: str) -> str:
    """The name of a cancelled meeting whose title is not known (never seen, or kept by a version that
    kept none): when it was, its offset kept (an all-day one, its date), as triage and the digest show
    a title."""
    try:
        when = datetime.fromisoformat(start)
    except ValueError:
        when = None
    if when is None:
        return "Cancelled meeting (title unavailable)"
    shown = when.isoformat(timespec="minutes").replace("T", " ") if "T" in start else when.date().isoformat()
    return f"Cancelled meeting at {shown} (title unavailable)"


def _was_upcoming(start: Optional[str], horizon_iso: str, now_iso: str) -> bool:
    """Whether a moved event's earlier ``start`` was upcoming: inside the filter window that ends at
    ``horizon_iso`` (a day of slack before now, as the kept starts have)."""
    if not start or not _start_after(start, _day_before(now_iso)):
        return False
    return not _start_after(start, datetime.fromisoformat(horizon_iso) + timedelta(microseconds=1))


def _slot_upcoming(start: str, horizon_iso: str, now_iso: str) -> bool:
    """Whether a cancelled meeting that was at ``start`` was upcoming as the filter judges a live one:
    not over (an all-day date lasts its day; a timed start with no end known, from that start) and
    starting before the window's end ``horizon_iso``."""
    now = datetime.fromisoformat(now_iso)
    when = _as_time(start, now.tzinfo) if start else None
    if when is None:
        return False
    ends = when + timedelta(days=1) if "T" not in start else when
    return ends >= now and when < datetime.fromisoformat(horizon_iso)


def _as_time(start: str, tz: Any) -> Optional[datetime]:
    try:
        when = datetime.fromisoformat(start)
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=tz)


def _day_before(now_iso: str) -> datetime:
    return datetime.fromisoformat(now_iso) - timedelta(days=1)


def _start_after(start: str, horizon: datetime) -> bool:
    try:
        when = datetime.fromisoformat(start)
    except ValueError:
        try:
            when = datetime.fromisoformat(start)  # an all-day date
        except ValueError:
            return False
    if when.tzinfo is None:
        when = when.replace(tzinfo=horizon.tzinfo)
    return when >= horizon


def moved_out_key(account: str) -> str:
    """The awareness_state key of an account's listing past the window (``awareness.pull._moved_out``):
    its own cursor and, while unfinished, its page token and frozen query."""
    return f"moved_out:{account}"


def window_slice_key(account: str) -> str:
    """The awareness_state key of the account's rolling-window slice listing (where the window's end
    was last read to, and, while unfinished, its page token and frozen query)."""
    return f"window_slice:{account}"


def resume_key(account: str) -> str:
    """The awareness_state key of an account's unfinished backlog (where its next tick resumes)."""
    return f"resume:{account}"


def detail_progress_key(account: str) -> str:
    """The awareness_state key of the items a cut-short tick already read in full past its cursor
    (``awareness.pull``): kept with the cursor and watch they were read at, so the next tick reads on
    past them when the cursor could not move (a Gmail history record bigger than the detail budget)."""
    return f"detail_progress:{account}"


def coverage_gap_key(account: str) -> str:
    """The awareness_state key of the span an account's feed could no longer read (its cursor was older
    than the provider keeps changes, so it restarted from a recent bound): ``{app, since, until}``,
    until the user is told (``awareness.notices``)."""
    return f"coverage_gap:{account}"


def note_coverage_gap(account: str, app: str, since: str, until: str) -> None:
    """Record that changes of ``account`` between ``since`` and ``until`` may have been missed, widened
    over one not told yet. Called inside the tick's commit (``awareness.pull.current_watch``)."""
    with _transaction() as conn:
        _note_coverage_gap_in(conn, account, app, since, until)


def _note_coverage_gap_in(conn: sqlite3.Connection, account: str, app: str, since: str, until: str) -> None:
    key = coverage_gap_key(account)
    row = conn.execute("SELECT value FROM awareness_state WHERE key=?", (key,)).fetchone()
    try:
        held = json.loads(row["value"]) if row is not None else {}
    except ValueError:
        held = {}
    if isinstance(held, dict) and isinstance(held.get("since"), str) and isinstance(held.get("until"), str):
        since, until = min(since, held["since"], key=_instant_key), max(until, held["until"], key=_instant_key)
    write_state_in(conn, key, json.dumps({"app": app, "since": since, "until": until}))


def _instant_key(stamp: str) -> float:
    try:
        parsed = datetime.fromisoformat(stamp)
    except ValueError:
        return 0.0
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).timestamp()


def read_cursor(account: str) -> Optional[str]:
    with _transaction() as conn:
        row = conn.execute("SELECT cursor FROM awareness_cursors WHERE account=?", (account,)).fetchone()
    return row["cursor"] if row is not None else None


def commit_tick(account: str, changes: Sequence[Change], cursor: Optional[str], *,
                source: ChangeSource = ChangeSource.pull,
                event_revisions: Sequence[EventRevision] = (), dropped: Optional[set[str]] = None,
                state: Mapping[str, Optional[str]] = MappingProxyType({}),
                gaps: Sequence[tuple[str, str, str]] = ()) -> int:
    """Insert ``changes``, judge and note ``event_revisions`` (calendar events as this run saw them,
    queued or not) and then store ``cursor``, in ONE transaction; returns how many were new. A run
    stopped before this leaves all three as they were, so its retry sees the same moves.

    ``state`` (awareness_state key -> value, None deletes it: the tick's backlog, detail progress and
    side listings) and ``gaps`` (``(app, since, until)`` spans for :func:`note_coverage_gap`) commit in
    the same transaction, so a crash never keeps a listing's new cursor without the gap it skipped.

    Whether a calendar revision is stale and where a moved event was are decided here, against what
    the account last committed, never against what a run read before it: a pull and a push committing
    revisions of one event in either order queue only the current ones, each saying where it was. A
    stale revision's row is not inserted; a moved one's summary carries ``moved_from``.

    An item already queued for this account is skipped (idempotent on ``(account, item_id)``). The
    cursor is written only after every insert succeeded; ``None`` leaves the stored cursor alone.
    ``dropped`` (when given) collects the changes judged here not to queue: stale, or past the window
    without having moved out of it, so a caller counts them as filtered."""
    now = _hermes_now().isoformat()
    added = 0
    with _transaction() as conn:
        moves: dict[str, str] = {}
        stale: set[str] = set()
        slots: dict[str, str] = {}
        names: dict[str, str] = {}
        if event_revisions:
            saved = {key: row["value"] for key in (event_starts_key(account), event_series_key(account))
                     if (row := conn.execute("SELECT value FROM awareness_state WHERE key=?", (key,)).fetchone())}
            known, occurrences = _load_starts(saved.get(event_starts_key(account)), saved.get(event_series_key(account)))
            own = _load_own(saved.get(event_series_key(account)))
            titles = _load_titles(saved.get(event_series_key(account)))
            judged = _judge_revisions(known, occurrences, event_revisions, now, own, titles)
            moves, stale, slots, names = judged.moves, judged.skip, judged.slots, judged.titles
            _save_starts(conn, account, known, occurrences, now, own, titles)
        moved_out = {r.item_id: r.moved_out_of for r in event_revisions if r.item_id and r.moved_out_of}
        cancelled_within = {r.item_id: r.cancelled_within for r in event_revisions if r.item_id and r.cancelled_within}
        for change in changes:
            if change.item_id in stale or (change.item_id in moved_out and not _was_upcoming(
                    moves.get(change.item_id), moved_out[change.item_id], now)) or (
                    change.item_id in cancelled_within and not _slot_upcoming(
                        slots.get(change.item_id, ""), cancelled_within[change.item_id], now)):
                # Stale, past the window and not moved out of it, or a cancellation of a meeting that
                # was not upcoming: as filtered as any distant event.
                if dropped is not None:
                    dropped.add(change.item_id)
                continue
            summary = {k: v for k, v in change.summary.items() if k != "moved_from"} if event_revisions \
                else dict(change.summary)
            if change.item_id in moves:
                summary["moved_from"] = moves[change.item_id]
            if change.item_id in cancelled_within:
                summary.setdefault("start", slots[change.item_id])  # the stub carries none
            if change.item_id in names and not str(summary.get("title") or "").strip():
                # Named by what was last seen; a meeting whose title is not known, by when it was.
                summary["title"] = names[change.item_id] or _unseen_title(str(summary.get("start") or ""))
            cur = conn.execute(
                """INSERT OR IGNORE INTO awareness_changes
                   (account, app, item_id, kind, summary, received_at, source, state)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'new')""",
                (account, change.app, change.item_id, change.kind,
                 json.dumps(summary, ensure_ascii=False), now, source.value))
            added += cur.rowcount or 0
        if cursor is not None:
            # ``updated_at`` is when the cursor last moved (``awareness.pull`` dates an expired history's
            # gap from it), so a tick that stored the same cursor again keeps the original time.
            conn.execute(
                """INSERT INTO awareness_cursors (account, cursor, updated_at) VALUES (?, ?, ?)
                   ON CONFLICT(account) DO UPDATE SET cursor=excluded.cursor,
                   updated_at=CASE WHEN awareness_cursors.cursor IS excluded.cursor
                                   THEN awareness_cursors.updated_at ELSE excluded.updated_at END""",
                (account, cursor, now))
        for key, value in state.items():
            if value is None:
                conn.execute("DELETE FROM awareness_state WHERE key=?", (key,))
            else:
                write_state_in(conn, key, value)
        for app, since, until in gaps:
            _note_coverage_gap_in(conn, account, app, since, until)
    return added


def advance_cursor(account: str, expected: Optional[str], cursor: str) -> bool:
    """Store ``cursor`` only if the stored one is still ``expected`` (None: none stored), in one
    transaction: two readers of the same feed can never move it back. False when another moved it."""
    now = _hermes_now().isoformat()
    with _transaction() as conn:
        row = conn.execute("SELECT cursor FROM awareness_cursors WHERE account=?", (account,)).fetchone()
        if (row["cursor"] if row is not None else None) != expected:
            return False
        conn.execute("""INSERT INTO awareness_cursors (account, cursor, updated_at) VALUES (?, ?, ?)
                        ON CONFLICT(account) DO UPDATE SET cursor=excluded.cursor, updated_at=excluded.updated_at""",
                     (account, cursor, now))
    return True


def claim_interval(key: str, now_iso: str, every_seconds: float) -> bool:
    """Whether the work keyed ``key`` is due (``every_seconds`` since the last claim) and, if so, claim
    it now, in one transaction: of several concurrent callers exactly one gets True."""

    with _transaction() as conn:
        row = conn.execute("SELECT value FROM awareness_state WHERE key=?", (key,)).fetchone()
        if row is not None and (datetime.fromisoformat(now_iso) - datetime.fromisoformat(row["value"])
                                ).total_seconds() < every_seconds:
            return False
        conn.execute("""INSERT INTO awareness_state (key, value, updated_at) VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
                     (key, now_iso, now_iso))
    return True


def list_changes(state: Optional[ChangeState] = ChangeState.new, *, limit: int = 100) -> list[QueuedChange]:
    """Oldest first; ``state=None`` lists every row."""
    where, params = ("", ()) if state is None else (" WHERE state=?", (state.value,))
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT * FROM awareness_changes" + where + " ORDER BY received_at, rowid LIMIT ?",
            (*params, int(limit))).fetchall()
    return [QueuedChange.from_row(row) for row in rows]


def latest_of_app(app: str, *, limit: int = 200) -> list[QueuedChange]:
    """The newest ``limit`` rows of one app, any state (the triage's calendar context)."""
    with _transaction() as conn:
        rows = conn.execute("SELECT * FROM awareness_changes WHERE app=? ORDER BY received_at DESC, rowid DESC LIMIT ?",
                            (app, int(limit))).fetchall()
    return [QueuedChange.from_row(row) for row in rows]


def change_of(account: str, item_id: str) -> Optional[QueuedChange]:
    """The row of one item, any state, or None."""
    with _transaction() as conn:
        row = conn.execute("SELECT * FROM awareness_changes WHERE account=? AND item_id=?", (account, item_id)).fetchone()
    return QueuedChange.from_row(row) if row is not None else None


def recent_changes(*, limit: int = 500) -> list[QueuedChange]:
    """The newest ``limit`` rows of every app, any state."""
    with _transaction() as conn:
        rows = conn.execute("SELECT * FROM awareness_changes ORDER BY received_at DESC, rowid DESC LIMIT ?",
                            (int(limit),)).fetchall()
    return [QueuedChange.from_row(row) for row in rows]


def drain_changes(*, limit: int = 100) -> list[QueuedChange]:
    """Take the oldest ``new`` changes and mark them ``drained`` atomically: the seam the triage
    step consumes. Two drains never return the same row."""
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT * FROM awareness_changes WHERE state='new' ORDER BY received_at, rowid LIMIT ?",
            (int(limit),)).fetchall()
        conn.executemany("UPDATE awareness_changes SET state='drained' WHERE account=? AND item_id=?",
                         [(row["account"], row["item_id"]) for row in rows])
    return [replace(QueuedChange.from_row(row), state=ChangeState.drained) for row in rows]



def waiting_for_triage() -> tuple[int, Optional[str]]:
    """How many rows wait for triage (``new``, or ``drained`` by a tick that crashed), and when the
    oldest was queued (None: none wait)."""
    with _transaction() as conn:
        row = conn.execute("SELECT COUNT(*) AS n, MIN(received_at) AS oldest FROM awareness_changes "
                           "WHERE state = 'new' OR (state = 'drained' AND claimed_until <= ?)",
                           (time.time(),)).fetchone()
    return int(row["n"]), row["oldest"]


def release_for_triage(changes: Sequence[QueuedChange]) -> None:
    """Give rows :func:`take_for_triage` took back, untriaged (the call they were for did not run)."""
    with _transaction() as conn:
        conn.executemany("UPDATE awareness_changes SET state='new', claimed_until=0 WHERE account=? AND item_id=? "
                         "AND state='drained'", [(c.account, c.item_id) for c in changes])


# How long a triage holds the rows it took: well past a triage call's own bound, so only a run that
# died leaves them to the next.
TRIAGE_LEASE_SECONDS = 15 * 60


def take_for_triage(*, limit: int = 50) -> list[QueuedChange]:
    """The next triage batch, exclusively: rows a dead earlier run left ``drained`` (its lease expired),
    then ``new`` ones, marked ``drained`` under a fresh lease in the same transaction, so two runs never
    triage the same row and a crashed run's rows are recovered once its lease ends."""
    clock = time.time()
    with _transaction() as conn:
        rows = conn.execute(
            """SELECT * FROM awareness_changes
               WHERE state = 'new' OR (state = 'drained' AND claimed_until <= ?)
               ORDER BY CASE state WHEN 'drained' THEN 0 ELSE 1 END, received_at, rowid LIMIT ?""",
            (clock, int(limit))).fetchall()
        conn.executemany("UPDATE awareness_changes SET state='drained', claimed_until=? WHERE account=? AND item_id=?",
                         [(clock + TRIAGE_LEASE_SECONDS, row["account"], row["item_id"]) for row in rows])
    return [replace(QueuedChange.from_row(row), state=ChangeState.drained) for row in rows]


@dataclass(frozen=True)
class StateChange:
    account: str
    item_id: str
    state: ChangeState
    verdict: Optional[Verdict] = None
    reason: Optional[str] = None
    held: Optional[Held] = None


def set_states(changes: Sequence[StateChange], *, triaged: bool = False) -> None:
    """Move rows to their next state in one transaction; ``verdict``/``reason``/``held`` left None keep
    the stored value. ``triaged`` stamps ``triaged_at``."""
    with _transaction() as conn:
        set_states_in(conn, changes, triaged=triaged)


def set_states_in(conn: sqlite3.Connection, changes: Sequence[StateChange], *, triaged: bool = False) -> None:
    """``set_states`` inside the caller's transaction (``transaction()``)."""
    now = _hermes_now().isoformat()
    conn.executemany(
        """UPDATE awareness_changes SET state=?, verdict=COALESCE(?, verdict), reason=COALESCE(?, reason),
                  held=COALESCE(?, held), triaged_at=CASE WHEN ? THEN ? ELSE triaged_at END, handled_at=?
           WHERE account=? AND item_id=?""",
        [(c.state.value, c.verdict.value if c.verdict else None, c.reason,
          c.held.value if c.held else None, int(triaged), now, now, c.account, c.item_id) for c in changes])


def list_in_states(*states: ChangeState, limit: Optional[int] = None) -> list[QueuedChange]:
    """Every row in ``states`` (oldest first), or the oldest ``limit``."""
    marks = ",".join("?" for _ in states)
    with _transaction() as conn:
        rows = conn.execute(
            f"SELECT * FROM awareness_changes WHERE state IN ({marks}) ORDER BY received_at, rowid LIMIT ?",
            (*(s.value for s in states), -1 if limit is None else int(limit))).fetchall()
    return [QueuedChange.from_row(row) for row in rows]


def record_event(kind: str, *, account: str = "", items: int = 0, filtered: int = 0, cost_usd: float = 0.0,
                 ref: str = "", model: str = "") -> None:
    with _transaction() as conn:
        record_event_in(conn, kind, account=account, items=items, filtered=filtered, cost_usd=cost_usd, ref=ref,
                        model=model)


def record_event_in(conn: sqlite3.Connection, kind: str, *, account: str = "", items: int = 0, filtered: int = 0,
                    cost_usd: float = 0.0, ref: str = "", model: str = "") -> None:
    """``record_event`` inside the caller's transaction (``transaction()``)."""
    conn.execute("INSERT INTO awareness_events (at, kind, account, items, filtered, cost_usd, ref, model) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                 (_hermes_now().isoformat(), kind, account, int(items), int(filtered), float(cost_usd), ref, model))


def reserve_call(rows: Sequence[tuple[str, str, int]], ref: str, *, counted_kinds: Sequence[str], limit: int,
                 since_iso: str) -> bool:
    """Record ``rows`` (``(kind, account, items)``, one call's reservation under ``ref``) only if fewer
    than ``limit`` distinct calls of ``counted_kinds`` were made since ``since_iso``; True when
    recorded. One immediate transaction, so a tick and a user's turn spending the same daily limit
    can never both take its last call."""
    marks = ",".join("?" for _ in counted_kinds)
    with _transaction() as conn:
        used = conn.execute(f"SELECT COUNT(DISTINCT ref) FROM awareness_events WHERE kind IN ({marks}) "
                            "AND julianday(at) >= julianday(?)", (*counted_kinds, since_iso)).fetchone()[0]
        if used >= limit:
            return False
        at = _hermes_now().isoformat()
        conn.executemany("INSERT INTO awareness_events (at, kind, account, items, filtered, cost_usd, ref) "
                         "VALUES (?, ?, ?, ?, 0, 0.0, ?)", [(at, kind, account, int(items), ref) for kind, account, items in rows])
    return True


def events_since(since_iso: str) -> list[dict]:
    """Events at or after ``since_iso`` (compared as instants: stored stamps carry their offset)."""
    with _transaction() as conn:
        rows = conn.execute("SELECT * FROM awareness_events WHERE julianday(at) >= julianday(?) ORDER BY at",
                            (since_iso,)).fetchall()
    return [dict(row) for row in rows]


_WATCH_SINCE = "evidence_since:"  # awareness_state: a retired watch's evidence ends here (``retire_account``)


def watch_generation(account: str) -> Optional[str]:
    """Which watch of ``account`` this is: its retirement mark (None before any stop). Every stop's
    cleanup (``retire_account``) moves it, so a run that captured it before reading and finds it
    unchanged at its end ran inside one watch (``awareness.pull.current_watch``)."""
    held = read_state(_WATCH_SINCE + account)
    return held[0] if held is not None else None


def end_watch_generation(account: str) -> None:
    """End the account's current watch now (call under ``watch_change_lock`` with the consent
    withdrawal): a run begun in it keeps nothing, also when the account is watched again before the
    stop's cleanup (``retire_account``, which moves the mark again) runs, or instead of it."""
    with _transaction() as conn:
        _end_watch(conn, account)


def _end_watch(conn: sqlite3.Connection, account: str) -> None:
    now = _hermes_now().isoformat()
    conn.execute("INSERT OR REPLACE INTO awareness_state (key, value, updated_at) VALUES (?, ?, ?)",
                 (_WATCH_SINCE + account, now, now))


def latest_evidence() -> dict[str, dict]:
    """Per account, what actually happened last (never what was only set up): the newest change
    received (``received_at``, ``source`` push/pull, triage ``verdict``/``reason``), and the newest
    tick that read it (``checked_at``). For status panels.

    Only since the account's current watch began: a stopped watch's ticks and rows (kept for the day's
    counts and for deduplication) are never evidence for a later one (``retire_account``). Stamps are
    compared as parsed instants, exactly (SQLite's julianday rounds to the millisecond)."""
    with _transaction() as conn:
        changes = conn.execute("SELECT account, received_at, source, verdict, reason FROM awareness_changes").fetchall()
        ticks = conn.execute("SELECT account, at FROM awareness_events WHERE kind = 'tick' AND account != ''").fetchall()
        marks = conn.execute("SELECT key, value FROM awareness_state WHERE substr(key, 1, ?) = ?",
                             (len(_WATCH_SINCE), _WATCH_SINCE)).fetchall()
    since = {row["key"][len(_WATCH_SINCE):]: datetime.fromisoformat(row["value"]) for row in marks}

    def fresh(account: str, stamp: str) -> Optional[datetime]:
        at = datetime.fromisoformat(stamp)
        mark = since.get(account)
        return at if mark is None or at > mark else None

    newest: dict[str, tuple[datetime, Any]] = {}
    pushed: dict[str, tuple[datetime, str]] = {}
    checked: dict[str, tuple[datetime, str]] = {}
    for row in changes:
        if (at := fresh(row["account"], row["received_at"])) is None:
            continue
        if row["account"] not in newest or at > newest[row["account"]][0]:
            newest[row["account"]] = (at, row)
        if row["source"] == "push" and (row["account"] not in pushed or at > pushed[row["account"]][0]):
            pushed[row["account"]] = (at, row["received_at"])
    for row in ticks:
        if (at := fresh(row["account"], row["at"])) is not None and (
                row["account"] not in checked or at > checked[row["account"]][0]):
            checked[row["account"]] = (at, row["at"])
    out: dict[str, dict] = defaultdict(dict)
    for account, (_at, row) in newest.items():
        out[account].update(received_at=row["received_at"], source=row["source"],
                            verdict=row["verdict"] or "", reason=row["reason"] or "")
    for account, (_at, stamp) in checked.items():
        out[account]["checked_at"] = stamp
    for account, (_at, stamp) in pushed.items():
        out[account]["pushed_at"] = stamp
    return dict(out)


def count_changes_since(since_iso: str) -> dict[str, int]:
    with _transaction() as conn:
        rows = conn.execute("SELECT account, COUNT(*) AS n FROM awareness_changes "
                            "WHERE julianday(received_at) >= julianday(?) GROUP BY account", (since_iso,)).fetchall()
    return {row["account"]: int(row["n"]) for row in rows}


def hold_untriaged(held: Held, reason: str) -> dict[str, int]:
    """Send every row still waiting for triage straight to the digest, unsorted; per-account counts."""
    now = _hermes_now().isoformat()
    with _transaction() as conn:
        free = "(state = 'new' OR (state = 'drained' AND claimed_until <= ?))"  # never a running triage's rows
        clock = time.time()
        rows = conn.execute(f"SELECT account, COUNT(*) AS n FROM awareness_changes WHERE {free} "
                            "GROUP BY account", (clock,)).fetchall()
        conn.execute(f"""UPDATE awareness_changes SET state='digest', verdict='digest', reason=?, held=?,
                               triaged_at=?, handled_at=? WHERE {free}""",
                     (reason, held.value, now, now, clock))
    return {row["account"]: int(row["n"]) for row in rows}


# Rows in an end state are kept this long (so a feed re-delivering an item stays deduplicated), then
# deleted; events are kept for the digest's look-back and `hermes awareness status`.
DONE_ROWS_KEEP_DAYS = 7
EVENTS_KEEP_DAYS = 30
# Rows still waiting (for triage, a wake or the digest) are bounded too, so a flood or a paused digest
# job cannot grow the file without end: past this many per account the oldest unsorted ones go first.
PENDING_ROWS_PER_ACCOUNT = 5000
PENDING_ROWS_KEEP_DAYS = 30


def prune(now_iso: str) -> int:
    """Delete finished rows older than ``DONE_ROWS_KEEP_DAYS``, pending rows older than
    ``PENDING_ROWS_KEEP_DAYS`` or past ``PENDING_ROWS_PER_ACCOUNT``, and old events; returns how many
    rows went. Dropped pending rows are counted in a ``dropped`` event per account."""
    removed = 0
    with _transaction() as conn:
        removed += int(conn.execute(
            """DELETE FROM awareness_changes WHERE state IN ('woken', 'ignored', 'digested')
               AND julianday(COALESCE(handled_at, received_at)) < julianday(?) - ?""",
            (now_iso, DONE_ROWS_KEEP_DAYS)).rowcount or 0)
        dropped: dict[str, int] = {}
        for row in conn.execute("""SELECT account, COUNT(*) AS n FROM awareness_changes WHERE state NOT IN ('woken', 'ignored', 'digested') GROUP BY account""").fetchall():
            old = conn.execute(
                """DELETE FROM awareness_changes WHERE account=? AND state IN ('new', 'drained', 'wake', 'digest')
                   AND julianday(received_at) < julianday(?) - ?""", (row["account"], now_iso, PENDING_ROWS_KEEP_DAYS))
            excess = int(row["n"]) - int(old.rowcount or 0) - PENDING_ROWS_PER_ACCOUNT
            if excess > 0:
                # Unsorted overflow first, then the oldest of the rest; a needs_now row waiting for its wake last.
                conn.execute(
                    """DELETE FROM awareness_changes WHERE rowid IN (
                         SELECT rowid FROM awareness_changes WHERE account=? AND state IN ('new', 'drained', 'digest', 'wake')
                         ORDER BY CASE WHEN held='triage_limit' THEN 0 WHEN state='wake' THEN 2 ELSE 1 END,
                                  received_at, rowid LIMIT ?)""", (row["account"], excess))
            gone = int(old.rowcount or 0) + max(0, excess)
            if gone:
                dropped[row["account"]] = gone
        for account, n in dropped.items():
            conn.execute("INSERT INTO awareness_events (at, kind, account, items) VALUES (?, 'dropped', ?, ?)",
                         (now_iso, account, n))
            removed += n
        conn.execute("DELETE FROM awareness_events WHERE julianday(at) < julianday(?) - ?", (now_iso, EVENTS_KEEP_DAYS))
    return removed


def known_item_ids(account: str, item_ids: Sequence[str]) -> set[str]:
    """Which of ``item_ids`` this account already has a row for (in any state)."""
    if not item_ids:
        return set()
    with _transaction() as conn:
        found: set[str] = set()
        for start in range(0, len(item_ids), 500):
            chunk = list(item_ids[start:start + 500])
            marks = ",".join("?" for _ in chunk)
            found.update(row["item_id"] for row in conn.execute(
                f"SELECT item_id FROM awareness_changes WHERE account=? AND item_id IN ({marks})", (account, *chunk)))
    return found


def has_rows_in_flight(account: str) -> bool:
    """Whether a triage (``drained``) or a wake (``wake``) may hold rows of ``account`` by key."""
    with _transaction() as conn:
        row = conn.execute("SELECT 1 FROM awareness_changes WHERE account=? AND state IN ('drained', 'wake') LIMIT 1",
                           (account,)).fetchone()
    return row is not None


def rekey_account(old: str, new: str) -> None:
    """Move an account's rows, cursor and events from key ``old`` to ``new`` (its connection id).
    Rows already under ``new`` win, so a re-key that ran before is never doubled."""
    with _transaction() as conn:
        conn.execute("UPDATE OR IGNORE awareness_changes SET account=? WHERE account=?", (new, old))
        conn.execute("DELETE FROM awareness_changes WHERE account=?", (old,))
        conn.execute("UPDATE OR IGNORE awareness_cursors SET account=? WHERE account=?", (new, old))
        conn.execute("DELETE FROM awareness_cursors WHERE account=?", (old,))
        conn.execute("UPDATE awareness_events SET account=? WHERE account=?", (new, old))
        # A series index describes one snapshot of starts. Never attach it to a
        # different snapshot, including a destination saved before indexes existed.
        moved = conn.execute("UPDATE OR IGNORE awareness_state SET key=? WHERE key=?",
                             (event_starts_key(new), event_starts_key(old)))
        if moved.rowcount:
            conn.execute("DELETE FROM awareness_state WHERE key=?", (event_series_key(new),))
            conn.execute("UPDATE awareness_state SET key=? WHERE key=?", (event_series_key(new), event_series_key(old)))
        conn.execute("DELETE FROM awareness_state WHERE key IN (?, ?)", (event_starts_key(old), event_series_key(old)))
        for key in (resume_key, moved_out_key, window_slice_key, detail_progress_key):
            conn.execute("UPDATE OR IGNORE awareness_state SET key=? WHERE key=?", (key(new), key(old)))
            conn.execute("DELETE FROM awareness_state WHERE key=?", (key(old),))
        for prefix in (_WATCH_SINCE, "checkin_through:"):
            conn.execute("UPDATE OR IGNORE awareness_state SET key=? WHERE key=?", (prefix + new, prefix + old))
            conn.execute("DELETE FROM awareness_state WHERE key=?", (prefix + old,))
        _rekey_agenda(conn, old, new)


def _rekey_agenda(conn: sqlite3.Connection, old: str, new: str) -> None:
    """The rebuild's agenda entries read from ``old`` name ``new``, so the account's queued rows still
    match them (``triage._agenda`` matches account and event id). Every other entry (another
    account's, one saved without an account, anything not an entry) is kept as it is; an agenda that
    is not a JSON list is left alone."""
    row = conn.execute("SELECT value FROM awareness_state WHERE key=?", (STATE_AGENDA,)).fetchone()
    try:
        entries = json.loads(row["value"]) if row is not None else None
    except (TypeError, ValueError):
        return
    if not isinstance(entries, list):
        return
    moved = [{**e, "account": new} if isinstance(e, dict) and e.get("account") == old else e for e in entries]
    if moved != entries:
        conn.execute("UPDATE awareness_state SET value=? WHERE key=?", (json.dumps(moved), STATE_AGENDA))


def retire_account(account: str) -> int:
    """Drop an account's pending rows (waiting for triage, a wake or the digest), cursor and read
    evidence when watching stops, so a stopped account causes no further model work and a new watch
    starts from a fresh baseline; finished rows stay for deduplication."""
    with _transaction() as conn:
        cur = conn.execute("DELETE FROM awareness_changes WHERE account=? AND state IN "
                           "('new', 'drained', 'wake', 'digest')", (account,))
        conn.execute("DELETE FROM awareness_state WHERE key IN (?, ?, ?, ?, ?)",
                     (resume_key(account), moved_out_key(account), window_slice_key(account),
                      detail_progress_key(account), coverage_gap_key(account)))
        # Its place in the feed too: watching it again starts from a fresh baseline, never from where
        # an earlier watch left off (whatever arrived while it was not watched is not the user's to see).
        conn.execute("DELETE FROM awareness_cursors WHERE account=?", (account,))
        conn.execute("DELETE FROM awareness_state WHERE key IN (?, ?, ?, ?, ?)",
                     ("read_ok:" + account, "no_feed:" + account, "checkin_through:" + account,
                      event_starts_key(account), event_series_key(account)))
        # Its evidence too, without deleting the events the day's counts and costs are summed from.
        _end_watch(conn, account)
    return int(cur.rowcount or 0)
