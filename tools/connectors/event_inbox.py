"""App items this machine has received and not yet handed over, and the IDs of the chats that triggers name.

One database for the whole Hermes root: the events service keeps one queue for each agent, and the profiles of a root
can share that agent. An item is confirmed only once it is here, so what this file says is saved must survive a power
cut: ``synchronous=FULL``.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from gateway.app_events import AppEvent, AppItem, AppMissed, AppNotice, AppTrigger, NotChecked
from hermes_constants import get_default_hermes_root, get_process_hermes_home, profile_layout_root
from persistence.housekeeping.profile_identity import profile_namespace
from sqlite_support import open_db, secure_db_files
from tools.connectors.gateway.wire import SUPPORTED_DATA_USE

logger = logging.getLogger(__name__)

# The service keeps an item for 7 days, and can hold it a few hours longer.
KEEP_SECONDS = 8 * 24 * 3600.0
MAX_CALL_BYTES = 4 * 1024 * 1024
# After this many failures an item is handed over alone, so that a bad one does not hold back the rest.
ALONE_AFTER = 3
_MAX_RETRY_SECONDS = 300.0
# How long a new connection may take to bring what waited before the first of it is handed over.
_BACKLOG_SECONDS = 30.0
_STRICTEST_DATA_USE = tuple(sorted(SUPPORTED_DATA_USE))
_MISSED = "hermes.missed"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS event_cursor (
  agent_id TEXT PRIMARY KEY, incarnation TEXT NOT NULL, saved_through INTEGER NOT NULL, last_seq INTEGER NOT NULL,
  ready_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS event_inbox (
  id TEXT NOT NULL, profile TEXT NOT NULL, agent_id TEXT NOT NULL, kind TEXT NOT NULL, body TEXT,
  received_at REAL NOT NULL, tries INTEGER NOT NULL DEFAULT 0, retry_at REAL NOT NULL DEFAULT 0, taken_at REAL,
  PRIMARY KEY (id, profile));
CREATE INDEX IF NOT EXISTS event_inbox_waiting ON event_inbox (profile) WHERE taken_at IS NULL;
CREATE INDEX IF NOT EXISTS event_inbox_age ON event_inbox (received_at);
CREATE TABLE IF NOT EXISTS event_chat (
  chat_id TEXT PRIMARY KEY, profile TEXT NOT NULL, session_key TEXT NOT NULL, UNIQUE (profile, session_key));
CREATE TABLE IF NOT EXISTS event_ask (one INTEGER PRIMARY KEY CHECK (one = 1), times INTEGER NOT NULL);
"""


def inbox_path() -> Path:
    """One for a root and its profiles. ``get_default_hermes_root`` counts every home below ``~/.hermes`` as part of it,
    also a separate one such as a test home in its scratch folder: that one keeps its own. Taken from the process, not
    from the profile a task works for, so that a gateway and its chats always use the same file."""
    home = get_process_hermes_home()
    root = get_default_hermes_root(home=home)
    real, real_root = home.resolve(), root.resolve()
    if real != real_root and real.parent != real_root / "profiles":
        root = profile_layout_root(home)
    return root / "event_inbox.db"


@functools.cache
def event_inbox(path: Path) -> EventInbox:
    return EventInbox(path)


class EventInbox:
    def __init__(self, path: Path):
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        secure_db_files(path, create_main=True)  # before SQLite, which gives its side files the mode of this one
        self._db = open_db(path, db_label=path.name, synchronous_full=True, check_same_thread=False,
                           wal_lock_retries=5, initialize=_create)

    def close(self) -> None:
        self._db.close()

    @contextlib.contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
                self._db.execute("COMMIT")
            except BaseException:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                raise

    @contextlib.contextmanager
    def _erase(self) -> Iterator[sqlite3.Connection]:
        """A write that deletes content. It then is in neither the file (``secure_delete``) nor the write-ahead log,
        which a gateway otherwise keeps open, and leaves behind, with what people wrote in it."""
        with self._write() as db:
            yield db
        with self._lock:
            self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()

    def cursor(self, agent_id: str) -> tuple[str | None, int]:
        with self._lock:
            row = self._db.execute("SELECT incarnation, saved_through FROM event_cursor WHERE agent_id = ?",
                                   (agent_id,)).fetchone()
        return (row["incarnation"], row["saved_through"]) if row else (None, 0)

    def ready(self, agent_id: str, incarnation: str, saved_through: int, last_seq: int) -> None:
        """A connection begins: the service sends what follows *saved_through*, and *last_seq* is the newest it has."""
        with self._write() as db:
            db.execute("INSERT OR REPLACE INTO event_cursor VALUES (?, ?, ?, ?, ?)",
                       (agent_id, incarnation, saved_through, last_seq, time.time()))

    def save(self, agent_id: str, incarnation: str, through: int, items: Iterable[Any],
             expired: Iterable[Any] = (), own_profile: str = "default") -> int:
        """Keep one delivery and how far it goes, in one transaction. An item that is here already, waiting or taken,
        stays as it is. What names no profile goes to *own_profile*. Returns how many were new."""
        now = time.time()
        with self._write() as db:
            before = db.total_changes
            for index, item in enumerate(items):
                raw = item if isinstance(item, dict) else {"value": item}
                kind = str(raw.get("kind"))
                if kind == "withdrawn":
                    continue
                if kind not in _READERS:
                    _note_unknown_kind(kind[:64])
                item_id, seq = raw.get("id"), raw.get("seq")
                if not isinstance(item_id, str) or not item_id:
                    item_id = f"{incarnation}:{seq if type(seq) is int else f'{through}.{index}'}"
                for profile in _profiles_of(db, kind, raw) or [own_profile]:
                    _insert(db, item_id, profile, agent_id, kind, raw, now)
            for first, last in filter(None, map(_gap, expired)):
                _insert(db, f"{incarnation}:expired:{first}", own_profile, agent_id, _MISSED,
                        {"count": last - first + 1}, now)
            new = db.total_changes - before
            db.execute("UPDATE event_cursor SET saved_through = max(saved_through, ?)"
                       " WHERE agent_id = ? AND incarnation = ?", (through, agent_id, incarnation))
        return new

    def waiting(self, profile: str, agent_id: str) -> tuple[AppItem, ...]:
        """What the next call for *profile* gets, oldest first: everything that is due up to ``MAX_CALL_BYTES``, or one
        item that keeps failing. *agent_id* is the agent the profile is signed in as: it gets nothing that came for
        another one, and nothing while its backlog is still coming in."""
        now = time.time()
        items: list[AppItem] = []
        size = 0
        with self._lock, contextlib.closing(self._db.execute(
                "SELECT id, kind, body, tries FROM event_inbox WHERE profile = ? AND agent_id = ? AND taken_at IS NULL"
                " AND kind IN ('event', 'notice', ?) AND NOT retry_at BETWEEN ? AND ?"
                " AND agent_id NOT IN (SELECT agent_id FROM event_cursor WHERE saved_through < last_seq"
                " AND ready_at BETWEEN ? AND ?) ORDER BY tries >= ?, rowid",
                # A time further ahead than any wait means that the clock was set back.
                (profile, agent_id, _MISSED, now, now + _MAX_RETRY_SECONDS, now - _BACKLOG_SECONDS, now,
                 ALONE_AFTER))) as rows:
            for row in rows:
                alone = row["tries"] >= ALONE_AFTER
                size += len(row["body"])
                if items and (alone or size > MAX_CALL_BYTES):
                    break
                items.append(_READERS[row["kind"]](
                    row["id"], profile, json.loads(row["body"]), functools.partial(_session_key, self._db, profile)))
                if alone:
                    break
        return tuple(items)

    def taken(self, profile: str, ids: Iterable[str]) -> None:
        """These are done with: delete the content and keep the IDs, so that none is handed over again."""
        with self._erase() as db:
            db.executemany("UPDATE event_inbox SET taken_at = ?, body = NULL WHERE id = ? AND profile = ?",
                           [(time.time(), item_id, profile) for item_id in ids])

    def failed(self, profile: str, ids: Iterable[str]) -> None:
        with self._write() as db:
            db.executemany("UPDATE event_inbox SET tries = tries + 1, retry_at = ? + min(?, 2 << min(tries, 10))"
                           " WHERE id = ? AND profile = ?",
                           [(time.time(), _MAX_RETRY_SECONDS, item_id, profile) for item_id in ids])

    def drop_old(self) -> None:
        with self._erase() as db:
            old = (time.time() - KEEP_SECONDS,)
            untaken = db.execute("SELECT profile, count(*) FROM event_inbox WHERE received_at < ? AND taken_at IS NULL"
                                 " GROUP BY profile", old).fetchall()
            db.execute("DELETE FROM event_inbox WHERE received_at < ?", old)
        for profile, count in untaken:
            logger.warning("dropped %d app items for profile %s that nobody took in 8 days", count, profile)

    def end_agent(self, agent_id: str) -> None:
        """The agent lost its access: forget what waits for it."""
        with self._erase() as db:
            db.execute("DELETE FROM event_inbox WHERE agent_id = ? AND taken_at IS NULL", (agent_id,))

    def rename_profile(self, old: str, new: str) -> None:
        """Its waiting events and its chats go along. A session key starts with the profile's namespace."""
        old_prefix, new_prefix = profile_namespace(old), profile_namespace(new)
        with self._write() as db:
            db.execute("UPDATE OR REPLACE event_inbox SET profile = ? WHERE profile = ?", (new, old))
            db.execute("UPDATE OR REPLACE event_chat SET profile = ?, session_key = CASE WHEN substr(session_key, 1, ?) = ?"
                       " THEN ? || substr(session_key, ?) ELSE session_key END WHERE profile = ?",
                       (new, len(old_prefix), old_prefix, new_prefix, len(old_prefix) + 1, old))

    def delete_profile(self, profile: str) -> None:
        with self._erase() as db:
            db.execute("DELETE FROM event_inbox WHERE profile = ?", (profile,))
            db.execute("DELETE FROM event_chat WHERE profile = ?", (profile,))

    def chat_id_for(self, profile: str, session_key: str) -> str:
        """The random ID that stands for this chat outside this machine, the same every time."""
        with self._write() as db:
            db.execute("INSERT OR IGNORE INTO event_chat VALUES (?, ?, ?)",
                       (f"c_{secrets.token_urlsafe(16)}", profile, session_key))
            return db.execute("SELECT chat_id FROM event_chat WHERE profile = ? AND session_key = ?",
                              (profile, session_key)).fetchone()["chat_id"]

    def ask_again(self) -> None:
        """The agent's triggers may have changed. The gateway can be another process, so it reads this count."""
        with self._write() as db:
            db.execute("INSERT INTO event_ask VALUES (1, 1) ON CONFLICT DO UPDATE SET times = times + 1")

    def asked(self) -> int:
        with self._lock:
            row = self._db.execute("SELECT times FROM event_ask").fetchone()
        return row["times"] if row else 0


def _create(db: sqlite3.Connection) -> None:
    db.isolation_level = None
    db.execute("PRAGMA secure_delete=ON")
    db.executescript(_SCHEMA)


def _insert(db: sqlite3.Connection, row_id: str, profile: str, agent_id: str, kind: str, raw: dict[str, Any],
            now: float) -> None:
    # The body is escaped to ASCII; a lone surrogate in the other columns would make every save of it fail.
    db.execute("INSERT OR IGNORE INTO event_inbox (id, profile, agent_id, kind, body, received_at)"
               " VALUES (?, ?, ?, ?, ?, ?)",
               (_storable(row_id), _storable(profile), agent_id, _storable(kind), json.dumps(raw), now))


def _storable(text: str) -> str:
    return text.encode("utf-8", "replace").decode("utf-8")


def _gap(raw: Any) -> tuple[int, int] | None:
    first, last = (raw.get("from"), raw.get("to")) if isinstance(raw, dict) else (None, None)
    return (first, last) if type(first) is int and type(last) is int and first <= last else None


def _profiles_of(db: sqlite3.Connection, kind: str, raw: dict[str, Any]) -> list[str]:
    """Whose item it is. An event names its trigger's profile, also one this machine does not have. A notice names only
    chats, and goes to the profiles of those. Empty: it names none."""
    if kind == "event":
        profile = _text(_object(raw, "trigger"), "profile")
        return [profile] if profile else []
    chats = _strings(raw, "chats") if kind == "notice" else ()
    known = [row["profile"] for chat in chats for row in db.execute(
        "SELECT profile FROM event_chat WHERE chat_id = ?", (_storable(chat),))]
    return list(dict.fromkeys(known))


def _session_key(db: sqlite3.Connection, profile: str, chat: str) -> str | None:
    row = db.execute("SELECT session_key FROM event_chat WHERE chat_id = ? AND profile = ?",
                     (_storable(chat), profile)).fetchone()
    return row["session_key"] if row else None


@functools.lru_cache(maxsize=256)
def _note_unreadable(field: str) -> None:
    logger.info("app items come without a readable %s", field)


@functools.lru_cache(maxsize=256)
def _note_unknown_kind(kind: str) -> None:
    logger.info("app items of kind %r are kept, but this version cannot hand them over", kind)


def _text(raw: Mapping[str, Any], field: str) -> str:
    if isinstance(value := raw.get(field), str):
        return value
    _note_unreadable(field)
    return ""


def _object(raw: Mapping[str, Any], field: str) -> dict[str, Any]:
    if isinstance(value := raw.get(field), dict):
        return value
    _note_unreadable(field)
    return {}


def _list(raw: Mapping[str, Any], field: str) -> list[Any]:
    if isinstance(value := raw.get(field), list):
        return value
    _note_unreadable(field)
    return []


def _strings(raw: Mapping[str, Any], field: str) -> tuple[str, ...]:
    return tuple(entry for entry in _list(raw, field) if isinstance(entry, str))


def _data_use(raw: Mapping[str, Any]) -> tuple[str, ...]:
    """Unknown never means free: without a readable list, the strictest."""
    value = raw.get("data_use")
    if isinstance(value, list) and all(isinstance(entry, str) for entry in value):
        return tuple(value)
    _note_unreadable("data_use")
    return _STRICTEST_DATA_USE


_SessionOf = Callable[[str], str | None]


def _read_event(row_id: str, profile: str, raw: dict[str, Any], session_of: _SessionOf) -> AppEvent:
    trigger, data_use = _object(raw, "trigger"), _data_use(raw)
    readable = SUPPORTED_DATA_USE.issuperset(data_use)
    version, chat = trigger.get("version"), raw.get("chat")
    chat = chat if isinstance(chat, str) and chat else None
    return AppEvent(
        id=row_id, event_id=_text(raw, "event_id"), at=_text(raw, "at"),
        trigger=AppTrigger(id=_text(trigger, "id"), version=version if type(version) is int else 0,
                           type=_text(trigger, "type"), what=_text(trigger, "what"), profile=profile),
        app=_text(raw, "app"), account_id=_text(raw, "account_id"), account=_text(raw, "account"),
        chat=chat, session_key=session_of(chat) if chat else None, item=_text(raw, "item"),
        not_checked=tuple(NotChecked(_text(part, "field"), _text(part, "why"))
                          for part in _list(raw, "not_checked") if isinstance(part, dict)),
        event=_object(raw, "event") if readable else {},
        left_out=_strings(raw, "left_out") if readable else ("*",), data_use=data_use)


def _read_notice(row_id: str, _profile: str, raw: dict[str, Any], session_of: _SessionOf) -> AppNotice:
    reason = raw.get("reason")
    return AppNotice(
        id=row_id, at=_text(raw, "at"), notice=_text(raw, "notice"), app=_text(raw, "app"),
        account_id=_text(raw, "account_id"), account=_text(raw, "account"), trigger_ids=_strings(raw, "triggers"),
        session_keys=tuple(key for chat in _strings(raw, "chats") if (key := session_of(chat))),
        reason=reason if isinstance(reason, str) else "")


def _read_missed(row_id: str, _profile: str, raw: dict[str, Any], _session_of: _SessionOf) -> AppMissed:
    return AppMissed(id=row_id, count=raw["count"])


_READERS: dict[str, Callable[[str, str, dict[str, Any], _SessionOf], AppItem]] = {
    "event": _read_event, "notice": _read_notice, _MISSED: _read_missed}
