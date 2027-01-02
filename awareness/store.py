"""Items and cursors of the watched accounts: ``cron/awareness.db``.

A file of its own, not ``cron/executions.db``: these rows hold text from the user's mail, the ledger is shared
with every scheduler process, and turning the last account off can leave nothing of it behind.

Item states: ``new`` (not sorted) -> ``now`` or ``digest`` (waiting to be told) -> ``handed`` (given to a run)
-> ``done``. Only a run that succeeded finishes its items; a failed one puts them back. An event the user asked
for in a chat is ``asked`` until a run tells it; its ``account`` is then that chat (``awareness/asked.py``).

``push`` says what app events told about an account: ``due_at`` read it now, ``event_at`` the last event (NULL:
events cannot be relied on), ``tried_at`` the last try to set its trigger up. ``triggers`` are the ones Hermes made.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing, contextmanager
from typing import Any, Iterable, Iterator, Mapping, Optional

from agent.message_sanitization import _sanitize_surrogates
from cron import executions
from cron.jobs import _ensure_cron_dir
from hermes_cli.sqlite_util import open_db, transaction, write_txn
from hermes_constants import get_hermes_home

KEEP_SECONDS = 9 * 86400  # longer than an app event can wait to be delivered again
ASKED = "asked:"  # starts the ``account`` of items that belong to a chat

_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    account TEXT NOT NULL, item_id TEXT NOT NULL, app TEXT NOT NULL, state TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '', summary TEXT NOT NULL, data_use TEXT NOT NULL DEFAULT '[]',
    happened_at REAL NOT NULL, seen_at REAL NOT NULL, run_id TEXT, was TEXT, PRIMARY KEY (account, item_id));
CREATE INDEX IF NOT EXISTS items_state ON items (state);
CREATE TABLE IF NOT EXISTS accounts (
    account TEXT PRIMARY KEY, app TEXT, cursor TEXT, last_ok_at REAL, last_check_at REAL, error TEXT,
    sign_in INTEGER NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0, told_on TEXT, told_by TEXT,
    item_failures INTEGER NOT NULL DEFAULT 0, item_failed_at REAL);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT NOT NULL, kind TEXT NOT NULL, day TEXT NOT NULL, state TEXT NOT NULL, at REAL NOT NULL,
    PRIMARY KEY (id, kind));
CREATE TABLE IF NOT EXISTS push (
    account TEXT PRIMARY KEY, due_at REAL, event_at REAL, tried_at REAL);
CREATE TABLE IF NOT EXISTS triggers (
    id TEXT PRIMARY KEY, account TEXT NOT NULL, wanted INTEGER NOT NULL DEFAULT 1);
"""


def _create(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)
    conn.execute("PRAGMA secure_delete=ON")


def _open() -> sqlite3.Connection:
    path = get_hermes_home() / "cron" / "awareness.db"
    _ensure_cron_dir(path.parent)
    return open_db(path, db_label="cron/awareness.db", initialize=_create)


@contextmanager
def _write() -> Iterator[sqlite3.Connection]:
    with transaction(_open(), immediate=True) as conn:
        yield conn


@contextmanager
def _erase() -> Iterator[sqlite3.Connection]:
    """A write that removes text of the user's mail: afterwards it is in neither the file (``secure_delete``) nor the
    write-ahead log, which stays while another process has the file open."""
    with closing(_open()) as conn:
        with write_txn(conn):
            yield conn
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()


def _json(value: Any) -> str:
    """*value* as text SQLite takes: an app that cuts by UTF-16 length can leave half an emoji at the end."""
    return _sanitize_surrogates(json.dumps(value, ensure_ascii=False))


def _rows(sql: str, *args: Any) -> list[dict[str, Any]]:
    with transaction(_open()) as conn:
        return [dict(row) for row in conn.execute(sql, args)]


def account_row(account: str) -> dict[str, Any]:
    return next(iter(_rows("SELECT * FROM accounts WHERE account=?", account)), {})


def commit_check(account: str, page: Any, day: str) -> None:
    """The items of one read and the cursor after them, in one transaction. ``page`` is a ``feeds.Page``.
    A problem already told today stays told, so an account that flaps is reported once a day."""
    now = time.time()
    with _write() as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO items (account, item_id, app, state, reason, summary, data_use, happened_at, seen_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            [(account, item.id, page.app, "done" if item.skip else "digest" if item.unread else "new", item.skip,
              "{}" if item.skip else _json(item.summary), json.dumps(sorted(page.data_use)),
              item.at or now, now) for item in page.items])
        conn.execute(
            "INSERT INTO accounts (account, app, cursor, last_ok_at, last_check_at) VALUES (?,?,?,?,?)"
            " ON CONFLICT(account) DO UPDATE SET app=excluded.app, cursor=excluded.cursor,"
            " last_ok_at=excluded.last_ok_at, last_check_at=excluded.last_check_at, error=NULL, sign_in=0, failures=0,"
            " item_failures=0, item_failed_at=NULL,"
            " told_on=CASE told_on WHEN ? THEN told_on END",
            (account, page.app, page.cursor, now, now, day))


def record_failure(account: str, error: str, sign_in: bool, item: bool) -> None:
    """*item*: only the item the cursor stands at failed. A good read moves the cursor and starts its count again."""
    now = time.time()
    with _write() as conn:
        conn.execute(
            "INSERT INTO accounts (account, last_check_at, error, sign_in, failures, item_failures, item_failed_at)"
            " VALUES (?,?,?,?,1,?,?) ON CONFLICT(account) DO UPDATE SET last_check_at=excluded.last_check_at,"
            " error=excluded.error, sign_in=excluded.sign_in, failures=failures+1,"
            " item_failures=item_failures+excluded.item_failures,"
            " item_failed_at=COALESCE(item_failed_at, excluded.item_failed_at)",
            (account, now, error, sign_in, item, now if item else None))


def note_cut_short(account: str) -> None:
    with _write() as conn:
        conn.execute("INSERT INTO accounts (account, last_check_at) VALUES (?,?)"
                     " ON CONFLICT(account) DO UPDATE SET last_check_at=excluded.last_check_at", (account, time.time()))


def known_accounts() -> set[str]:
    return {row["account"] for row in _rows("SELECT account FROM accounts")}


def untold_failures() -> list[dict[str, Any]]:
    """Accounts that failed twice in a row and whose problem the user was not told."""
    return _rows("SELECT * FROM accounts WHERE failures >= 2 AND told_on IS NULL")


def told_by(run_id: str) -> list[dict[str, Any]]:
    return _rows("SELECT * FROM accounts WHERE told_by=?", run_id)


def open_run(run_id: str) -> Optional[str]:
    """The kind of *run_id* while it still holds the items it was given."""
    return next((row["kind"] for row in _rows("SELECT kind FROM runs WHERE id=? AND state='open'", run_id)), None)


def items(state: str, limit: int, run_id: Optional[str] = None, account: Optional[str] = None) -> list[dict[str, Any]]:
    rows = _rows("SELECT * FROM items WHERE state=? AND (? IS NULL OR run_id=?) AND (? IS NULL OR account=?)"
                 " ORDER BY happened_at LIMIT ?", state, run_id, run_id, account, account, limit)
    return [{**row, "summary": json.loads(row["summary"]), "data_use": json.loads(row["data_use"])} for row in rows]


def run_data_use(run_id: str) -> set[str]:
    """What the apps require of a model that reads what *run_id* was given, also after the run ended."""
    return {use for row in _rows("SELECT data_use FROM items WHERE run_id=?", run_id) for use in json.loads(row["data_use"])}


def count(state: str) -> int:
    return _rows("SELECT COUNT(*) AS n FROM items WHERE state=?", state)[0]["n"]


def set_verdicts(verdicts: Iterable[tuple[Mapping[str, Any], str, str]]) -> None:
    """``(item, state, reason)`` for each sorted item; an ignored one keeps no text."""
    with _erase() as conn:
        conn.executemany("UPDATE items SET state=?, reason=?, summary=CASE ? WHEN 'done' THEN '{}' ELSE summary END"
                         " WHERE account=? AND item_id=? AND state='new'",
                         [(state, reason, state, item["account"], item["item_id"]) for item, state, reason in verdicts])


def move_now_to_digest() -> None:
    with _write() as conn:
        conn.execute("UPDATE items SET state='digest' WHERE state='now'")


def hand_over(run_id: str, kind: str, day: str, batch: Iterable[Mapping[str, Any]], problems: Iterable[str]) -> None:
    """Give *batch* (and the failure notices for *problems*) to the agent run *run_id*, whose end decides."""
    with _write() as conn:
        conn.execute("INSERT OR IGNORE INTO runs VALUES (?,?,?,'open',?)", (run_id, kind, day, time.time()))
        conn.executemany("UPDATE items SET was=state, state='handed', run_id=? WHERE account=? AND item_id=?",
                         [(run_id, item["account"], item["item_id"]) for item in batch])
        conn.executemany("UPDATE accounts SET told_on=?, told_by=? WHERE account=?",
                         [(day, run_id, account) for account in problems])


def settle_runs() -> None:
    """Close each handed-over run by what cron's ledger says about it: done, or everything back."""
    for run in _rows("SELECT * FROM runs WHERE state='open'"):
        ledger = executions.get_execution(run["id"])
        status = ledger["status"] if ledger else "unknown"
        if status in ("claimed", "running"):
            continue
        with _erase() as conn:
            ok = status == "completed"
            conn.execute("UPDATE runs SET state=? WHERE id=?", ("ok" if ok else "failed", run["id"]))
            if ok:
                conn.execute("UPDATE items SET state='done', summary='{}' WHERE state='handed' AND run_id=?", (run["id"],))
            else:
                conn.execute("UPDATE items SET state=was, run_id=NULL WHERE state='handed' AND run_id=?", (run["id"],))
                conn.execute("UPDATE accounts SET told_on=NULL, told_by=NULL WHERE told_by=?", (run["id"],))


def note_run(run_id: str, kind: str, day: str) -> None:
    with _write() as conn:
        conn.execute("INSERT INTO runs VALUES (?,?,?,'ok',?)", (run_id, kind, day, time.time()))


def runs(kind: str, day: str) -> dict[str, int]:
    """How many runs of *kind* the local *day* had, by state."""
    return {row["state"]: row["n"] for row in
            _rows("SELECT state, COUNT(*) AS n FROM runs WHERE kind=? AND day=? GROUP BY state", kind, day)}


def prune() -> None:
    """Drop what is old. An item counts from its account's last good read, not from today: an app may list
    it again after Hermes was off for long, and only its row says it was told."""
    before = time.time() - KEEP_SECONDS
    with _erase() as conn:
        conn.execute("DELETE FROM items WHERE state='done' AND seen_at <"
                     " (SELECT last_ok_at FROM accounts WHERE accounts.account = items.account) - ?", (KEEP_SECONDS,))
        conn.execute("DELETE FROM items WHERE state='done' AND seen_at < ? AND account LIKE ?", (before, f"{ASKED}%"))
        conn.execute("DELETE FROM runs WHERE state != 'open' AND at < ?", (before,))


def forget(account: str) -> None:
    with _erase() as conn:
        conn.execute("DELETE FROM items WHERE account=?", (account,))
        conn.execute("DELETE FROM accounts WHERE account=?", (account,))
        conn.execute("DELETE FROM push WHERE account=?", (account,))
        conn.execute("UPDATE triggers SET wanted=0 WHERE account=?", (account,))


# --- App events ----------------------------------------------------------------------------------


def push_row(account: str) -> dict[str, Any]:
    return next(iter(_rows("SELECT * FROM push WHERE account=?", account)), {})


def mark_due(accounts: Iterable[str], *, event: bool = False) -> None:
    """Read *accounts* at the next check. ``event``: an app event said so, which proves that they arrive."""
    now = time.time()
    with _write() as conn:
        conn.executemany("INSERT INTO push (account, due_at, event_at) VALUES (?,?,?) ON CONFLICT(account) DO UPDATE"
                         " SET due_at=excluded.due_at, event_at=COALESCE(excluded.event_at, event_at)",
                         [(account, now, now if event else None) for account in accounts])


def read_since(account: str, started: float) -> None:
    """The account was read from *started* on; an event that came later still asks for another read."""
    with _write() as conn:
        conn.execute("UPDATE push SET due_at=NULL WHERE account=? AND due_at <= ?", (account, started))


def distrust_events(account: str) -> None:
    with _write() as conn:
        conn.execute("UPDATE push SET event_at=NULL WHERE account=?", (account,))


def note_access_lost(account: str, error: str) -> None:
    """The app says the account's access is gone: as good as one failed read, so the next one tells the user."""
    with _write() as conn:
        conn.execute("INSERT INTO accounts (account, error, sign_in, failures) VALUES (?,?,1,1) ON CONFLICT(account)"
                     " DO UPDATE SET error=excluded.error, sign_in=1, failures=MAX(failures, 1)", (account, error))


def note_trigger_try(account: str) -> None:
    with _write() as conn:
        conn.execute("INSERT INTO push (account, tried_at) VALUES (?,?)"
                     " ON CONFLICT(account) DO UPDATE SET tried_at=excluded.tried_at", (account, time.time()))


def triggers() -> list[dict[str, Any]]:
    return _rows("SELECT * FROM triggers")


def save_trigger(trigger_id: str, account: str, wanted: bool = True) -> None:
    with _write() as conn:
        conn.execute("INSERT OR REPLACE INTO triggers VALUES (?,?,?)", (trigger_id, account, wanted))


def drop_trigger(trigger_id: str) -> None:
    with _write() as conn:
        conn.execute("DELETE FROM triggers WHERE id=?", (trigger_id,))


def note_sender(item: Mapping[str, Any]) -> None:
    """Keep what *item*'s summary and ``data_use`` became once its sender was checked."""
    with _write() as conn:
        conn.execute("UPDATE items SET summary=?, data_use=? WHERE account=? AND item_id=?",
                     (_json(item["summary"]), json.dumps(sorted(item["data_use"])),
                      item["account"], item["item_id"]))


def save_asked(rows: Iterable[tuple[str, str, str, str, Mapping[str, str], Iterable[str], float]]) -> None:
    """``(chat, id, app, what the user asked, summary, data_use, when)`` each; one that is here already stays."""
    now = time.time()
    with _write() as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO items (account, item_id, app, state, reason, summary, data_use, happened_at, seen_at)"
            " VALUES (?,?,?,'asked',?,?,?,?,?)",
            [(chat, _sanitize_surrogates(item_id), app, _sanitize_surrogates(what), _json(summary), json.dumps(sorted(data_use)), at, now)
             for chat, item_id, app, what, summary, data_use, at in rows])
