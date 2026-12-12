"""Per-profile session-deltas DB: the invalidation gate for the session-list caches (8915 v3).

The dashboard's polled session lists (``projects.tree``, ``/api/profiles/sessions``,
``/api/sessions``) must not re-read ``state.db`` on every poll, but they must answer
list-relevant writes on the NEXT poll. The 8919 design gated on ``state.db``'s own
signature (mtime+size) — and ``state.db`` moves on every message, every token flush,
every heartbeat: a busy profile invalidated the cache constantly, and the mtime race
window forced a VOLATILE "serve stale under a 5 s TTL" compromise that re-read
everything hundreds of times a day.

The converged design (Evan, 2026-12-11) keeps the VALUES in the gateway's process and
makes cross-process invalidation a fact on disk: a tiny SQLite DB per profile, beside
``state.db``, whose ONLY content is the set of session ids whose list-visible facts
changed::

    deltas(session_id TEXT PRIMARY KEY)

Writers ``INSERT OR IGNORE`` a tombstone AFTER their ``state.db`` commit (the ORDERING
RULE — flag after the flagpole, never before, never interleaved; see
:meth:`StoreHolder.note_list_mutation`). The gateway's poll gate is ``stat()`` on this
one file (~0.02 ms): unchanged → serve the cached partials, ZERO queries to that
profile; changed → :func:`consume_deltas` (one ``BEGIN IMMEDIATE`` read+clear), refetch
the affected rows, rebuild, re-stat AFTER the delete so the gateway's own write churn
never reads as an event.

Message traffic NEVER touches this file: membership/identity transactions declare
their ids inside the transaction (``note_list_mutation``) and only the FIRST message of
a session qualifies; a 500-message burst leaves the gate stat byte-identical.

Why journal_mode=DELETE (measured on sqlite 3.46, 2026-12-11): a WAL-mode deltas DB
does NOT move the main file's mtime/size on commit (the commit lands in ``-wal``; the
main file only moves at checkpoint), so the stat gate would be blind exactly when it
matters. With the rollback journal every commit rewrites the main file — the stat IS
the commit signal, and the gateway's own consume rewrites it too (hence the re-stat
after delete). The file is tiny and rarely written; journaling overhead is irrelevant.

Why NOT the ATTACH-atomic option: attaching the deltas DB to the writer's ``state.db``
connection works mechanically (even WAL-main + DELETE-attached), but it couples the
availability of every membership commit to the deltas file — a deltas lock/contention
failure inside the transaction would abort the user's session write, and the holder's
error-classification/quarantine machinery on the shared connection cannot tell a
deltas sidecar failure from ``state.db`` corruption. That fights the writer-mutex
design, so this ships the ORDERING RULE + TTL backstop the card prescribes as the
fallback: the ONLY residual desync is a LOST tombstone (crash in the µs gap between
the two commits), bounded by the gateway's full-refresh backstop TTL.

The deltas DB is disposable state: it caches nothing authoritative. Any damage
(malformed, deleted-unexpectedly, torn on power loss with ``synchronous=OFF``) is
repaired by deletion + recreation — the worst outcome is one extra full scan per
profile at the TTL backstop, never wrong data.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Iterable, Optional

from utils import mtime_is_racy

logger = logging.getLogger(__name__)

DELTAS_FILENAME = "session_deltas.db"

# Writers must never wait on the gateway's consume (a µs-long BEGIN IMMEDIATE). One
# second covers a checkpoint hiccup; beyond it the tombstone is DROPPED (logged at
# debug) — the gateway's TTL backstop bounds the resulting staleness.
_WRITER_BUSY_TIMEOUT_MS = 1000
# A lost/dropped tombstone only ages the list by the backstop TTL, so tombstone
# durability against power loss is worthless here (the DB itself is recreated on
# damage). OFF keeps writer latency at a pure page-cache write.
_WRITER_SYNCHRONOUS = "OFF"

_SCHEMA_SQL = "CREATE TABLE IF NOT EXISTS deltas(session_id TEXT PRIMARY KEY)"

# Per-process writer connections, keyed by resolved deltas path. Writers are every
# process that mutates sessions (gateway, workers, cron, ACP, CLI, housekeeping);
# each keeps ONE tiny connection open for its lifetime. Guarded by _WRITERS_LOCK.
_WRITERS: dict[str, sqlite3.Connection] = {}
_WRITERS_LOCK = threading.Lock()


def deltas_path_for(state_db_path: Path | str) -> Path:
    """The deltas DB beside a profile's ``state.db``."""
    return Path(state_db_path).with_name(DELTAS_FILENAME)


def _connect(deltas_path: Path, *, write: bool) -> sqlite3.Connection:
    """Open the deltas DB fresh: rollback journal (the stat gate depends on it), tiny
    busy wait for writers, and the single-table schema ensured (idempotent DDL)."""
    conn = sqlite3.connect(str(deltas_path), timeout=_WRITER_BUSY_TIMEOUT_MS / 1000.0)
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(
            f"PRAGMA synchronous={_WRITER_SYNCHRONOUS}"
            if write
            else "PRAGMA synchronous=NORMAL"
        )
        conn.execute(f"PRAGMA busy_timeout={_WRITER_BUSY_TIMEOUT_MS}")
        conn.execute(_SCHEMA_SQL)
    except BaseException:
        conn.close()
        raise
    return conn


def _discard(deltas_path: Path) -> None:
    """Close + unlink the deltas DB and its sidecars. The file is disposable: this IS
    the corruption repair path — a fresh open recreates an empty (correct) deltas set,
    and every tombstone it lost is bounded by the TTL backstop."""
    with _WRITERS_LOCK:
        conn = _WRITERS.pop(str(deltas_path), None)
    if conn is not None:
        try:
            conn.close()
        except Exception:  # health: allow BLE001 -- a close failure on the disposable file we are about to unlink is information only
            logger.debug(
                "deltas: close before unlink failed for %s", deltas_path, exc_info=True
            )
    for suffix in ("", "-journal", "-wal", "-shm"):
        try:
            Path(str(deltas_path) + suffix).unlink(missing_ok=True)
        except OSError:
            logger.debug("deltas: unlink failed for %s", deltas_path, exc_info=True)


def _is_damage(exc: BaseException) -> bool:
    """File-level damage to the (disposable) deltas DB: malformed image, missing table
    after an out-of-band delete, 'not a database'. Lock/busy errors are NOT damage."""
    if not isinstance(exc, sqlite3.DatabaseError):
        return False
    return isinstance(exc, sqlite3.DatabaseError) and (
        "lock" not in str(exc).lower() and "busy" not in str(exc).lower()
    )


def tombstone_writes(state_db_path: Path | str, session_ids: Iterable[str]) -> None:
    """Record ``session_ids`` as changed (INSERT OR IGNORE — plain dedup: the consume
    transaction deletes what it read, so a duplicate tap before the next poll is one
    row, not two).

    CALLER CONTRACT (the ORDERING RULE): run only AFTER the ``state.db`` commit that
    changed list-visible facts. Tombstoning before the commit would let the gateway
    refetch and re-cache the PRE-change rows — the stale-serve desync the rule exists
    to make structurally impossible.

    Never raises and never blocks a user write: the tombstone is a cache signal, so
    lock contention drops it (debug-logged) and file damage self-heals to a fresh DB.
    A dropped tombstone is visible at most until the gateway's backstop TTL."""
    ids = [sid for sid in session_ids if sid]
    if not ids:
        return
    deltas_path = deltas_path_for(state_db_path)
    key = str(deltas_path)
    for attempt in (0, 1):
        with _WRITERS_LOCK:
            conn = _WRITERS.get(key)
            if conn is None:
                try:
                    conn = _connect(deltas_path, write=True)
                    _WRITERS[key] = conn
                except sqlite3.Error:
                    logger.debug(
                        "deltas: open failed for %s", deltas_path, exc_info=True
                    )
                    return
        try:
            conn.executemany(
                "INSERT OR IGNORE INTO deltas(session_id) VALUES (?)",
                [(sid,) for sid in dict.fromkeys(ids)],
            )
            conn.commit()
            return
        except sqlite3.Error as exc:
            try:
                conn.rollback()
            except Exception:  # health: allow BLE001 S110 -- rollback best effort; the DB is disposable and we re-drive below anyway
                pass
            if not _is_damage(exc) or attempt:
                # Busy/locked: drop the tombstone (TTL bounds it). Damage that
                # survives the fresh-recreate retry: same — never fail a user write.
                logger.debug(
                    "deltas: tombstone dropped for %s (%s): %s",
                    deltas_path,
                    "damaged" if _is_damage(exc) else "busy",
                    exc,
                )
                return
            _discard(deltas_path)  # damage: recreate and retry once


def consume_deltas(state_db_path: Path | str) -> tuple[Optional[list[str]], bool]:
    """Read AND clear the pending tombstones in ONE ``BEGIN IMMEDIATE`` transaction:
    the write lock freezes tappers across read+clear, so every tombstone present at
    lock time is consumed here and every later tapper lands for the NEXT poll (the
    gate stat moved when their INSERT committed).

    Returns ``(session_ids, healthy)`` in three shapes:

    * ``([...], True)`` — consumed cleanly (possibly zero ids);
    * ``(None, True)`` — DEFERRED: the deltas DB was locked. NOTHING was consumed and
      the file is intact; the caller must NOT record the gate as observed — retry
      next poll. A lock is never damage: an earlier revision treated busy-on-open as
      damage and the discard+recreate DELETED pending tombstones (measured
      2026-12-12) — exactly the lost-tombstone class the whole design forbids;
    * ``([], False)`` — the file was damaged: it was repaired to an empty DB and the
      caller must treat this as a full rebuild, not as an empty delta (``healthy``
      stays False through the successful self-heal retry for exactly that reason).

    An absent file is a healthy empty consume (nothing was ever tombstoned since it
    was last truncated). Never raises."""
    deltas_path = deltas_path_for(state_db_path)
    damaged = False
    for _attempt in (0, 1):
        try:
            conn = _connect(deltas_path, write=True)
        except sqlite3.Error as exc:
            if not _is_damage(exc):
                logger.debug(
                    "deltas: consume deferred for %s (busy at open): %s",
                    deltas_path,
                    exc,
                )
                return None, not damaged
            _discard(deltas_path)  # damage: recreate and retry once
            damaged = True
            continue
        try:
            conn.execute("BEGIN IMMEDIATE")
            ids = [
                row[0]
                for row in conn.execute("SELECT session_id FROM deltas").fetchall()
            ]
            if not ids:
                # An EMPTY consume must leave the file physically untouched: any
                # commit-path bookkeeping moves the gate mtime, and a racy gate mtime
                # makes the NEXT poll consume again — a self-sustaining invalidation
                # loop fed by the consumer's own writes. Roll back the write-lock
                # reservation instead: same result, zero bytes written.
                conn.rollback()
                return [], not damaged
            conn.execute("DELETE FROM deltas")
            conn.commit()
            return ids, not damaged
        except sqlite3.Error as exc:
            try:
                conn.rollback()
            except Exception:  # health: allow BLE001 S110 -- rollback best effort on the disposable deltas DB
                pass
            if not _is_damage(exc):
                logger.debug(
                    "deltas: consume deferred for %s (busy): %s", deltas_path, exc
                )
                return None, not damaged  # caller keeps the PREVIOUS gate signature
            _discard(deltas_path)
            damaged = True
        finally:
            try:
                conn.close()
            except Exception:  # health: allow BLE001 S110 -- consume result already decided; a close failure on a fresh short-lived handle is noise
                pass
    return (
        [],
        False,
    )  # damage survived the self-heal retry: force a cold rebuild, self-heal again next poll


def deltas_dirty(state_db_path: Path | str) -> Optional[bool]:
    """Cheap "does the table hold ANY tombstone?" probe (no delete): True/False, or
    None when it cannot be answered (busy, damaged-in-transit, file gone) — callers
    must treat None as "unknown", never as dirty or clean. Used only inside the racy
    mtime window, where a same-tick commit can hide behind an unchanged stat; message
    traffic never puts the gate into that window, so this open is vanishingly rare."""
    try:
        conn = _connect(deltas_path_for(state_db_path), write=False)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute("SELECT EXISTS (SELECT 1 FROM deltas LIMIT 1)").fetchone()
        return bool(row[0])
    except sqlite3.Error:
        return None
    finally:
        try:
            conn.close()
        except Exception:  # health: allow BLE001 S110 -- probe result already decided; close of a disposable read handle is noise
            pass


def gate_signature(state_db_path: Path | str) -> Optional[tuple]:
    """``(mtime_ns, size, inode)`` of the deltas file — the invalidation gate — or None
    when absent. ~0.02 ms; NEVER opens the DB. The inode rides the signature so a
    delete+recreate (profile wipe, self-heal) is a proven change even inside one mtime
    tick."""
    try:
        stat = deltas_path_for(state_db_path).stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size, stat.st_ino)


def gate_changed(previous: Optional[tuple], state_db_path: Path | str) -> bool:
    """Did the gate move since ``previous`` was recorded? Any settled difference — or a
    mtime inside the racy window — counts as changed. Racy-treats-as-changed is cheap
    here BY DESIGN: an empty consume costs one tiny transaction and no ``state.db``
    read, and it closes the missed-event window a coarse-mtime filesystem could open
    (two commits landing on one stat tick). Message storms cannot produce a racy
    deltas mtime at all: they never write this file."""
    current = gate_signature(state_db_path)
    if current is None or previous is None:
        return current != previous
    if current != previous:
        return True
    return mtime_is_racy(current[0])


def truncate_deltas(state_db_path: Path | str) -> None:
    """Empty the deltas DB (creating it if absent). The gateway calls this per profile
    at STARTUP, BEFORE the cold full scan: tombstones created during the build
    post-date the truncate and survive; tombstones the truncate erases belong to
    pre-snapshot changes the scan already includes. (Truncating AFTER the scan would
    erase events that landed during the build window — seconds on a large store.)"""
    deltas_path = deltas_path_for(state_db_path)
    try:
        conn = _connect(deltas_path, write=True)
    except sqlite3.Error:
        _discard(deltas_path)  # damage or lock-during-create: the file is disposable
        return
    try:
        conn.execute("DELETE FROM deltas")
        conn.commit()
    except sqlite3.Error as exc:
        logger.debug("deltas: truncate deferred for %s: %s", deltas_path, exc)
    finally:
        try:
            conn.close()
        except Exception:  # health: allow BLE001 S110 -- truncate result stands; close of a fresh short-lived handle is noise
            pass


def remove_deltas(state_db_path: Path | str) -> None:
    """Delete a profile's deltas DB alongside its ``state.db`` (profile deletion)."""
    _discard(deltas_path_for(state_db_path))


def _reset_writer_connections_for_tests() -> None:
    """Test seam: drop every cached writer connection (tmp-home harnesses relaunch with
    fresh paths; stale cached conns would pin deleted files)."""
    with _WRITERS_LOCK:
        conns = list(_WRITERS.values())
        _WRITERS.clear()
    for conn in conns:
        try:
            conn.close()
        except Exception:  # health: allow BLE001 S110 -- test seam teardown, closing cached disposable handles
            pass
