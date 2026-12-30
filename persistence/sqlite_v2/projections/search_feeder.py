"""The search feeder of the sqlite-v2 provider: the off-path job that turns committed log entries into search postings.

One batch (:func:`feed_batch`) covers the entries with ``messages.id`` in ``(cursor, cursor + batch]``, the cursor being
``search_state.indexed_through_msg``. It reads them on one ``state.db`` read snapshot (``search_docs.read_docs``, the range's own entries as one rowid range) and
writes, in one projections.db transaction guarded by a CAS on the cursor (a second runner after a lease handover never
indexes a range twice), each presenting entry's ``search_doc`` row and postings: ``search_msg`` always (empty
documents too, so document counts and BM25 IDF match legacy's), ``search_trigram`` for non-tool rows outside ``cron``
and ``subagent`` sessions and delegation children (derived from ``state.db`` alone). An edit entry in the range that
rewrites cells re-indexes its target with the target's current cells: the old postings leave (their averages debt
recorded, ``search_purge.record_debt``) and the new ones go in, unless the target is gone or queued for the purge. A
``prune_rewrite`` edit also writes its twin document (``search_docs``: the body it replaced, under its own id), as
legacy indexed the archived twin its prune inserted.

At the head (no entry above the cursor) the cursor moves to the ``messages`` AUTOINCREMENT mark when a queued docid
lies above it: every id up to that mark was committed by the snapshot, so the ones not in it are deleted for good, and
the purge (bounded by the cursor) may drain them.

The job runner calls :func:`feed_batch` (or :func:`feed_now`), :func:`merge` every 10 s and
``search_purge.drain_purge``; search itself never feeds.

:func:`rebuild` refeeds every index from the stored rows under the projections job lease
(``projection_state.job_holder`` / ``job_expires_at``, claimed by CAS, renewed per batch, released at the end): one
transaction empties the indexes and resets the cursor, then each batch is an ordinary feeder batch in its own
transaction. :func:`retry_deferred` finishes a rebuild ``projection_state`` marks deferred (``deferred_total``), with
one non-blocking claim, and clears the mark once the index serves again.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import sqlite3
import time
from typing import Any, Optional

from storage_errors import is_sqlite_lock_error

from .. import sql_registry
from .search_docs import MSG_KINDS, REWRITE_OPS, Doc, read_docs
from .search_purge import apply_debt, remove_docs

__all__ = ["FEED_BATCH", "MERGE_PAGES", "feed_batch", "feed_now", "merge", "rebuild", "retry_deferred"]

logger = logging.getLogger("hermes_state")

FEED_BATCH = 5000
MERGE_PAGES = -500
REBUILD_BATCH = 2000
REBUILD_PATIENCE_S = 2.0
LEASE_TTL_S = 60.0

_TOP = sql_registry.declare(
    "search.feed.top", "maintenance",
    "SELECT (SELECT COALESCE(MAX(id), 0) FROM messages), "
    "(SELECT indexed_through_msg FROM pj.search_state WHERE singleton = 1)",
)
_GAP = sql_registry.declare(
    "search.feed.gap", "maintenance",
    "SELECT (SELECT seq FROM sqlite_sequence WHERE name = 'messages'), (SELECT MAX(docid) FROM pj.search_purge)",
    reason="sqlite_sequence holds one row per AUTOINCREMENT table (a handful); MAX(docid) is the queue's last key",
    expect="sqlite_sequence",
)
_RANGE = sql_registry.declare(
    "search.feed.range", "maintenance",
    f"""SELECT m.id, m.kind, t.id, m.edit_op FROM messages m
LEFT JOIN messages t ON m.kind = 'edit' AND t.session_id = m.session_id AND t.seq = m.to_seq AND t.kind IN {MSG_KINDS}
WHERE m.id > ?1 AND m.id <= ?2
  AND (m.kind IN {MSG_KINDS} OR (m.kind = 'edit' AND m.edit_op IN {REWRITE_OPS}))""",
)
_CAS = sql_registry.declare(
    "search.feed.cas", "maintenance",
    "UPDATE search_state SET indexed_through_msg = ?1 WHERE singleton = 1 AND indexed_through_msg = ?2",
)
_PRESENT = sql_registry.declare(
    "search.feed.present", "maintenance",
    """SELECT j.value, d.flags, EXISTS (SELECT 1 FROM search_purge q WHERE q.docid = j.value)
FROM json_each(?1) j LEFT JOIN search_doc d ON d.docid = j.value""",
    reason="the batch's documents only (a JSON array of at most one batch), each a primary-key seek of search_doc "
           "and of the purge queue",
    expect="VIRTUAL TABLE INDEX",
)
_DOC = sql_registry.declare(
    "search.feed.doc", "maintenance",
    "INSERT INTO search_doc(docid, message_id, session_id, seq, ts, flags) VALUES (?, ?, ?, ?, ?, ?)",
)
_WORDS = sql_registry.declare(
    "search.feed.words", "maintenance",
    "INSERT INTO search_msg(rowid, content, tool_name, tool_calls) VALUES (?, ?, ?, ?)",
)
_TRIGRAM = sql_registry.declare(
    "search.feed.trigram", "maintenance", "INSERT INTO search_trigram(rowid, content, tool_name) VALUES (?, ?, ?)",
)
_MERGE = {t: sql_registry.declare(f"search.merge.{t}", "maintenance", f"INSERT INTO {t}({t}, rank) VALUES ('merge', ?)")
          for t in ("search_msg", "search_trigram")}
_LEASE_CLAIM = sql_registry.declare(
    "search.lease.claim", "maintenance",
    """UPDATE projection_state SET job_holder = ?1, job_expires_at = ?2
WHERE singleton = 1 AND (job_holder IS NULL OR job_holder = ?1 OR job_expires_at IS NULL OR job_expires_at < ?3)""",
)
_LEASE_RELEASE = sql_registry.declare(
    "search.lease.release", "maintenance",
    "UPDATE projection_state SET job_holder = NULL, job_expires_at = NULL WHERE singleton = 1 AND job_holder = ?1",
)
_DEFERRED = sql_registry.declare(
    "search.deferred.total", "maintenance", "SELECT deferred_total FROM pj.projection_state WHERE singleton = 1",
)
_DEFERRED_CLEAR = sql_registry.declare(
    "search.deferred.clear", "maintenance",
    "UPDATE projection_state SET deferred_total = NULL, deferred_indexed = NULL WHERE singleton = 1",
)
_RESET = (
    sql_registry.declare("search.rebuild.words", "admin", "INSERT INTO search_msg(search_msg) VALUES ('delete-all')"),
    sql_registry.declare("search.rebuild.trigram", "admin",
                         "INSERT INTO search_trigram(search_trigram) VALUES ('delete-all')"),
    sql_registry.declare("search.rebuild.docs", "admin", "DELETE FROM search_doc"),
    sql_registry.declare("search.rebuild.state", "admin",
                         "UPDATE search_state SET indexed_through_msg = 0, avg_debt = '{}' WHERE singleton = 1"),
)


def _collect(rd: Any, lo: int, hi: int) -> tuple[dict[int, Doc], set[int], set[int]]:
    """On a read snapshot: the documents of the range's entries, of its ``prune_rewrite`` edits (their twins) and of
    its edits' targets, the range's own document ids and the edit targets below it."""
    own: set[int] = set()
    targets: set[int] = set()
    for entry_id, kind, target, op in rd.execute(_RANGE, (lo, hi)).fetchall():
        if kind == "edit":
            if target is not None:
                targets.add(int(target))
                if op == "prune_rewrite":
                    own.add(int(entry_id))                  # the twin: the body this edit replaced
        else:
            own.add(int(entry_id))
    below = targets - own
    docs = read_docs(rd, below, span=(lo, hi))              # the range's own entries as one range, targets by id
    return docs, own, below


def _write(pj: Any, lo: int, hi: int, docs: dict[int, Doc], own: set[int], targets: set[int]) -> Optional[bool]:
    """Inside a projections.db write transaction: CAS the cursor from ``lo`` to ``hi`` and write the batch's documents.
    None when another feeder moved the cursor; else whether averages debt was recorded."""
    if pj.execute(_CAS, (hi, lo)).rowcount != 1:
        return None
    candidates = sorted(i for i in own | targets if i in docs)
    # Only targets below the batch can be indexed already: the cursor sits at ``lo`` (the CAS above holds it), and no
    # document above the cursor is ever written (a batch writes ids at or below its own ``hi``, a rebuild empties the
    # index with the cursor), so the batch's own entries need no probe; a twin's entry is probed for the purge queue.
    probed = sorted({i for i in candidates if i in targets}
                    | {int(docs[i].message_id) for i in candidates if docs[i].twin and docs[i].message_id is not None})
    probe = pj.execute(_PRESENT, (json.dumps(probed),)).fetchall() if probed else []
    present = {int(r[0]): (int(r[1]), bool(r[2])) for r in probe if r[1] is not None}
    queued = {int(r[0]) for r in probe if r[2]}

    # A target below the batch is re-indexed only while indexed and not queued for the purge (a purge that ran first
    # must not see its document come back). A twin is written only while its entry is kept and not queued: a delete
    # committed after this batch's read queued the entry's id, never the twin's (the edit's).
    def kept(i: Optional[int]) -> bool:
        return i in own or (i in present and not present[i][1])
    write = [i for i in candidates
             if (kept(docs[i].message_id) and docs[i].message_id not in queued if docs[i].twin else kept(i))]
    stale = [(i, present[i][0]) for i in write if i in present]
    remove_docs(pj, stale)
    rows = [docs[i] for i in write]
    if rows:
        pj.executemany(_DOC, [(d.id, d.message_id if d.message_id is not None else d.id, d.session_id, d.seq,
                               d.created_at, d.flags) for d in rows])
        pj.executemany(_WORDS, [d.words_row() for d in rows])
        trigram = [d.trigram_row() for d in rows if d.trigram_eligible]
        if trigram:
            pj.executemany(_TRIGRAM, trigram)
    return bool(stale)


def _advance_over_gap(holder: Any, lo: int, gap: tuple[Optional[int], Optional[int]]) -> int:
    mark, queued_top = gap
    if mark is None or queued_top is None or queued_top <= lo or mark <= lo:
        return 0
    moved = holder.write(lambda pj: pj.execute(_CAS, (mark, lo)).rowcount == 1, file="projections")
    return int(mark) - lo if moved else 0


def feed_batch(holder: Any, batch: int = FEED_BATCH) -> int:
    """One feeder batch (module docstring); returns the entry ids it covered (0 at the head)."""
    gap = None
    with holder.read(snapshot=True) as rd:
        top, lo = (int(v or 0) for v in rd.execute(_TOP).fetchone())
        if top <= lo:
            gap = tuple(rd.execute(_GAP).fetchone())
        else:
            hi = min(top, lo + max(1, int(batch)))
            docs, own, targets = _collect(rd, lo, hi)
    if gap is not None:
        return _advance_over_gap(holder, lo, gap)
    owed = holder.write(lambda pj: _write(pj, lo, hi, docs, own, targets), file="projections")
    if owed is None:
        return 0
    if owed:
        apply_debt(holder)
    return hi - lo


def feed_now(holder: Any, batch: int = FEED_BATCH) -> int:
    """Feed until the cursor reaches the head; returns the entry ids covered."""
    total = 0
    while True:
        step = feed_batch(holder, batch)
        if not step:
            return total
        total += step


def merge(holder: Any, pages: int = MERGE_PAGES) -> None:
    """The incremental FTS5 merge the job runs every 10 s: a negative page budget merges only when a level is full."""
    def body(pj: Any) -> None:
        for statement in _MERGE.values():
            pj.execute(statement, (int(pages),))
    holder.write(body, file="projections")


def _claim(holder: Any, owner: str, wait_s: float) -> bool:
    """Claim (or renew) the projections job lease for ``owner``, retrying until ``wait_s``; whether it is held."""
    deadline = time.monotonic() + max(0.0, wait_s)
    while True:
        now = time.time()
        try:
            if holder.write(lambda pj: pj.execute(_LEASE_CLAIM, (owner, now + LEASE_TTL_S, now)).rowcount == 1,
                            file="projections", patience_s=max(0.0, deadline - time.monotonic())):
                return True
        except sqlite3.OperationalError as exc:
            if not is_sqlite_lock_error(exc):
                raise
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))


def _caught_up(holder: Any) -> bool:
    with holder.read(snapshot=True) as rd:
        top, lo = (int(v or 0) for v in rd.execute(_TOP).fetchone())
    return top <= lo


def rebuild(holder: Any, *, batch: int = REBUILD_BATCH, wait_s: float = REBUILD_PATIENCE_S) -> int:
    """Refeed both indexes from the stored rows under the job lease (module docstring); returns the indexes rebuilt
    (2), or 0 when the lease stays held by another owner past ``wait_s`` or is lost before the refeed ends. The
    deferred-rebuild columns are left as they are."""
    from . import runner

    owner = f"search-rebuild:{os.getpid()}:{secrets.token_hex(4)}"
    with runner.pause_for_rebuild(holder.db_path):
        if not _claim(holder, owner, wait_s):
            logger.warning("sqlite-v2 search rebuild deferred: another runner holds the projections job lease")
            return 0
        try:
            def reset(pj: Any) -> None:
                for statement in _RESET:
                    pj.execute(statement)
            holder.write(reset, file="projections")
            while True:
                if not _claim(holder, owner, 0.0):
                    logger.warning("sqlite-v2 search rebuild stopped: the projections job lease was taken over")
                    return 0
                if not feed_batch(holder, batch) and _caught_up(holder):
                    return 2
        finally:
            holder.write(lambda pj: pj.execute(_LEASE_RELEASE, (owner,)), file="projections")


def retry_deferred(holder: Any) -> bool:
    """Finish a rebuild ``projection_state`` marks deferred: one non-blocking lease claim, the refeed, then the mark
    cleared. True only when the index was rebuilt; False otherwise, never raising."""
    try:
        with holder.read() as rd:
            row = rd.execute(_DEFERRED).fetchone()
        if not row or row[0] is None or int(row[0]) <= 0:
            return False
        if rebuild(holder, wait_s=0.0) != 2:
            return False
        holder.write(lambda pj: pj.execute(_DEFERRED_CLEAR), file="projections")
        return True
    except Exception:  # health: allow BLE001 -- a recovery attempt never raises; the next tick retries
        logger.warning("sqlite-v2 deferred search recovery failed", exc_info=True)
        return False
