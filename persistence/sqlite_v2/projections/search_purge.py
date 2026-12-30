"""The search postings purge of the sqlite-v2 provider, and the BM25 averages debt every posting removal leaves.

Deleted entries reach ``search_purge(docid)`` after their delete commits (the delete path's post-commit queue insert;
it never deletes ``search_doc``). :func:`drain_purge` drains the queue in two projections.db transactions:

1. Up to ``batch`` queued docids at or below the feeder cursor (``search_state.indexed_through_msg``), in docid order:
   their ``%_docsize`` sizes are added to ``search_state.avg_debt``, their postings leave ``search_msg`` (and
   ``search_trigram`` when ``search_doc.flags`` says it holds them), their ``search_doc`` rows go, and the drained
   queue range is deleted, all at once. A docid above the cursor stays queued: a feeder batch may have read its entry
   before the delete and not committed yet, and draining it now would orphan the postings that batch writes.
2. The recorded debt is subtracted from each contentless table's averages record (``%_data`` id 1), which SQLite never
   updates on a ``contentless_delete=1`` DELETE, and cleared.

A crash between the two leaves the debt recorded; every later drain applies a leftover debt inside its own first
transaction before recording a new one. The feeder records the debt of a document it re-indexes the same way
(:func:`record_debt`).
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Sequence

from .. import sql_registry
from .search_docs import F_TRI

__all__ = ["DRAIN_BATCH", "apply_debt", "drain_purge", "pending", "record_debt", "remove_docs"]

DRAIN_BATCH = 2000

_TABLES = ("search_msg", "search_trigram")

_SIZES = {t: sql_registry.declare(
    f"search.purge.sizes.{t}", "maintenance", f"SELECT sz FROM {t}_docsize WHERE id IN (SELECT value FROM json_each(?1))",
    reason="the removed documents only (a JSON array the caller bounds), each a rowid seek",
    expect="USING INTEGER PRIMARY KEY (rowid=?)") for t in _TABLES}
_AVG_READ = {t: sql_registry.declare(f"search.purge.avg_read.{t}", "maintenance",
                                     f"SELECT block FROM {t}_data WHERE id = 1") for t in _TABLES}
_AVG_WRITE = {t: sql_registry.declare(f"search.purge.avg_write.{t}", "maintenance",
                                      f"UPDATE {t}_data SET block = ? WHERE id = 1") for t in _TABLES}
_DEBT_GET = sql_registry.declare("search.purge.debt_get", "maintenance",
                                 "SELECT avg_debt FROM search_state WHERE singleton = 1")
_DEBT_SET = sql_registry.declare("search.purge.debt_set", "maintenance",
                                 "UPDATE search_state SET avg_debt = ? WHERE singleton = 1")
_DELETE_POSTINGS = {t: sql_registry.declare(
    f"search.purge.postings.{t}", "maintenance", f"DELETE FROM {t} WHERE rowid = ?",
    reason="one document's postings by its rowid (FTS5's own rowid lookup)", expect="VIRTUAL TABLE INDEX 0:=")
    for t in _TABLES}
_DELETE_DOC = sql_registry.declare("search.purge.doc", "maintenance", "DELETE FROM search_doc WHERE docid = ?")
_BATCH = sql_registry.declare(
    "search.purge.batch", "maintenance",
    """SELECT search_purge.docid, d.flags FROM search_purge LEFT JOIN search_doc d ON d.docid = search_purge.docid
WHERE search_purge.docid <= (SELECT indexed_through_msg FROM search_state WHERE singleton = 1)
ORDER BY search_purge.docid LIMIT ? + 0""",
    reason="drains the queue from its front in primary-key order up to the feeder cursor and stops after LIMIT rows; "
           "the queue holds only deleted entries not yet drained",
    expect="search_purge")
_DONE = sql_registry.declare(
    "search.purge.done", "maintenance", "DELETE FROM search_purge WHERE docid BETWEEN ?1 AND ?2",
    reason="the drained primary-key range of the transient queue", expect="search_purge")
# A drain's cheap gate, on a reader: whether the queue's first docid is drainable (at or below the cursor; NULL when
# the queue is empty) and the debt owed.
_OWED = sql_registry.declare(
    "search.purge.owed", "maintenance",
    """SELECT (SELECT MIN(docid) FROM search_purge) <= (SELECT indexed_through_msg FROM search_state WHERE singleton = 1),
    (SELECT avg_debt FROM search_state WHERE singleton = 1)""")
_DEPTH = sql_registry.declare(
    "search.purge.depth", "maintenance", "SELECT COUNT(*) FROM search_purge",
    reason="b-tree count of the transient queue (0 when drained)", expect="search_purge")


def _varints(blob: bytes) -> list[int]:
    out, i = [], 0
    while i < len(blob):
        value = 0
        while True:
            byte = blob[i]
            i += 1
            value = (value << 7) | (byte & 0x7F)
            if not byte & 0x80:
                break
        out.append(value)
    return out


def _encode_varints(values: Iterable[int]) -> bytes:
    out = bytearray()
    for value in values:
        if value < 0:
            raise ValueError("an FTS5 averages total would go negative")
        groups = []
        while True:
            groups.append(value & 0x7F)
            value >>= 7
            if not value:
                break
        groups.reverse()
        out += bytes([g | 0x80 for g in groups[:-1]] + [groups[-1]])
    return bytes(out)


def _load_debt(conn: Any) -> dict[str, list[int]]:
    row = conn.execute(_DEBT_GET).fetchone()
    return json.loads(row[0]) if row and row[0] else {}


def record_debt(conn: Any, words: Sequence[int], trigram: Sequence[int]) -> None:
    """Inside a projections.db write transaction, before the documents' postings are deleted: add their sizes (one
    row each plus their per-column token counts) to the recorded averages debt."""
    if not words and not trigram:
        return
    debt = _load_debt(conn)
    for table, ids in (("search_msg", words), ("search_trigram", trigram)):
        if not ids:
            continue
        acc = debt.get(table)
        for (size,) in conn.execute(_SIZES[table], (json.dumps(list(ids)),)).fetchall():
            add = [1, *_varints(size)]
            acc = add if acc is None else [a + b for a, b in zip(acc, add)]
        if acc is not None:
            debt[table] = acc
    conn.execute(_DEBT_SET, (json.dumps(debt),))


def remove_docs(conn: Any, rows: Sequence[tuple[int, int]]) -> None:
    """Inside a projections.db write transaction: record the debt of ``rows`` (docid, flags), then remove their
    postings and their ``search_doc`` rows."""
    if not rows:
        return
    words = [docid for docid, _flags in rows]
    trigram = [docid for docid, flags in rows if flags & F_TRI]
    record_debt(conn, words, trigram)
    conn.executemany(_DELETE_POSTINGS["search_msg"], [(d,) for d in words])
    if trigram:
        conn.executemany(_DELETE_POSTINGS["search_trigram"], [(d,) for d in trigram])
    conn.executemany(_DELETE_DOC, [(d,) for d in words])


def _apply_debt_in(conn: Any) -> bool:
    debt = _load_debt(conn)
    if not debt:
        return False
    for table, owed in debt.items():
        row = conn.execute(_AVG_READ[table]).fetchone()
        current = _varints(row[0]) if row and row[0] else []
        conn.execute(_AVG_WRITE[table], (_encode_varints([a - b for a, b in zip(current, owed)]),))
    conn.execute(_DEBT_SET, ("{}",))
    return True


def apply_debt(holder: Any) -> bool:
    """The second transaction: subtract the recorded debt from the averages records and clear it. True when a debt
    was applied."""
    return bool(holder.write(_apply_debt_in, file="projections"))


def drain_purge(holder: Any, batch: int = DRAIN_BATCH) -> int:
    """One drain of the purge queue (module docstring); returns the queued docids dequeued (0 when none is drainable
    yet). A leftover debt is applied even when nothing is queued. A tick with nothing drainable and no debt (the steady
    state) learns so on a reader and never takes the projections writer lock."""
    with holder.read() as conn:
        drainable, debt = conn.execute(_OWED).fetchone()
    if not drainable and not (debt and json.loads(debt)) and not holder.read_only:   # read-only still refuses below
        return 0

    def first(conn: Any) -> tuple[int, bool]:
        _apply_debt_in(conn)                       # an interrupted drain's debt goes before any new one
        rows = conn.execute(_BATCH, (int(batch),)).fetchall()
        if not rows:
            return 0, False
        remove_docs(conn, [(int(docid), int(flags)) for docid, flags in rows if flags is not None])
        conn.execute(_DONE, (rows[0][0], rows[-1][0]))
        return len(rows), True

    drained, owed = holder.write(first, file="projections")
    if owed:
        apply_debt(holder)
    return drained


def pending(holder: Any) -> int:
    """Work the purge still owes: queued docids, plus one while an averages debt is unapplied."""
    with holder.read(snapshot=True) as conn:
        depth = conn.execute(_DEPTH).fetchone()[0]
        owed = bool(_load_debt(conn))
    return int(depth) + (1 if owed else 0)
