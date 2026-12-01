"""Lossless shrinkage of the settled-result rows a live session keeps forever.

Every settled turn leaves one ``gateway.admission.result.v1.*`` row holding its reply plus a copy
of that turn's transcript. Nothing reclaims it while its session lives (``prune_retired_tombstones``
only reaches retired sessions), so the family grows with turn count, not with session age.

This pass does not change what any reader sees: each row keeps its exact bytes and is only stored
compressed (see ``terminal.store_result_text``). It is a one-off backfill for rows written before
the codec compressed on write, and a no-op afterwards.
"""

import time

_RESULT_GLOB = 'gateway.admission.result.v1.*'

#: Rows rewritten per write transaction. A 2.5 GB store carries hundreds of rows worth of savings and
#: each costs a few milliseconds to compress, so an unchunked pass would hold the store's writer for
#: seconds while settlements queue behind it.
BATCH_ROWS = 100


def compress_settled_results(conn, *, min_bytes=None, limit=None, after=None):
    """Compress stored result rows that are still text and still large enough; returns how many
    rows this transaction rewrote.

    A row is rewritten only when the compressed form is strictly smaller, so a repeat pass over the
    same rows rewrites nothing (they are already BLOBs). Rows below ``min_bytes`` are left as text
    on purpose: they carry single-digit kilobytes and would pay a decode on every read for it.
    ``limit`` bounds the transaction and ``after`` continues a scan (keys are visited in order), so
    a caller can walk the family without re-selecting what a batch left as text — see
    ``_compress_batch``, which is what the loops should use.
    """
    rewritten, _scanned, _last = _compress_batch(conn, min_bytes=min_bytes, limit=limit, after=after)
    return rewritten


def _compress_batch(conn, *, min_bytes=None, limit=None, after=None):
    """One batch of the backfill: ``(rewritten, scanned, last_key)``.

    ``scanned`` is what tells a caller whether the walk is done, not ``rewritten``: a full batch
    that rewrote nothing (every row in it is one the codec leaves as text) still means there may be
    rows behind it. Judging exhaustion by rewrites makes such a row a permanent occupant of the
    batch window — the next pass re-selects the same prefix and the tail is never reached.
    """
    from persistence.sqlite.conversation._store.terminal import (
        COMPRESS_MIN_BYTES, compression_enabled, store_result_text)
    if not compression_enabled():
        return 0, 0, None  # the operator asked for rows their previous release can still read
    floor = COMPRESS_MIN_BYTES if min_bytes is None else min_bytes
    sql = ('SELECT key, value FROM state_meta WHERE key GLOB ? AND typeof(value) = ? '
           'AND LENGTH(CAST(value AS BLOB)) >= ?')
    params: list = [_RESULT_GLOB, 'text', floor]
    if after is not None:
        sql += ' AND key > ?'
        params.append(after)
    sql += ' ORDER BY key'
    if limit is not None and limit > 0:
        sql += ' LIMIT ?'
        params.append(int(limit))
    rows = conn.execute(sql, tuple(params)).fetchall()
    rewritten = 0
    for key, value in rows:
        text = value if isinstance(value, str) else value.decode('utf-8')
        if len(text.encode('utf-8')) < floor:
            continue
        packed = store_result_text(text)
        if isinstance(packed, (bytes, bytearray)):
            conn.execute('UPDATE state_meta SET value=? WHERE key=?', (bytes(packed), key))
            rewritten += 1
    return rewritten, len(rows), (rows[-1][0] if rows else None)


def settled_result_bytes(conn):
    """``(rows, stored bytes)`` of the settled-result family, for logs and tests."""
    row = conn.execute('SELECT COUNT(*), COALESCE(SUM(LENGTH(CAST(value AS BLOB))), 0) '
                       'FROM state_meta WHERE key GLOB ?', (_RESULT_GLOB,)).fetchone()
    return (row[0], row[1])


def mark_settled_result_compression(conn, *, now=None):
    """Stamp the pass so a caller can see when it last ran."""
    stamp = str(int(time.time() if now is None else now))
    conn.execute("INSERT INTO state_meta(key,value) VALUES('last_settled_result_compression',?) "
                 "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (stamp,))
    return stamp


def run_settled_result_compression(conn, *, now=None, batch=None):
    """One complete backfill in the caller's transaction: walk the family in batches, then stamp."""
    batch = BATCH_ROWS if batch is None else batch
    total, after = 0, None
    while True:
        done, scanned, last = _compress_batch(conn, limit=batch, after=after)
        total += done
        if scanned < batch:
            break
        after = last
    mark_settled_result_compression(conn, now=now)
    return total
