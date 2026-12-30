"""The reclaim of aged-out deletion tombstones the prune runs inside its deleting transaction, a module function on the
open connection. The deletion fence itself is the conversation store's (``conversation._store.retirement``)."""

from __future__ import annotations

import json
import logging
import time

from ..conversation._store.retirement import RETIRED_PREFIX
from ..conversation._store.terminal import ADMISSION_PREFIX, RESULT_PREFIX, WORKER_PREFIX, identity_key, steer_evidence_key
from ..gateway._routes import _EXPIRED, RETRY_HORIZON_S, ROUTE_FENCE_PREFIX, _reclaim_expired

__all__ = ["prune_retired_tombstones"]

_log = logging.getLogger(__name__)


def prune_retired_tombstones(conn, older_than=RETRY_HORIZON_S):
    """Reclaim deletion tombstones retired more than *older_than* seconds ago: the terminal admission
    with its identity pointer and compacted result, terminal workers and a sweep's (``expires``)
    retired-session marker or shared routing fence. An admission's interrupted-steer evidence goes with its tombstone. A user delete's marker is the deletion fence itself and is never
    reclaimed: it holds only ``retired_at``, and without it a deleted id could be recreated,
    re-admitted or reissued as a Bot Chat generation.
    Tombstones written before ``retired_at`` existed are stamped now and age from this pass."""
    prefixes = (ADMISSION_PREFIX, WORKER_PREFIX)
    now = time.time()
    for prefix in prefixes:
        conn.execute("UPDATE state_meta SET value=json_set(value, '$.retired_at', ?) WHERE key GLOB ? "
                     "AND json_valid(value) AND json_extract(value, '$.retired_at') IS NULL", (now, prefix + '*'))
    cutoff = now - older_than
    for key, raw in conn.execute(f'SELECT key,value FROM state_meta WHERE key GLOB ? AND {_EXPIRED}',
                                 (ADMISSION_PREFIX + '*', cutoff)).fetchall():
        row = json.loads(raw)
        conn.execute('DELETE FROM state_meta WHERE key IN (?,?,?,?)', (key, RESULT_PREFIX + row['admission_id'],
                     identity_key(row['principal_id'], row['target_session_id'], row['request_id']),
                     steer_evidence_key(row['admission_id'])))
    conn.execute(f'DELETE FROM state_meta WHERE key GLOB ? AND {_EXPIRED}', (WORKER_PREFIX + '*', cutoff))
    for prefix in (RETIRED_PREFIX, ROUTE_FENCE_PREFIX):
        _reclaim_expired(conn, prefix, cutoff)
    reclaimed = _reclaim_orphan_results(conn)
    if reclaimed:
        _log.info('prune_retired_tombstones reclaimed %d orphaned terminal-result row(s) '
                  '(no session_admissions row and no admission tombstone)', reclaimed)


def _reclaim_orphan_results(conn):
    """Reclaim terminal-result rows whose owning admission is UNREACHABLE: neither a live
    `session_admissions` row nor an `ADMISSION_PREFIX` tombstone still inside the retry horizon
    exists for the row's id. The owner-iterating reclaim above reaches a result ONLY THROUGH its
    admission tombstone, so a result whose admission row was removed without a tombstone (a release
    that predates the runtime fence) is never visited and accrues in `state_meta` without bound.

    The owner test is PER ROW, negated against BOTH owners; it is never the owner table's aggregate
    emptiness, which is non-empty whenever any live admission exists. A row whose admission is
    retired-but-within-horizon keeps its tombstone and is spared, preserving the byte-exact retry
    reply the horizon exists to hold; a row whose admission is LIVE is spared too."""
    # `state_meta AS m`: without the alias the subqueries' unqualified `key` binds to the
    # INNER `state_meta adm`, so the tombstone guard compares each row against ITSELF and reports
    # every row an orphan. The outer key MUST be qualified (`m.key`).
    cur = conn.execute(
        'DELETE FROM state_meta AS m WHERE m.key GLOB ? '
        'AND NOT EXISTS (SELECT 1 FROM session_admissions a WHERE a.admission_id = substr(m.key, ?)) '
        'AND NOT EXISTS (SELECT 1 FROM state_meta adm WHERE adm.key = ? || substr(m.key, ?))',
        (RESULT_PREFIX + '*', len(RESULT_PREFIX) + 1, ADMISSION_PREFIX, len(RESULT_PREFIX) + 1))
    return cur.rowcount
