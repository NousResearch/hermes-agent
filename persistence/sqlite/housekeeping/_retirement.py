"""The reclaim of aged-out deletion tombstones the prune runs inside its deleting transaction, a module function on the
open connection. The deletion fence itself is the conversation store's (``conversation._store.retirement``)."""

from __future__ import annotations

import json
import time

from ..conversation._store.retirement import RETIRED_PREFIX
from ..conversation._store.terminal import ADMISSION_PREFIX, RESULT_PREFIX, WORKER_PREFIX, identity_key, steer_evidence_key
from ..gateway._routes import _EXPIRED, RETRY_HORIZON_S, ROUTE_FENCE_PREFIX, _reclaim_expired

__all__ = ["prune_retired_tombstones"]


_UNSTAMPED = "json_valid(value) AND json_extract(value, '$.retired_at') IS NULL"


def _load_admission_tombstone(raw: str | bytes) -> dict | None:
    try:
        # Only identity strings matter here, so skip integer conversion and its digit limit.
        row = json.loads(raw, parse_int=lambda _: None)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(row, dict):
        return None
    for field in ('admission_id', 'principal_id', 'target_session_id', 'request_id'):
        value = row.get(field)
        if not isinstance(value, str) or not value:
            return None
    try:
        row['admission_id'].encode('utf-8')
    except UnicodeEncodeError:
        return None
    return row


def prune_retired_tombstones(conn, older_than=RETRY_HORIZON_S):
    """Reclaim deletion tombstones retired more than *older_than* seconds ago: the terminal admission
    with its identity pointer and compacted result, terminal workers and a sweep's (``expires``)
    retired-session marker or shared routing fence. An admission's interrupted-steer evidence goes with its tombstone. A user delete's marker is the deletion fence itself and is never
    reclaimed: it holds only ``retired_at``, and without it a deleted id could be recreated,
    re-admitted or reissued as a Bot Chat generation.
    Tombstones written before ``retired_at`` existed are stamped now and age from this pass."""
    now = time.time()
    unstamped = conn.execute(f'SELECT key,value FROM state_meta WHERE key GLOB ? AND {_UNSTAMPED}',
                             (ADMISSION_PREFIX + '*',)).fetchall()
    conn.executemany("UPDATE state_meta SET value=json_set(value, '$.retired_at', ?) WHERE key=?",
                     ((now, key) for key, raw in unstamped if _load_admission_tombstone(raw) is not None))
    conn.execute("UPDATE state_meta SET value=json_set(value, '$.retired_at', ?) WHERE key GLOB ? "
                 f"AND {_UNSTAMPED}", (now, WORKER_PREFIX + '*'))
    cutoff = now - older_than
    for key, raw in conn.execute(f'SELECT key,value FROM state_meta WHERE key GLOB ? AND {_EXPIRED}',
                                 (ADMISSION_PREFIX + '*', cutoff)).fetchall():
        row = _load_admission_tombstone(raw)
        if row is None:
            continue
        conn.execute('DELETE FROM state_meta WHERE key IN (?,?,?,?)', (key, RESULT_PREFIX + row['admission_id'],
                     identity_key(row['principal_id'], row['target_session_id'], row['request_id']),
                     steer_evidence_key(row['admission_id'])))
    conn.execute(f'DELETE FROM state_meta WHERE key GLOB ? AND {_EXPIRED}', (WORKER_PREFIX + '*', cutoff))
    for prefix in (RETIRED_PREFIX, ROUTE_FENCE_PREFIX):
        _reclaim_expired(conn, prefix, cutoff)
