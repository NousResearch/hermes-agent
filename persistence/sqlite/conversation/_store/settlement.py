"""Human attention receipts, independent of archive, task state and read watermarks."""

import json
import time

from persistence.core.errors import AuthorityRefusal

from ...authority._runtime_guards import require_idle
from .session_flags import _LINEAGE_CTE_SQL, _set_lineage_column_in_transaction
from .sql_common import _sql_session_last_active


def _require_unchanged_inactivity(conn, ids: list[str], before: float) -> None:
    # The renderer can be older than the mutation snapshot. This predicate and
    # the receipt write share one transaction on the owning profile's store.
    if conn.execute(
        'SELECT 1 FROM sessions s WHERE s.id IN (SELECT value FROM json_each(?)) AND ('
        's.pinned=1 OR s.settled_at IS NOT NULL OR COALESCE(s.settlement_active_at,0)>? OR '
        f'COALESCE({_sql_session_last_active("s")},0)>?) LIMIT 1',
            (json.dumps(ids), before, before)).fetchone():
        raise AuthorityRefusal('session_busy')


def set_settled_in_transaction(holder, conn, session_id: str, settled: bool, *, auto_before: float | None = None) -> list[str]:
    ids = [row[0] for row in conn.execute(
        _LINEAGE_CTE_SQL + 'SELECT id FROM lineage', (session_id, session_id))]
    if settled:
        if auto_before is not None:
            _require_unchanged_inactivity(conn, ids, auto_before)
        related = [row[0] for row in conn.execute(
            _LINEAGE_CTE_SQL + ", obligations(id) AS (SELECT id FROM lineage UNION "
            "SELECT child.id FROM sessions child JOIN obligations parent ON child.parent_session_id=parent.id "
            "WHERE CASE WHEN json_valid(child.model_config) THEN json_extract(child.model_config, '$._delegate_from') END IS NOT NULL) "
            "SELECT id FROM obligations", (session_id, session_id))]
        require_idle(holder, conn, related)
        rows = conn.execute(
            'SELECT archived, last_read_at, handoff_error FROM sessions WHERE id IN '
            '(SELECT value FROM json_each(?))', (json.dumps(ids),)).fetchall()
        if any(row['archived'] or row['handoff_error'] for row in rows):
            raise AuthorityRefusal('session_busy')
        if any(row['last_read_at'] == 0 for row in rows):
            raise AuthorityRefusal('session_unread')
        if conn.execute(
            'SELECT 1 FROM messages m JOIN sessions s ON s.id=m.session_id '
            'WHERE s.id IN (SELECT value FROM json_each(?)) AND s.last_read_at IS NOT NULL '
            'AND m.timestamp>s.last_read_at AND m.active=1 LIMIT 1',
            (json.dumps(ids),)).fetchone():
            raise AuthorityRefusal('session_unread')
    if not settled:
        _set_lineage_column_in_transaction(holder, conn, 'settlement_active_at', session_id, time.time())
    return _set_lineage_column_in_transaction(
        holder, conn, 'settled_at', session_id, time.time() if settled else None)


def wake_in_transaction(holder, conn, session_id: str) -> None:
    row = conn.execute(
        'SELECT settled_at,parent_session_id,end_reason FROM sessions WHERE id=?', (session_id,)).fetchone()
    # A fresh compression tip can lack its ancestor's receipt; only a plain, unsettled root bypasses the walk.
    if row is None or (row['settled_at'] is None and row['parent_session_id'] is None and row['end_reason'] != 'compression'):
        return
    conn.execute(
        _LINEAGE_CTE_SQL + 'UPDATE sessions SET last_read_at=COALESCE(last_read_at,settled_at), settled_at=NULL, runtime_revision=runtime_revision+1 '
        'WHERE id IN (SELECT id FROM lineage) AND settled_at IS NOT NULL', (session_id, session_id))
