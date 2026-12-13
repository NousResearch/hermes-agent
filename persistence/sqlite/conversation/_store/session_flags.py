"""Lineage selectors and metadata writes shared by transcript, session and authority modules."""

from typing import Any

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema_ddl import _non_continuation_child_sql


_LINEAGE_CTE_SQL = f"""
            WITH RECURSIVE
              ancestors(id) AS (
                SELECT ?
                UNION
                SELECT parent.id
                FROM ancestors a
                JOIN sessions child ON child.id = a.id
                JOIN sessions parent ON parent.id = child.parent_session_id
                WHERE parent.end_reason = 'compression'
{_non_continuation_child_sql('child.', 'parent.id')}
              ),
              descendants(id) AS (
                SELECT ?
                UNION
                SELECT child.id
                FROM descendants d
                JOIN sessions parent ON parent.id = d.id
                JOIN sessions child ON child.parent_session_id = parent.id
                WHERE parent.end_reason = 'compression'
{_non_continuation_child_sql('child.', 'parent.id')}
              ),
              lineage(id) AS (
                SELECT id FROM ancestors
                UNION
                SELECT id FROM descendants
              )"""


def _set_lineage_column_in_transaction(holder: StoreHolder, conn, column: str, session_id: str, value: Any, *,
                                       extra_set_sql: str = ""):
    """Return affected IDs so authority revisions share this exact lineage selector. A plain
    ``archived`` write (canonical mutation, user/CLI/API) is the DELIBERATE archive and clears
    the idle sweep's ``auto_archived`` provenance, same as :meth:`set_session_archived`."""
    if column == "archived" and not extra_set_sql:
        extra_set_sql = ", auto_archived = 0"
    return [row[0] for row in conn.execute(
        _LINEAGE_CTE_SQL + f"""
            UPDATE sessions
            SET {column} = ?{extra_set_sql}
            WHERE id IN (SELECT id FROM lineage)
            RETURNING id
            """,
        (session_id, session_id, value),
    ).fetchall()]
