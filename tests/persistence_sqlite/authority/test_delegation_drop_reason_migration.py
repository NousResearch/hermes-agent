"""Lazy column catch-up for the delegation drop cause: a store created before ``drop_reason`` and ``dropped_at`` gains both on open, and its existing rows keep NULL (no cause is invented for an old drop)."""

from __future__ import annotations

import re
import sqlite3

from persistence import DelegationId
from persistence.authority.coordination import DeliveryState
from persistence.sqlite._schema_ddl import SCHEMA_SQL
from tests.persistence_sqlite.conftest import store_for


def test_an_old_store_gains_the_drop_columns_and_old_rows_stay_unstamped(backend, scope_a):
    legacy_sql = re.sub(r",\n    -- Why and when the delivery.*?dropped_at REAL\n", "\n", SCHEMA_SQL, flags=re.DOTALL)
    assert "drop_reason" not in legacy_sql
    path = store_for(scope_a)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(legacy_sql)
        conn.execute("""INSERT INTO async_delegations (delegation_id, origin_session, state, dispatched_at, updated_at,
                        delivery_state, parent_session_id) VALUES ('old-drop', 'k', 'completed', 1.0, 1.0, 'dropped', 'p-1')""")
        conn.commit()
    finally:
        conn.close()
    coord = backend.open(scope_a).coordination
    record = coord.get_delegation(delegation_id=DelegationId("old-drop"))
    assert (record.delivery_state, record.drop_reason, record.dropped_at) == (DeliveryState.DROPPED, None, None)
    assert [(row.delegation_id, row.drop_reason, row.dropped_at) for row in coord.list_dropped_deliveries(parent_session_id="p-1")] == [("old-drop", None, None)]
    conn = sqlite3.connect(path)
    try:
        columns = {row[1]: row[2] for row in conn.execute("PRAGMA table_info(async_delegations)")}
    finally:
        conn.close()
    assert (columns["drop_reason"], columns["dropped_at"]) == ("TEXT", "REAL")
