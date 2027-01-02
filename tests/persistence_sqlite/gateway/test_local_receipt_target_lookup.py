"""The gateway's scoped handoff should only inspect receipts for the rows being repointed."""
import json
import sqlite3
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema import reconcile_state_schema
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.gateway._local_lineage import moved_receipts


def _receipt(target, route='local'):
    return json.dumps({'entry': {'session_id': target}, 'route': route})


@pytest.mark.parametrize("opener", ["writer", "raw"])
def test_scoped_handoff_after_repairing_missing_receipt_value(tmp_path, opener):
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE state_meta (key TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO state_meta(key) VALUES (?)", (POLICY_PREFIX + "owner",))

    if opener == "writer":
        with closing(StoreHolder(path)):
            pass
    else:
        with closing(sqlite3.connect(path)) as conn:
            reconcile_state_schema(conn, tmp_path)

    with closing(sqlite3.connect(path)) as conn:
        conn.execute("INSERT INTO sessions(id, source, started_at, session_key) VALUES ('head', 'discord', 1, 'peer')")
        conn.execute("UPDATE state_meta SET value=? WHERE key=?", (_receipt("head"), POLICY_PREFIX + "owner"))
        assert moved_receipts(conn, {"head"}) == {"owner": ("head", "discord")}


@pytest.mark.parametrize("analyzed", [False, True], ids=["fresh", "analyzed"])
def test_scoped_handoff_on_an_existing_store(tmp_path, analyzed):
    path = tmp_path / 'state.db'
    with closing(StoreHolder(path)):
        pass
    with closing(sqlite3.connect(path)) as conn, conn:
        # Reopen a populated database that predates the target index.
        conn.execute('DROP INDEX IF EXISTS idx_state_meta_local_target')
        conn.executemany('INSERT INTO sessions(id, source, started_at, session_key) VALUES (?, ?, 1, ?)', [
            ('head', 'discord', 'peer'), ('other', 'telegram', 'peer2'), ('7', 'discord', 'peer'),
            ('same', 'cli', 'local'), ('unrouted', 'cli', None),
        ])
        receipts = [(POLICY_PREFIX + f'other-{i}', _receipt('other')) for i in range(2000)]
        conn.executemany('INSERT INTO state_meta(key, value) VALUES (?, ?)', receipts + [
            (POLICY_PREFIX + 'owner', _receipt('head')), (POLICY_PREFIX + 'numeric', _receipt(7)),
            (POLICY_PREFIX + 'same', _receipt('same')), (POLICY_PREFIX + 'missing', _receipt('gone')),
            (POLICY_PREFIX + 'unrouted', _receipt('unrouted')), (POLICY_PREFIX + 'broken', '{bad json'),
            ('unrelated-key', _receipt('head')),
        ])

    with closing(StoreHolder(path)):
        pass
    with closing(sqlite3.connect(path)) as conn, conn:
        if analyzed:
            conn.execute("ANALYZE")
        # Abort after 5000 VM instructions: ample for two indexed probes, too few for a prefix scan.
        conn.set_progress_handler(lambda: 1, 5000)
        try:
            assert moved_receipts(conn, {'head', '7'}) == {
                'owner': ('head', 'discord'), 'numeric': ('7', 'discord'),
            }
            assert moved_receipts(conn, {'gone', 'same', 'unrouted'}) == {}
            assert moved_receipts(conn, set()) == {}
            assert moved_receipts(conn, {7}) == {}
        finally:
            conn.set_progress_handler(None, 0)
        assert len(moved_receipts(conn)) == 2002

        conn.execute('UPDATE state_meta SET value=? WHERE key=?', (_receipt('other'), POLICY_PREFIX + 'owner'))
        assert moved_receipts(conn, {'head'}) == {}
        assert moved_receipts(conn, {'other'})['owner'] == ('other', 'telegram')
