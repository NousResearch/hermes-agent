"""Boot's local receipt scan reads each receipt's target from idx_state_meta_local_policy_target: the same ids
as the blob-parsing scan it replaces, without evaluating JSON per receipt."""
import contextlib
import json
import types

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.authority._local import local_receipt_ids
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.retirement import VIEWER_CLOSE_PREFIX
from persistence.sqlite.conversation._store.sessions import create_session

# The scan before the index: LIKE over the keys and a JSON parse of every receipt blob.
_BLOB_SCAN_SQL = (
    "SELECT m.key FROM state_meta m LEFT JOIN sessions s "
    "ON s.id = CASE WHEN json_valid(m.value) THEN json_extract(m.value, '$.entry.session_id') END "
    "WHERE m.key LIKE ? AND (s.ended_at IS NULL OR s.end_reason = 'compression' "
    "OR EXISTS (SELECT 1 FROM session_admissions a WHERE a.target_session_id = substr(m.key, ?) "
    "AND a.status IN ('queued','started','unknown')) "
    "OR EXISTS (SELECT 1 FROM state_meta c WHERE c.key = ? || substr(m.key, ?)))")


def _receipt(target):
    return json.dumps({'entry': {'session_id': target}, 'policy': {'config_json': 'x' * 4096}})


@pytest.fixture
def db(tmp_path):
    holder = StoreHolder(tmp_path / 'state.db')
    yield holder
    holder.close()


def _pinned(conn):
    return types.SimpleNamespace(_read_ctx=lambda: contextlib.nullcontext(conn))


def test_boot_scan_returns_the_blob_scan_ids_for_every_receipt_shape(db):
    conn = db._conn
    for sid in ('open', 'ended', 'a', 'ab', 'compressed', 'tip', 'queued', 'started', 'unknown', 'terminal',
                'closed', 'bad', 'routed', 'routed-ended', 'child-open', 'child-ended', 'nullid'):
        create_session(db, sid, source='cli')
    conn.execute("UPDATE sessions SET ended_at=1, end_reason='user_exit' WHERE id IN "
                 "('ended','a','ab','queued','started','unknown','terminal','closed','bad','routed-ended','child-ended',"
                 "'nullid')")
    conn.execute("UPDATE sessions SET ended_at=1, end_reason='compression' WHERE id='compressed'")
    conn.executemany('INSERT INTO state_meta(key,value) VALUES(?,?)', [
        *((POLICY_PREFIX + sid, _receipt(sid)) for sid in (
            'open', 'ended', 'a', 'ab', 'compressed', 'queued', 'started', 'unknown', 'terminal', 'closed')),
        (POLICY_PREFIX + 'bad', '{not json'),                    # joins no session: restored
        (POLICY_PREFIX + 'routed', _receipt('child-open')),      # target open
        (POLICY_PREFIX + 'routed-ended', _receipt('child-ended')),
        (POLICY_PREFIX + 'missing', _receipt('no-such-row')),   # no session row: restored
        (POLICY_PREFIX + 'nullid', json.dumps({'entry': {}})),
        (VIEWER_CLOSE_PREFIX + 'closed', '{}'),
        ('gateway.other.v1:ended', _receipt('open')),
    ])
    for status in ('queued', 'started', 'unknown', 'terminal'):
        conn.execute(
            "INSERT INTO session_admissions(admission_id, request_id, principal_id, target_session_id, lineage_json, "
            "payload_json, payload_digest, intent, status, owner_epoch, generation) "
            "VALUES (?, ?, 'p', ?, '[]', '{}', 'd', 'queue', ?, 1, 1)", (status, status, status, status))
    conn.commit()

    start = len(POLICY_PREFIX) + 1
    expected = sorted(row[0][len(POLICY_PREFIX):] for row in conn.execute(
        _BLOB_SCAN_SQL, (POLICY_PREFIX + '%', start, VIEWER_CLOSE_PREFIX, start)))
    assert expected == ['bad', 'closed', 'compressed', 'missing', 'nullid', 'open', 'queued', 'routed', 'started',
                        'unknown']
    assert sorted(local_receipt_ids(_pinned(conn))) == expected


def test_boot_scan_reads_targets_from_the_index_without_parsing_receipts(db):
    """The scan visits every receipt, so its VM steps grow with the count either way; what must not happen is a JSON
    parse (or LIKE) of each tens-of-KB blob, which only the compiled program shows (#162953)."""
    conn = db._conn
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        assert local_receipt_ids(_pinned(conn)) == []
    finally:
        conn.set_trace_callback(None)
    [scan] = [sql for sql in statements if 'state_meta' in sql]
    plan = [row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + scan)]
    assert any('COVERING INDEX idx_state_meta_local_policy_target' in detail for detail in plan), plan
    calls = {row[5] for row in conn.execute('EXPLAIN ' + scan) if row[1] in ('Function', 'PureFunc')}
    assert not {call for call in calls if call.startswith(('json', 'like'))}, calls
