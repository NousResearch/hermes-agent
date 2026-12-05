"""The receipt-key enumerations (``local_session_ids``, ``legacy_adoption_scan``) seek the state_meta key index:
the same ids, in the same order, as the LIKE scans they replace for every key a writer stores."""
import contextlib
import types

import pytest

from persistence.authority.vocabulary import OwnerRule
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.authority._local import legacy_adoption_scan, local_session_ids
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.local_migration import LEGACY_PREFIX

# The scans before the key-index seek.
_RULE = OwnerRule(host_subject='uid:0', login_providers=frozenset(), messaging_labels=frozenset())
_OLD_IDS_SQL = 'SELECT key FROM state_meta WHERE key LIKE ?'
_OLD_MARKED_SQL = 'SELECT key FROM state_meta WHERE key LIKE ? OR key LIKE ?'

_WRITTEN = [
    *(POLICY_PREFIX + sid for sid in ('zeta', 'alpha', 'm', 'alpha2', 'B', 'shared')),
    *(LEGACY_PREFIX + sid for sid in ('legacy-z', 'legacy-a', 'shared')),
]
# Keys no writer stores: LIKE folded their case or matched ``_`` as a wildcard; an exact receipt prefix never does.
_LOOKALIKES = [
    POLICY_PREFIX.upper() + 'upper', 'Gateway.Local_Policy.v1:mixed', 'gateway.localXpolicy.v1:wild',
    LEGACY_PREFIX.upper() + 'upper', 'gateway.localXlegacy.v1:wild',
]
_OTHERS = [
    'gateway.local_policy.v1', 'gateway.local_policy.v2:x', 'gateway.local_policy.v1;x', 'gateway.local_legacy.v1',
    'gateway.local_legacy.v1;x', 'gateway.hosted.owner.v1:room', 'sessions_list_revision', 'heartbeat:x', 'a', 'zzz',
]


@pytest.fixture
def db(tmp_path):
    holder = StoreHolder(tmp_path / 'state.db')
    conn = holder._conn
    # Inserted out of key order so table (rowid) order and key order differ.
    conn.executemany('INSERT INTO state_meta(key, value) VALUES (?, ?)',
                     [(key, '{}') for key in reversed(_WRITTEN + _LOOKALIKES + _OTHERS)])
    conn.commit()
    yield holder
    holder.close()


def _pinned(conn):
    return types.SimpleNamespace(_read_ctx=lambda: contextlib.nullcontext(conn))


def _traced(conn, call):
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        result = call(_pinned(conn))
    finally:
        conn.set_trace_callback(None)
    return result, [sql for sql in statements if 'state_meta' in sql]


def test_local_session_ids_match_the_like_scan_in_store_order(db):
    conn = db._conn
    old = [row[0] for row in conn.execute(_OLD_IDS_SQL, (POLICY_PREFIX + '%',))]
    written = [key for key in old if key.startswith(POLICY_PREFIX)]
    assert set(old) - set(written) == set(_LOOKALIKES[:3])
    assert written == sorted(written)  # the old scan read the key index: key order
    assert local_session_ids(_pinned(conn)) == [key[len(POLICY_PREFIX):] for key in written]


def test_legacy_adoption_scan_marks_match_the_like_scan(db):
    conn = db._conn
    old = {row[0] for row in conn.execute(_OLD_MARKED_SQL, (POLICY_PREFIX + '%', LEGACY_PREFIX + '%'))}
    marked = {key[len(prefix):] for key in old for prefix in (POLICY_PREFIX, LEGACY_PREFIX) if key.startswith(prefix)}
    assert marked == {'zeta', 'alpha', 'm', 'alpha2', 'B', 'shared', 'legacy-z', 'legacy-a'}
    assert legacy_adoption_scan(_pinned(conn), _RULE)[1] == marked


@pytest.mark.parametrize('call', [local_session_ids, lambda holder: legacy_adoption_scan(holder, _RULE)],
                         ids=['local_session_ids', 'legacy_adoption_scan'])
def test_receipt_key_scans_seek_the_key_index(db, call):
    conn = db._conn
    _, [scan] = _traced(conn, call)
    plan = [row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + scan)]
    assert all(detail.startswith(('SEARCH', 'MULTI-INDEX OR', 'INDEX ')) for detail in plan), plan
    assert not any('TEMP B-TREE' in detail for detail in plan), plan
    calls = {row[5] for row in conn.execute('EXPLAIN ' + scan) if row[1] in ('Function', 'PureFunc')}
    assert not {call for call in calls if call.startswith(('like', 'json'))}, calls
