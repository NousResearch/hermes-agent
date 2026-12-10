"""A settled turn's stored result never outlives its session's retention.

The exact-retry horizon for stored results was the fixed 7-day ``RETRY_HORIZON_S``. With
``sessions.retention_days: 3`` a reporter's result rows lived at least twice as long as their
sessions. The retention prune now caps the result cache at that window (floor: one day, ceiling:
the 7-day horizon). The deletion tombstones and their fence are unchanged.
"""
import time
from contextlib import closing

import pytest

from persistence.authority.runtime import Delete
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.state_growth import (
    MEDIA_ROOT, admin, new_store, create, append, prune, auto_prune, admit, claim, age, flush,
)
from gateway.session_results import admission_result, retain_result

DAY = 86400


def _age(db, session_id, at):
    raw_holder(db)._conn.execute("UPDATE sessions SET started_at=?, last_activity_at=? WHERE id=?", (at, at, session_id))
    raw_holder(db)._conn.execute("UPDATE messages SET timestamp=? WHERE session_id=?", (at, session_id))
    raw_holder(db)._conn.commit()


def _settled(db, epoch, session_id, request_id='turn'):
    admit(db, epoch=epoch, principal_id='api', session_id=session_id,
                        request_id=request_id, payload={'text': request_id})
    row = claim(db, epoch=epoch, session_id=session_id)
    retain_result(db, epoch=epoch, row=row, result={'result': {'final_response': 'reply', 'messages': []}, 'usage': {}})
    return row['admission_id']


def test_a_result_does_not_outlive_the_retention_window(tmp_path):
    with closing(new_store(tmp_path / 'state.db')) as db:
        epoch = db.runtime.begin_epoch(instance_id='owner')
        for sid in ('stale', 'fresh'):
            create(db, sid, source='api_server')  # open: prune never deletes it
            append(db, sid, 'user', 'hello')
        stale, fresh = _settled(db, epoch, 'stale'), _settled(db, epoch, 'fresh')
        _age(db, 'stale', time.time() - 4 * DAY)
        _age(db, 'fresh', time.time() - 2 * DAY)

        auto_prune(db, retention_days=3, vacuum=False)

        assert admission_result(db, stale) is None, 'a result outlived sessions.retention_days'
        assert admission_result(db, fresh)['result']['final_response'] == 'reply'
        assert db.sessions.get('stale') is not None  # the session itself follows its own rules


def _age_tombstone(db, admission_id, at):
    from persistence.sqlite.conversation._store.terminal import ADMISSION_PREFIX
    raw_holder(db)._conn.execute("UPDATE state_meta SET value=json_set(value, '$.retired_at', ?) WHERE key=?",
                     (at, ADMISSION_PREFIX + admission_id))
    raw_holder(db)._conn.commit()


@pytest.mark.parametrize('delete_route', ['direct', 'runtime'])
def test_a_deleted_session_keeps_its_retry_result_as_long_as_its_tombstone(tmp_path, delete_route):
    """A shorter retention caps live sessions' results, not the delete fence: while the tombstone
    stands, an exact retry of the deleted session's turn replays its reply instead of a 409."""
    from types import SimpleNamespace
    from gateway.session_api_turn import _settled_api_result
    from persistence.sqlite.conversation._store.terminal import ADMISSION_PREFIX, RESULT_PREFIX
    with closing(new_store(tmp_path / 'state.db')) as db:
        epoch = db.runtime.begin_epoch(instance_id='owner')
        create(db, 'gone', source='api_server')
        append(db, 'gone', 'user', 'hello')
        admission = _settled(db, epoch, 'gone')
        if delete_route == 'direct':
            db.sessions.delete('gone', media_root=MEDIA_ROOT)
        else:
            current = db.sessions.get('gone')
            db.runtime.mutate(epoch, principal_id='api', session_id='gone', request_id='delete',
                              expected_revision=current.runtime_revision,
                              expected_generation=current.runtime_generation,
                              command=Delete(), media_root=MEDIA_ROOT, owner=None)
        assert db.sessions.get('gone') is None

        def _rows():
            return [raw_holder(db)._conn.execute('SELECT 1 FROM state_meta WHERE key=?', (k + admission,)).fetchone() is not None
                    for k in (ADMISSION_PREFIX, RESULT_PREFIX)]

        _age_tombstone(db, admission, time.time() - 4 * DAY)
        auto_prune(db, retention_days=3, min_interval_hours=0, vacuum=False)
        assert _rows() == [True, True]
        assert _settled_api_result(SimpleNamespace(persistence=db), admission)[0]['final_response'] == 'reply'

        _age_tombstone(db, admission, time.time() - 8 * DAY)
        auto_prune(db, retention_days=3, min_interval_hours=0, vacuum=False)
        assert _rows() == [False, False]


def test_a_compressed_conversation_keeps_its_results_while_its_tip_is_active(tmp_path):
    """Turns of a compressed conversation admit on its root and land on the tip their claim
    recorded; a quiet root with an active tip is a conversation still in use."""
    with closing(new_store(tmp_path / 'state.db')) as db:
        epoch = db.runtime.begin_epoch(instance_id='owner')
        create(db, 'root', source='api_server')
        create(db, 'tip', source='api_server')
        admission = _settled(db, epoch, 'root')
        raw_holder(db)._conn.execute("UPDATE session_admissions SET lineage_json='[\"root\",\"tip\"]' WHERE admission_id=?",
                         (admission,))
        raw_holder(db)._conn.commit()
        _age(db, 'root', time.time() - 8 * DAY)
        append(db, 'tip', 'user', 'still talking')

        auto_prune(db, retention_days=3, vacuum=False)

        assert admission_result(db, admission)['result']['final_response'] == 'reply'


def test_a_filtered_prune_does_not_cap_other_sessions_results(tmp_path):
    """``hermes sessions prune --source cli`` says nothing about an API session's retention."""
    with closing(new_store(tmp_path / 'state.db')) as db:
        epoch = db.runtime.begin_epoch(instance_id='owner')
        create(db, 'api', source='api_server')
        append(db, 'api', 'user', 'hello')
        admission = _settled(db, epoch, 'api')
        _age(db, 'api', time.time() - 4 * DAY)

        prune(db, older_than_days=3, source='cli')

        assert admission_result(db, admission)['result']['final_response'] == 'reply'


def test_the_horizon_follows_retention_between_a_day_and_the_retry_horizon():
    from persistence.authority.vocabulary import RETRY_HORIZON_S
    from persistence.sqlite.housekeeping._retry_caches import result_horizon_s
    assert result_horizon_s(3) == 3 * DAY
    assert result_horizon_s(0) == DAY
    assert result_horizon_s(90) == RETRY_HORIZON_S
