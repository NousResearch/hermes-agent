"""Boot-time reconciliation for fenced sessions.

A planted fence (an ``unknown`` admission left by a dead owner epoch) must
fail closed at gateway start so the session queue proceeds; a turn fenced
in the CURRENT epoch must never be touched; the opt-in strict hold must
preserve the hold-for-manual behavior.
"""
import logging

import pytest

from gateway.session_boot_reconcile import reconcile_unknown_at_boot, strict_unknown_hold
from persistence.core.errors import AuthorityRefusal
from tests.persistence_sqlite.authority._admission_support import (
    admit, begin_epoch, claim, get, recover,
)


def _plant_fence(db):
    """Boot 1: admit two inputs, claim the first. Boot 2 (this process,
    new epoch): recovery fences the claimed turn ``unknown`` with the
    second still queued behind it. Returns (epoch, first, second)."""
    db.create_session('s', source='test')
    first = admit(db, 's', 'one', principal_id='human')
    second = admit(db, 's', 'two', principal_id='human')
    claimed = claim(db, 's')
    assert claimed['admission_id'] == first['admission_id']
    new_epoch = begin_epoch(db, 'boot-2')
    assert recover(db, new_epoch) == 1
    assert get(db, first['admission_id'])['status'] == 'unknown'
    return new_epoch, first, second


def test_planted_fence_self_clears_at_boot(seeded, caplog):
    def scenario(db, _epoch):
        epoch, first, second = _plant_fence(db)
        with caplog.at_level(logging.WARNING, logger='gateway.session_boot_reconcile'):
            reconciled = reconcile_unknown_at_boot(db.store, epoch, strict=False)
        row = get(db, first['admission_id'])
        claimed = claim(db, 's', epoch=epoch)
        again = reconcile_unknown_at_boot(db.store, epoch, strict=False)
        return {
            'reconciled': reconciled, 'row': row, 'claimed': claimed, 'again': again,
            'first': first, 'second': second,
        }

    _path, _store, v = seeded(scenario)
    assert v['reconciled'] == 1
    assert v['row']['status'] == 'terminal' and v['row']['outcome'] == 'interrupted'
    # The log line names both the session and the admission.
    assert any(v['first']['admission_id'] in r.getMessage() and 'failed closed' in r.getMessage()
               for r in caplog.records)
    # The queue proceeds: the follower behind the fence is claimable now.
    assert v['claimed'] is not None and v['claimed']['admission_id'] == v['second']['admission_id']
    # Idempotent: a second boot pass finds nothing to reconcile.
    assert v['again'] == 0


def test_live_turn_is_never_touched(seeded):
    def scenario(db, epoch):
        db.create_session('s', source='test')
        live = admit(db, 's', 'live', principal_id='human')
        claimed = claim(db, 's')
        assert claimed['status'] == 'started' and claimed['owner_epoch'] == epoch
        # A fence raised inside THIS process (owner epoch == current epoch):
        # its execution may still exist here, so boot reconciliation skips it.
        fenced_here = admit(db, 's', 'fenced-here', principal_id='human')
        db._execute_write(lambda conn: conn.execute(
            "UPDATE session_admissions SET status='unknown', owner_epoch=?, generation=99 "
            "WHERE admission_id=?", (epoch, fenced_here['admission_id'])))
        reconciled = reconcile_unknown_at_boot(db.store, epoch, strict=False)
        return {
            'reconciled': reconciled,
            'live': get(db, live['admission_id']),
            'fenced': get(db, fenced_here['admission_id']),
        }

    _path, _store, v = seeded(scenario)
    assert v['reconciled'] == 0
    assert v['live']['status'] == 'started'
    assert v['fenced']['status'] == 'unknown'


def test_strict_hold_preserves_manual_behavior(seeded):
    def scenario(db, _epoch):
        epoch, first, _second = _plant_fence(db)
        reconciled = reconcile_unknown_at_boot(db.store, epoch, strict=True)
        row = get(db, first['admission_id'])
        with pytest.raises(AuthorityRefusal) as exc:
            claim(db, 's', epoch=epoch)
        return {'reconciled': reconciled, 'row': row, 'reason': exc.value.reason}

    _path, _store, v = seeded(scenario)
    assert v['reconciled'] == 0
    assert v['row']['status'] == 'unknown'
    assert 'unknown' in v['reason']


def test_strict_hold_flag_resolution(monkeypatch):
    monkeypatch.setenv('HERMES_GATEWAY_STRICT_UNKNOWN_HOLD', '1')
    assert strict_unknown_hold() is True
    monkeypatch.setenv('HERMES_GATEWAY_STRICT_UNKNOWN_HOLD', '0')
    assert strict_unknown_hold() is False
    monkeypatch.delenv('HERMES_GATEWAY_STRICT_UNKNOWN_HOLD')
