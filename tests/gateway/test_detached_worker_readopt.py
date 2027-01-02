"""SQLite transfers both owners or neither, with an actual disposable worker identity."""

import sqlite3
import subprocess
import sys
from contextlib import closing
from types import SimpleNamespace

import psutil
import pytest

from gateway import session_detached_workers as detached
from gateway.session_authority import admission_row
from gateway.session_managed_worker import _automation_kind
from gateway.session_queue_batch import compile_claim
from hermes_cli.process_identity import worker_birth
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def store(tmp_path):
    handle = open_persistence(profile_scope(home=tmp_path))
    try:
        yield handle
    finally:
        handle.close()


@pytest.fixture
def reserved(store):
    seed_session(store, 's', 'gui')
    epoch = store.runtime.begin_epoch(instance_id='old')
    admitted, _ = store.admissions.admit(epoch=epoch, principal_id='fixture', session_id='s',
                                         request_id='first', payload={'text': 'fixture'})
    claimed = store.admissions.claim(epoch=epoch, session_id='s')
    assert claimed.admission_id == admitted.admission_id
    with subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.buffer.read()'],
                          stdin=subprocess.PIPE) as child:
        try:
            yield store, epoch, claimed, child
        finally:
            child.stdin.close()
            child.wait(timeout=5)


@pytest.fixture
def live_worker():
    with subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.buffer.read()'],
                          stdin=subprocess.PIPE) as child:
        yield child


def _reserve(store, old, claimed, child, *, birth_offset=0):
    return store.worker_executions.reserve_for_admission(
        epoch=old, admission_id=claimed.admission_id, principal_id='fixture', profile_id='fixture',
        pid=child.pid, birth=worker_birth(psutil.Process(child.pid)) + birth_offset,
        secret='unused-by-this-fixture', owner=None, detach_socket='/fixture/worker.sock',
    )


def _worker_epoch(home, execution_id):
    with closing(sqlite3.connect(home / 'state.db')) as connection:
        return connection.execute('SELECT owner_epoch FROM worker_executions WHERE execution_id=?',
                                  (execution_id,)).fetchone()[0]


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('identity', ['live', 'exited', 'reused-pid', 'earlier-boot'])
def test_recover_spares_only_a_live_matching_process(reserved, identity, tmp_path, monkeypatch):
    store, old, claimed, child = reserved
    scope = _reserve(store, old, claimed, child, birth_offset=(100 if identity == 'reused-pid' else 0))
    if identity == 'exited':
        child.stdin.close()
        child.wait(timeout=5)
    if identity == 'earlier-boot':
        # Linux births are boot-relative ticks: after a reboot a reused pid can carry the same one.
        monkeypatch.setattr('hermes_cli.process_identity._live_boot_id', lambda: 'a-later-boot')
    new = store.runtime.begin_epoch(instance_id='new')
    store.admissions.recover(epoch=new)
    store.admissions.recover(epoch=new)  # a repeat must not undo an already transferred row
    row = store.admissions.get(admission_id=claimed.admission_id)
    records = store.worker_executions.detached_reservations(epoch=new)
    worker_epoch = _worker_epoch(tmp_path, scope.execution_id)
    if identity == 'live':
        assert (row.status, row.owner_epoch) == ('started', new)
        assert worker_epoch == new
        assert len(records) == 1
        assert records[0]['execution_id'] == scope.execution_id
    else:
        assert row.status == 'unknown'
        assert worker_epoch == old
        assert records == ()


@pytest.mark.platforms('linux')
def test_recover_rolls_back_worker_update_if_admission_cannot_move(reserved, tmp_path):
    store, old, claimed, child = reserved
    scope = _reserve(store, old, claimed, child)
    new = store.runtime.begin_epoch(instance_id='new')
    # Simulate an UPDATE which affects zero admission rows, after the worker UPDATE succeeded.
    with closing(sqlite3.connect(tmp_path / 'state.db')) as connection:
        connection.execute('''CREATE TRIGGER reject_transfer BEFORE UPDATE OF owner_epoch ON session_admissions
                              BEGIN SELECT RAISE(IGNORE); END''')
    with pytest.raises(AuthorityRefusal, match='stale_generation'):
        store.admissions.recover(epoch=new)
    row = store.admissions.get(admission_id=claimed.admission_id)
    assert (row.status, row.owner_epoch, _worker_epoch(tmp_path, scope.execution_id)) == ('started', old, old)
    with closing(sqlite3.connect(tmp_path / 'state.db')) as connection:
        connection.execute('DROP TRIGGER reject_transfer')
    store.admissions.recover(epoch=new)
    assert store.admissions.get(admission_id=claimed.admission_id).owner_epoch == new
    assert _worker_epoch(tmp_path, scope.execution_id) == new


@pytest.mark.platforms('linux')
def test_inconclusive_inspection_persists_hold_across_restarts(reserved, tmp_path, monkeypatch):
    store, old, claimed, child = reserved
    scope = _reserve(store, old, claimed, child)
    real_process = psutil.Process

    def denied_process(pid=None):
        if pid == child.pid:
            raise psutil.AccessDenied(pid)
        return real_process(pid)

    new1 = store.runtime.begin_epoch(instance_id='new-1')
    monkeypatch.setattr(psutil, 'Process', denied_process)
    store.admissions.recover(epoch=new1)
    holds1 = store.worker_executions.detached_holds(epoch=new1)
    assert len(holds1) == 1 and holds1[0]['execution_id'] == scope.execution_id
    assert store.worker_executions.detached_reservations(epoch=new1) == ()
    assert _worker_epoch(tmp_path, scope.execution_id) == old
    with pytest.raises(AuthorityRefusal, match='unknown_execution'):
        store.admissions.resolve_unknown(epoch=new1, admission_id=claimed.admission_id, generation=claimed.generation)

    new2 = store.runtime.begin_epoch(instance_id='new-2')
    store.admissions.recover(epoch=new2)
    holds2 = store.worker_executions.detached_holds(epoch=new2)
    assert holds2 == holds1  # Original detection timestamp and deadline preserved across restart.

    # When inspection succeeds again while the worker is still live, recheck promotes back to active reservation.
    monkeypatch.setattr(psutil, 'Process', real_process)
    verdict = store.worker_executions.recheck_detached_hold(epoch=new2, execution_id=scope.execution_id)
    assert verdict.status == 'alive' and verdict.reservation is not None
    assert store.worker_executions.detached_holds(epoch=new2) == ()
    assert store.admissions.get(admission_id=claimed.admission_id).owner_epoch == new2
    assert _worker_epoch(tmp_path, scope.execution_id) == new2


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('inspection', ['readable', 'held-then-readable'])
def test_a_grouped_execution_moves_to_the_new_owner_with_its_worker(store, tmp_path, monkeypatch, inspection):
    """A grouped claim runs its head and sibling on one worker at one generation: both move to the new
    epoch with it, at boot and when a held worker is verified later, so no sibling is left ``unknown``."""
    seed_session(store, 's', 'gui')
    old = store.runtime.begin_epoch(instance_id='old')
    head, _ = store.admissions.admit(epoch=old, principal_id='fixture', session_id='s',
                                     request_id='first', payload={'text': 'first'})
    sibling, _ = store.admissions.admit(epoch=old, principal_id='fixture', session_id='s',
                                        request_id='second', payload={'text': 'second'})
    claimed = store.admissions.claim(epoch=old, session_id='s', head=head.admission_id, batch=(sibling.admission_id,))
    with subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.buffer.read()'],
                          stdin=subprocess.PIPE) as child:
        try:
            scope = _reserve(store, old, claimed, child)
            new = store.runtime.begin_epoch(instance_id='new')
            if inspection == 'readable':
                store.admissions.recover(epoch=new)
            else:
                real_process = psutil.Process

                def denied_process(pid=None):
                    if pid == child.pid:
                        raise psutil.AccessDenied(pid)
                    return real_process(pid)

                monkeypatch.setattr(psutil, 'Process', denied_process)
                store.admissions.recover(epoch=new)
                assert [store.admissions.get(admission_id=a).status
                        for a in (head.admission_id, sibling.admission_id)] == ['unknown', 'unknown']
                monkeypatch.setattr(psutil, 'Process', real_process)
                verdict = store.worker_executions.recheck_detached_hold(epoch=new, execution_id=scope.execution_id)
                assert verdict.status == 'alive'
            rows = [store.admissions.get(admission_id=a) for a in (head.admission_id, sibling.admission_id)]
            assert [(row.status, row.owner_epoch, row.generation) for row in rows] == [
                ('started', new, claimed.generation)] * 2
        finally:
            child.stdin.close()
            child.wait(timeout=5)


@pytest.mark.platforms('linux')
def test_boot_recovery_leaves_a_held_turn_alone_and_gives_no_discard_advice(reserved, monkeypatch, caplog):
    """Discard is refused while the held worker may still run, so boot recovery neither tries to
    settle that turn nor tells the user to /discard it."""
    import logging

    from gateway.session_unattended_unknown import settle_recovered_unattended
    store, old, claimed, child = reserved
    _reserve(store, old, claimed, child)
    real_process = psutil.Process

    def denied_process(pid=None):
        if pid == child.pid:
            raise psutil.AccessDenied(pid)
        return real_process(pid)

    new = store.runtime.begin_epoch(instance_id='new')
    monkeypatch.setattr(psutil, 'Process', denied_process)
    store.admissions.recover(epoch=new)
    with caplog.at_level(logging.WARNING, logger='gateway.session_unattended_unknown'):
        assert settle_recovered_unattended(store, new) == 0
    assert '/discard' not in caplog.text and claimed.admission_id not in caplog.text
    assert store.admissions.get(admission_id=claimed.admission_id).status == 'unknown'


def _denied_for(child):
    real_process = psutil.Process

    def denied_process(pid=None):
        if pid == child.pid:
            raise psutil.AccessDenied(pid)
        return real_process(pid)
    return denied_process


@pytest.mark.platforms('linux')
def test_a_loss_the_owner_cannot_inspect_holds_the_live_worker(reserved, monkeypatch):
    """Startup verified the worker, reattaching it then failed and its pid became uninspectable:
    the loss must hold the turn, as boot recovery would, not let it be discarded while it may run."""
    store, epoch, claimed, child = reserved
    scope = _reserve(store, epoch, claimed, child)
    with monkeypatch.context() as inspection:
        inspection.setattr(psutil, 'Process', _denied_for(child))
        store.worker_executions.lose_reservation(epoch=epoch, admission_id=claimed.admission_id,
                                                 execution_id=scope.execution_id, generation=scope.generation)
        (hold,) = store.worker_executions.detached_holds(epoch=epoch)
        assert hold['execution_id'] == scope.execution_id
        with pytest.raises(AuthorityRefusal, match='unknown_execution'):
            store.admissions.resolve_unknown(epoch=epoch, admission_id=claimed.admission_id,
                                             generation=claimed.generation)
    new = store.runtime.begin_epoch(instance_id='new')
    store.admissions.recover(epoch=new)
    (record,) = store.worker_executions.detached_reservations(epoch=new)
    assert record['execution_id'] == scope.execution_id
    assert store.admissions.get(admission_id=claimed.admission_id).status == 'started'


@pytest.mark.platforms('linux')
def test_a_loss_with_a_readable_worker_still_settles_unheld(reserved):
    store, epoch, claimed, child = reserved
    scope = _reserve(store, epoch, claimed, child)
    store.worker_executions.lose_reservation(epoch=epoch, admission_id=claimed.admission_id,
                                             execution_id=scope.execution_id, generation=scope.generation)
    assert store.worker_executions.detached_holds(epoch=epoch) == ()
    assert store.worker_executions.detached_reservations(epoch=epoch) == ()
    assert store.admissions.get(admission_id=claimed.admission_id).status == 'unknown'


@pytest.mark.platforms('linux')
def test_a_loss_with_no_worker_handle_holds_a_live_worker_until_it_exits(reserved):
    """A failed reattach left the owner no handle, so its kill was best-effort (inspection may have
    failed just then): a worker that inspection now reads as alive is held, not lost, and the turn
    becomes discardable only once that worker has exited."""
    store, epoch, claimed, child = reserved
    scope = _reserve(store, epoch, claimed, child)
    store.worker_executions.lose_reservation(epoch=epoch, admission_id=claimed.admission_id,
                                             execution_id=scope.execution_id, generation=scope.generation,
                                             require_exit=True)
    (hold,) = store.worker_executions.detached_holds(epoch=epoch)
    assert hold['execution_id'] == scope.execution_id
    with pytest.raises(AuthorityRefusal, match='unknown_execution'):
        store.admissions.resolve_unknown(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation)
    child.stdin.close()
    child.wait(timeout=5)
    assert store.worker_executions.recheck_detached_hold(epoch=epoch, execution_id=scope.execution_id).status == 'dead'
    assert store.worker_executions.detached_holds(epoch=epoch) == ()
    store.admissions.resolve_unknown(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation)


@pytest.mark.platforms('linux')
def test_a_loss_with_no_worker_handle_and_an_exited_worker_settles_unheld(reserved):
    store, epoch, claimed, child = reserved
    scope = _reserve(store, epoch, claimed, child)
    child.stdin.close()
    child.wait(timeout=5)
    store.worker_executions.lose_reservation(epoch=epoch, admission_id=claimed.admission_id,
                                             execution_id=scope.execution_id, generation=scope.generation,
                                             require_exit=True)
    assert store.worker_executions.detached_holds(epoch=epoch) == ()
    store.admissions.resolve_unknown(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation)


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('unreadable', ['at-reservation', 'at-recovery', 'both', 'both-exited'])
def test_an_unreadable_boot_id_holds_a_matching_worker(reserved, monkeypatch, unreadable):
    """An unreadable boot ID proves neither a reboot nor the same boot: a matching live worker is held
    (Discard refused) rather than treated as gone or as verified, and an exited one is still released."""
    store, old, claimed, child = reserved
    with monkeypatch.context() as boot:
        if unreadable != 'at-recovery':
            boot.setattr('hermes_cli.process_identity._live_boot_id', lambda: None)
        _reserve(store, old, claimed, child)
    if unreadable != 'at-reservation':
        monkeypatch.setattr('hermes_cli.process_identity._live_boot_id', lambda: None)
    if unreadable == 'both-exited':
        child.stdin.close()
        child.wait(timeout=5)
    new = store.runtime.begin_epoch(instance_id='new')
    store.admissions.recover(epoch=new)
    assert store.worker_executions.detached_reservations(epoch=new) == ()
    holds = store.worker_executions.detached_holds(epoch=new)
    if unreadable == 'both-exited':
        assert holds == ()
        store.admissions.resolve_unknown(epoch=new, admission_id=claimed.admission_id, generation=claimed.generation)
    else:
        assert len(holds) == 1
        with pytest.raises(AuthorityRefusal, match='unknown_execution'):
            store.admissions.resolve_unknown(epoch=new, admission_id=claimed.admission_id,
                                             generation=claimed.generation)


def _grouped_claim(store, old, *payloads):
    admitted = [store.admissions.admit(epoch=old, principal_id='fixture', session_id='s', request_id=f'r{i}',
                                       payload=payload)[0] for i, payload in enumerate(payloads)]
    claimed = store.admissions.claim(epoch=old, session_id='s', head=admitted[0].admission_id,
                                     batch=tuple(a.admission_id for a in admitted[1:]))
    return admitted, claimed


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('by', ['head', 'sibling'])
def test_a_held_group_is_not_discarded_by_any_members_id(store, monkeypatch, by):
    """The hold is keyed on the group's head; Discard of the sibling resolves the same execution."""
    seed_session(store, 's', 'gui')
    old = store.runtime.begin_epoch(instance_id='old')
    admitted, claimed = _grouped_claim(store, old, {'text': 'first'}, {'text': 'second'})
    with subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.buffer.read()'],
                          stdin=subprocess.PIPE) as child:
        try:
            _reserve(store, old, claimed, child)
            new = store.runtime.begin_epoch(instance_id='new')
            monkeypatch.setattr(psutil, 'Process', _denied_for(child))
            store.admissions.recover(epoch=new)
            target = admitted[0 if by == 'head' else 1].admission_id
            with pytest.raises(AuthorityRefusal, match='unknown_execution'):
                store.admissions.resolve_unknown(epoch=new, admission_id=target, generation=claimed.generation)
            assert [store.admissions.get(admission_id=a.admission_id).status for a in admitted] == ['unknown'] * 2
        finally:
            child.stdin.close()
            child.wait(timeout=5)


NOTE = {'text': 'NOTE', 'local_automation_v1': {'identity': 'proc-1', 'owner': 's',
                                                'display_kind': 'internal_notification'}}


@pytest.mark.platforms('linux')
@pytest.mark.asyncio
@pytest.mark.parametrize('recovery', ['boot', 'held-then-verified'])
async def test_a_resumed_group_is_the_turn_its_drain_claimed(store, monkeypatch, live_worker, recovery):
    """A notification and a person's prompt claimed as one turn resume as that mixed turn (its reply
    is not settled as an automation's, every member is settled and cleaned up), and a message queued
    behind the group stays out of it."""
    seed_session(store, 's', 'gui')
    old = store.runtime.begin_epoch(instance_id='old')
    admitted, claimed = _grouped_claim(store, old, NOTE, {'text': 'HUMAN'})
    later, _ = store.admissions.admit(epoch=old, principal_id='fixture', session_id='s', request_id='later',
                                      payload={'text': 'LATER'})
    rows = [admission_row(store.admissions.get(admission_id=a.admission_id)) for a in admitted]
    claimed_turn = compile_claim(rows[0], rows)
    _reserve(store, old, claimed, live_worker)
    new = store.runtime.begin_epoch(instance_id='new')
    authority = SimpleNamespace(persistence=store, epoch=new, retiring=False, sessions={},
                                runner=SimpleNamespace(_draining=False), detached_hold_slots={},
                                _detached_hold_checks={}, detached_resume_slots={})
    if recovery == 'boot':
        store.admissions.recover(epoch=new)
        slots = detached.read_resume_slots(authority)
    else:
        with monkeypatch.context() as inspection:
            inspection.setattr(psutil, 'Process', _denied_for(live_worker))
            store.admissions.recover(epoch=new)
        (hold,) = store.worker_executions.detached_holds(epoch=new)
        await detached._run_unverified_check_loop(authority, hold)
        slots = authority.detached_resume_slots
    ((row, _record),) = slots.values()
    assert _automation_kind(row) is None
    assert row['payload'] == claimed_turn['payload'] and row['submission_ids'] == ['r1']
    assert [member['admission_id'] for member in row['batch_rows']] == [admitted[1].admission_id]
    assert later.admission_id not in {member['admission_id'] for member in row['batch_rows']}
