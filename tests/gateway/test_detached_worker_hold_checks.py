"""The owner's re-checks of a detached worker it could not verify at boot (``gateway.detached_workers``)."""

import asyncio
import json
import logging
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import psutil
import pytest

from gateway import session_detached_workers as detached, session_managed_worker as managed
from gateway import session_worker_reservation as reservation
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from gateway.session_authority import LiveSession, SessionAuthority, initialize_session_authority
from gateway.session_contract import SessionRef, Submission
from gateway.session_controls import AuthorityConnection
from hermes_cli.process_identity import worker_birth
from persistence.core.errors import AuthorityRefusal
from persistence.workers.executions import DetachedHoldVerdict
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.waiting import async_wait_until


def _authority(persistence, holds):
    return SimpleNamespace(retiring=False, runner=SimpleNamespace(_draining=False), epoch=2, persistence=persistence,
                           detached_hold_slots=holds, _detached_hold_checks={}, detached_resume_slots={})


def _hold(*, deadline_in):
    now = time.time()
    return {'execution_id': 'admission-worker:a', 'admission_id': 'a', 'target_session_id': 'held-session',
            'pid': 4242, 'first_detected_at': now, 'check_deadline_at': now + deadline_in}


@pytest.mark.asyncio
async def test_a_hold_check_that_crashes_is_logged(caplog):
    def recheck(**_):
        raise RuntimeError('store went away')

    hold = _hold(deadline_in=30)
    authority = _authority(SimpleNamespace(worker_executions=SimpleNamespace(recheck_detached_hold=recheck)),
                           {hold['execution_id']: hold})
    with caplog.at_level(logging.ERROR, logger=detached.__name__):
        detached.schedule_unverified_checks(authority)
        task = authority._detached_hold_checks[hold['execution_id']]
        with pytest.raises(RuntimeError, match='store went away'):
            await task
        await asyncio.sleep(0)
    assert 'hold check died' in caplog.text and 'store went away' in caplog.text


@pytest.mark.asyncio
async def test_a_worker_found_gone_wakes_the_held_session():
    """Once the re-check proves the worker gone the hold is released: the session's paused drain must
    run again, or the lost turn and everything queued behind it stay paused until the next restart."""
    hold = _hold(deadline_in=30)
    woken = []
    authority = _authority(SimpleNamespace(worker_executions=SimpleNamespace(
        recheck_detached_hold=lambda **_: DetachedHoldVerdict(status='dead'))), {})
    authority.wake_after_worker = woken.append
    authority.sessions = {}
    await detached._run_unverified_check_loop(authority, hold)
    assert woken == ['held-session']


class _Peer:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)
        return True


@pytest.fixture
def held_worker():
    with subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.buffer.read()'],
                          stdin=subprocess.PIPE) as child:
        yield child


@pytest.mark.platforms('linux')
def test_attach_during_promotion_never_presents_an_unprotected_lost_turn(tmp_path, monkeypatch, held_worker):
    store = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(store, 's', 'test')
        first = store.runtime.begin_epoch(instance_id='first')
        head, _ = store.admissions.admit(epoch=first, principal_id='human', session_id='s',
                                         request_id='one', payload={'text': 'one'})
        store.admissions.claim(epoch=first, session_id='s', head=head.admission_id)
        store.worker_executions.reserve_for_admission(
            epoch=first, admission_id=head.admission_id, principal_id='human', profile_id='p',
            pid=held_worker.pid, birth=worker_birth(psutil.Process(held_worker.pid)), secret='unused-by-this-test',
            owner=None, detach_socket='/fixture/worker.sock')
        epoch = store.runtime.begin_epoch(instance_id='second')
        with monkeypatch.context() as inspection:
            inspection.setattr('hermes_cli.process_identity._live_boot_id', lambda: None)
            store.admissions.recover(epoch=epoch)
        workers = store.worker_executions
        read = workers.detached_holds
        (hold,) = read(epoch=epoch)

        def promote_before_read(*, epoch):
            verdict = workers.recheck_detached_hold(epoch=epoch, execution_id=hold['execution_id'])
            assert verdict.status == 'alive'
            return read(epoch=epoch)

        monkeypatch.setattr(workers, 'detached_holds', promote_before_read)
        owner = SessionAuthority(SimpleNamespace(_draining=False), profile_id='p', instance_id='second',
                                 epoch=epoch, persistence=store)
        live = owner.sessions['s'] = LiveSession(None, 'route')
        _, (receipt,), *_ = owner._read_attach(SessionRef('p', 's'), live, False, None)
        assert receipt.status == 'started'
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.platforms('linux')
async def test_viewer_rechecks_one_held_batch_without_discarding_it(tmp_path, monkeypatch, held_worker):
    store = open_persistence(profile_scope(home=tmp_path))
    viewer = None
    try:
        seed_session(store, 's', 'test')
        first = store.runtime.begin_epoch(instance_id='first')
        head, sibling = [store.admissions.admit(epoch=first, principal_id='human', session_id='s',
                                                request_id=r, payload={'text': r})[0] for r in ('one', 'two')]
        claim = store.admissions.claim(epoch=first, session_id='s', head=head.admission_id,
                                       batch=(sibling.admission_id,))
        with monkeypatch.context() as inspection:
            inspection.setattr('hermes_cli.process_identity._live_boot_id', lambda: None)
            store.worker_executions.reserve_for_admission(
                epoch=first, admission_id=head.admission_id, principal_id='human', profile_id='p',
                pid=held_worker.pid, birth=worker_birth(psutil.Process(held_worker.pid)), secret='unused-by-this-test',
                owner=None, detach_socket='/fixture/worker.sock')
        epoch = store.runtime.begin_epoch(instance_id='second')
        with monkeypatch.context() as clock:
            clock.setattr('persistence.sqlite.workers._runtime_workers.time', SimpleNamespace(time=lambda: time.time() - 60))
            store.admissions.recover(epoch=epoch)
        (hold,) = store.worker_executions.detached_holds(epoch=epoch)
        owner = SessionAuthority(SimpleNamespace(_draining=False), profile_id='p', instance_id='second',
                                 epoch=epoch, persistence=store)
        owner.sessions['s'] = LiveSession(None, 'route')
        peer = _Peer()
        viewer = AuthorityConnection(owner, peer, {'user_id': 'human'})

        async def call(method, **params):
            return await viewer.dispatch({'id': 1, 'method': method, 'params': {'session_id': 's', **params}})

        pending = (await call('session.resume'))['result']['pending']
        assert len(pending) == 2
        for row in pending:
            assert row['detached_hold'].keys() == {'first_detected_at', 'check_deadline_at', 'remaining_s'}
            assert row['detached_hold']['check_deadline_at'] == hold['check_deadline_at']
            assert row['detached_hold']['remaining_s'] == 0
        params = dict(admission_id=sibling.admission_id, execution_generation=claim.generation)
        method = 'prompt.recheck_detached_hold'
        stale = await call(method, admission_id=head.admission_id, execution_generation=claim.generation + 1)
        assert stale['error']['data']['reason'] == 'stale_generation'
        assert (await call(method, **params))['result'] == {'status': 'unverified'}
        refusal = (await call('prompt.resolve_unknown', **params))['error']['data']
        assert refusal['reason'] == 'unknown_execution', refusal
        assert store.worker_executions.detached_holds(epoch=epoch) == (hold,)
        held_worker.stdin.close()
        await asyncio.to_thread(held_worker.wait, 5)
        peer.frames.clear()
        assert (await call(method, **params))['result'] == {'status': 'dead'}
        # The fanout writer can deliver the pending snapshot after the recheck RPC returns.
        snapshots = await async_wait_until(
            lambda: [f['params']['payload']['pending'] for f in peer.frames if f['params']['type'] == 'session.info'],
            what='session.info after the detached hold was released',
        )
        released = snapshots[-1]
        assert len(released) == 2 and all(not row.get('detached_hold') for row in released)
        assert (await call('prompt.resolve_unknown', **params))['result']['status'] == 'terminal'
    finally:
        if viewer:
            await viewer.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.platforms('linux')
async def test_a_worker_found_gone_while_the_drain_holds_its_refusal_still_advances_the_queue(
        tmp_path, monkeypatch, held_worker):
    """The drain can be refused by the hold (settling the lost automation turn) and still be running
    when the re-check releases that hold: that wake lands on the running drain, which pauses without
    reading it. The lost turn must still settle and the message queued behind it run, without another
    input or a restart."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    executed = []

    async def answer(event):
        from gateway.session_results import execution_result
        executed.append(event.text)
        execution_result.get()['result'] = {'final_response': 'ACK', 'completed': True, 'messages': []}
        return 'ACK'

    runner = SimpleNamespace(_session_db=store.persistence, session_store=store, _draining=False,
                             _handle_message=answer, _adapter_for_source=lambda source: None)
    db = store.persistence
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='held')
    seed_session(db, 's', 'telegram')
    principal = 'automation:agent:main:telegram:dm:held'
    child = held_worker
    try:
        first = await initialize_session_authority(runner, profile_id='p', instance_id='owner-1')
        head, _ = db.admissions.admit(epoch=first.epoch, principal_id=principal, session_id='s', request_id='c-1',
                                      payload={'text': 'HEAD', 'local_automation_v1': {'identity': 'proc-1', 'owner': 's'}})
        first.sessions['s'] = LiveSession(source, 's')
        first._schedule = lambda ref: None
        actor = AuthorityConnection(first, _Peer(), {'user_id': 'human'}).actor
        follower = await first.submit(actor, Submission('follower', SessionRef('p', 's'), {'text': 'FOLLOWER'}, 'queue'))
        assert db.admissions.claim(epoch=first.epoch, session_id='s').admission_id == head.admission_id
        db.worker_executions.reserve_for_admission(
            epoch=first.epoch, admission_id=head.admission_id, principal_id=principal, profile_id='p',
            pid=child.pid, birth=worker_birth(psutil.Process(child.pid)), secret='unused-by-this-test', owner=None,
            detach_socket='/fixture/worker.sock')
        real_process = psutil.Process

        def denied_process(pid=None):
            if pid == child.pid:
                raise psutil.AccessDenied(pid)
            return real_process(pid)

        with monkeypatch.context() as inspection:
            inspection.setattr(psutil, 'Process', denied_process)
            owner = await initialize_session_authority(runner, profile_id='p', instance_id='owner-2')
        (hold,) = db.worker_executions.detached_holds(epoch=owner.epoch)
        owner.sessions['s'] = LiveSession(source, 's')
        resolve, refused, release = owner.resolve_unknown_as_owner, asyncio.Event(), asyncio.Event()

        async def refusal_held_until_released(*args, **kwargs):
            try:
                return await resolve(*args, **kwargs)
            except AuthorityRefusal:
                if not refused.is_set():
                    refused.set()
                    await release.wait()
                raise

        monkeypatch.setattr(owner, 'resolve_unknown_as_owner', refusal_held_until_released)
        owner._schedule(SessionRef('p', 's'))
        await asyncio.wait_for(refused.wait(), 5)
        child.stdin.close()
        await asyncio.to_thread(child.wait, 5)
        await detached._run_unverified_check_loop(owner, hold)
        release.set()
        await async_wait_until(
            lambda: db.admissions.get(admission_id=follower.admission_id).status == 'terminal',
            what='the follower to run after the released hold')
        assert executed == ['FOLLOWER']
        assert db.admissions.get(admission_id=head.admission_id).outcome == 'interrupted'
    finally:
        store.close_all_db_handles()


def test_a_hold_past_its_check_window_names_the_session_and_the_remedy(caplog):
    """A hold carried over from an earlier restart is not re-checked again in this run: the log must
    say which session waits and what releases it, since /discard is refused for it."""
    hold = _hold(deadline_in=-1)
    authority = _authority(None, {hold['execution_id']: hold})
    with caplog.at_level(logging.WARNING, logger=detached.__name__):
        detached.schedule_unverified_checks(authority)
    assert not authority._detached_hold_checks and not authority.detached_hold_slots
    assert 'held-session' in caplog.text and 'pid 4242' in caplog.text and 'restart the gateway' in caplog.text
    # The pid may now be another program's: the remedy is a recheck, never ending that process.
    assert 'Do not stop an unverified process' in caplog.text and 'end it' not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize('retire_during', ['recheck_alive', 'recheck_dead', 'admission_read'])
async def test_a_recheck_that_returns_to_a_retiring_owner_starts_nothing(monkeypatch, retire_during):
    """Retirement does not wait for a hold check. A recheck (or its admission read) still off the
    loop when the profile begins retiring must neither resume the worker nor wake the session there:
    the profile's ownership is being released, and what the check wrote stays for the next owner."""
    hold = _hold(deadline_in=30)
    woken, started = [], []

    def recheck(**_):
        if retire_during != 'admission_read':
            authority.retiring = True
        if retire_during == 'recheck_dead':
            return DetachedHoldVerdict(status='dead')
        return DetachedHoldVerdict(status='alive', reservation={'admission_id': 'a', 'generation': 3})

    def admission(**_):
        if retire_during == 'admission_read':
            authority.retiring = True
        return SimpleNamespace(status='started', owner_epoch=2, generation=3)

    authority = _authority(SimpleNamespace(worker_executions=SimpleNamespace(recheck_detached_hold=recheck),
                                           admissions=SimpleNamespace(get=admission)), {})
    authority.wake_after_worker = woken.append
    monkeypatch.setattr('gateway.session_authority.admission_row', lambda _row: {'target_session_id': 'held-session'})
    monkeypatch.setattr(detached, 'start_reserved_resume_slots', started.append)
    await detached._run_unverified_check_loop(authority, hold)
    assert woken == [] and started == [] and authority.detached_resume_slots == {}


@pytest.mark.asyncio
@pytest.mark.platforms('linux')
async def test_a_lost_worker_the_owner_cannot_inspect_is_held_and_rechecked(tmp_path, monkeypatch, held_worker):
    """A reattach that fails after startup, for a worker whose pid then cannot be inspected, settles
    through the hold: Discard is refused and the hold's re-checks start, which reattach the worker
    once it can be verified alive again."""
    store = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(store, 's', 'gui')
        epoch = store.runtime.begin_epoch(instance_id='owner')
        store.admissions.admit(epoch=epoch, principal_id='fixture', session_id='s', request_id='r',
                               payload={'text': 'turn'})
        claimed = store.admissions.claim(epoch=epoch, session_id='s')
        scope = store.worker_executions.reserve_for_admission(
            epoch=epoch, admission_id=claimed.admission_id, principal_id='fixture', profile_id='p',
            pid=held_worker.pid, birth=worker_birth(psutil.Process(held_worker.pid)), secret='unused-by-this-test',
            owner=None, detach_socket='/fixture/worker.sock')
        authority = _authority(store, {})
        authority.epoch, authority.sessions = epoch, {}
        real_process = psutil.Process

        def denied_process(pid=None):
            if pid == held_worker.pid:
                raise psutil.AccessDenied(pid)
            return real_process(pid)

        with monkeypatch.context() as inspection:
            inspection.setattr(psutil, 'Process', denied_process)
            await managed._settle_lost(authority, {'admission_id': claimed.admission_id}, {
                'epoch': epoch, 'execution_id': scope.execution_id, 'generation': scope.generation}, None)
            with pytest.raises(AuthorityRefusal, match='unknown_execution'):
                store.admissions.resolve_unknown(epoch=epoch, admission_id=claimed.admission_id,
                                                 generation=claimed.generation)
        check = authority._detached_hold_checks[scope.execution_id]
        await asyncio.wait_for(check, 10)
        assert 's' in authority.detached_resume_slots
        assert store.admissions.get(admission_id=claimed.admission_id).status == 'started'
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.platforms('linux')
@pytest.mark.parametrize('stop', ['matching', 'none', 'stale'])
async def test_a_stop_accepted_before_the_hold_reaches_the_same_generation_s_reattach(
        tmp_path, monkeypatch, held_worker, stop):
    """A Stop the user had accepted while the reattach failed is cleared by the failing drain. When
    the hold's re-check reattaches that same generation the Stop must be latched again for the
    adoption path to send; no Stop, or one for another generation, latches nothing."""
    store = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(store, 's', 'gui')
        epoch = store.runtime.begin_epoch(instance_id='owner')
        store.admissions.admit(epoch=epoch, principal_id='fixture', session_id='s', request_id='r',
                               payload={'text': 'turn'})
        claimed = store.admissions.claim(epoch=epoch, session_id='s')
        scope = store.worker_executions.reserve_for_admission(
            epoch=epoch, admission_id=claimed.admission_id, principal_id='fixture', profile_id='p',
            pid=held_worker.pid, birth=worker_birth(psutil.Process(held_worker.pid)), secret='unused-by-this-test',
            owner=None, detach_socket='/fixture/worker.sock')
        authority = _authority(store, {})
        authority.epoch, authority.sessions = epoch, {}
        authority.pending_stops = {} if stop == 'none' else {
            's': claimed.generation - (stop == 'stale')}
        real_process = psutil.Process

        def denied_process(pid=None):
            if pid == held_worker.pid:
                raise psutil.AccessDenied(pid)
            return real_process(pid)

        with monkeypatch.context() as inspection:
            inspection.setattr(psutil, 'Process', denied_process)
            await managed._settle_lost(authority, {'admission_id': claimed.admission_id, 'target_session_id': 's'}, {
                'epoch': epoch, 'execution_id': scope.execution_id, 'generation': scope.generation,
                'require_exit': True}, None)
            await asyncio.sleep(0)
            authority.pending_stops.pop('s', None)  # the ManagedExecutionUnknown cleanup
        await asyncio.wait_for(authority._detached_hold_checks[scope.execution_id], 10)
        row, record = authority.detached_resume_slots.pop('s')
        latched = []

        async def run_claimed(ref, live, row, resume):
            latched.append(authority.pending_stops.get(ref.session_id))
            return False

        authority._stamp_claim, authority._run_claimed = (lambda *args: None), run_claimed
        await detached._resume(authority, SessionRef('p', 's'), None, row, record)
        assert latched == [claimed.generation if stop == 'matching' else None]
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.platforms('linux')
@pytest.mark.parametrize('stop', ['matching', 'none', 'stale', 'legacy_row'])
async def test_a_stop_accepted_before_the_hold_survives_a_restart_before_the_reattach(
        tmp_path, monkeypatch, held_worker, stop):
    """The Stop latch lives in the owner's memory. When the gateway restarts while the turn is held,
    the next owner promotes the hold and resumes the same generation: the Stop the user had accepted
    must be latched again from the durable hold. No Stop, a Stop for another generation, or a hold
    row an earlier release wrote (no ``stop_generation``) latches nothing and still loads."""
    store = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(store, 's', 'gui')
        epoch = store.runtime.begin_epoch(instance_id='owner')
        store.admissions.admit(epoch=epoch, principal_id='fixture', session_id='s', request_id='r',
                               payload={'text': 'turn'})
        claimed = store.admissions.claim(epoch=epoch, session_id='s')
        scope = store.worker_executions.reserve_for_admission(
            epoch=epoch, admission_id=claimed.admission_id, principal_id='fixture', profile_id='p',
            pid=held_worker.pid, birth=worker_birth(psutil.Process(held_worker.pid)), secret='unused-by-this-test',
            owner=None, detach_socket='/fixture/worker.sock')
        authority = _authority(store, {})
        authority.epoch, authority.sessions, authority.retiring = epoch, {}, True  # no in-process re-check
        authority.pending_stops = {} if stop == 'none' else {'s': claimed.generation - (stop == 'stale')}
        real_process = psutil.Process

        def denied_process(pid=None):
            if pid == held_worker.pid:
                raise psutil.AccessDenied(pid)
            return real_process(pid)

        with monkeypatch.context() as inspection:
            inspection.setattr(psutil, 'Process', denied_process)
            await managed._settle_lost(authority, {'admission_id': claimed.admission_id, 'target_session_id': 's'}, {
                'epoch': epoch, 'execution_id': scope.execution_id, 'generation': scope.generation,
                'require_exit': True}, None)
            (hold,) = store.worker_executions.detached_holds(epoch=epoch)
        assert hold.get('stop_generation') == (claimed.generation if stop in ('matching', 'legacy_row') else None)
    finally:
        store.close()
    if stop == 'legacy_row':
        key = 'gateway.detached_worker_hold.v1.' + scope.execution_id
        with closing(sqlite3.connect(tmp_path / 'state.db')) as connection, connection:
            (raw,) = connection.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()
            legacy = {k: v for k, v in json.loads(raw).items() if k != 'stop_generation'}
            connection.execute('UPDATE state_meta SET value=? WHERE key=?', (json.dumps(legacy), key))

    store = open_persistence(profile_scope(home=tmp_path))  # the next owner: a fresh store and authority
    try:
        new = store.runtime.begin_epoch(instance_id='next-owner')
        if stop == 'legacy_row':
            (loaded,) = store.worker_executions.detached_holds(epoch=new)
            assert loaded['execution_id'] == scope.execution_id and 'stop_generation' not in loaded
        store.admissions.recover(epoch=new)
        assert store.admissions.get(admission_id=claimed.admission_id).status == 'started'
        assert await _stop_latched_on_reattach(store, new) == [claimed.generation if stop == 'matching' else None]
    finally:
        store.close()


async def _stop_latched_on_reattach(store, epoch):
    """The Stop the next owner's reattach of the one resumable turn latches for its adoption."""
    authority = _authority(store, {})
    authority.epoch, authority.pending_stops = epoch, {}
    (row, record), = detached.read_resume_slots(authority).values()
    latched = []

    async def run_claimed(ref, live, row, resume):
        latched.append(authority.pending_stops.get(ref.session_id))
        return False

    authority._stamp_claim, authority._run_claimed = (lambda *args: None), run_claimed
    await detached._resume(authority, SessionRef('p', 's'), None, row, record)
    return latched


@pytest.mark.asyncio
@pytest.mark.platforms('linux')
@pytest.mark.parametrize('retiring', [False, True])
async def test_a_stop_accepted_while_the_hold_is_written_is_stored_before_it_is_acknowledged(
        tmp_path, monkeypatch, held_worker, retiring):
    """A Stop can land after the loss took its Stop snapshot, while the hold write waits on SQLite.
    It is acknowledged only once that exact hold carries it, also when the owner begins retiring
    meanwhile, so a restart before the worker reattaches still sends the Stop."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    sessions = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = sessions.persistence
    runner = SimpleNamespace(_session_db=db, session_store=sessions, _draining=False, _handle_message=None,
                             _adapter_for_source=lambda source: None, _cached_agent_for=lambda key: None)
    try:
        seed_session(db, 's', 'telegram')
        owner = await initialize_session_authority(runner, profile_id='p', instance_id='owner')
        db.admissions.admit(epoch=owner.epoch, principal_id='human', session_id='s', request_id='r',
                            payload={'text': 'turn'})
        claimed = db.admissions.claim(epoch=owner.epoch, session_id='s')
        scope = db.worker_executions.reserve_for_admission(
            epoch=owner.epoch, admission_id=claimed.admission_id, principal_id='human', profile_id='p',
            pid=held_worker.pid, birth=worker_birth(psutil.Process(held_worker.pid)), secret='unused-by-this-test',
            owner=None, detach_socket='/fixture/worker.sock')
        owner.sessions['s'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='held'), 's')
        actor = AuthorityConnection(owner, _Peer(), {'user_id': 'human'}).actor
        real_process, lose = psutil.Process, reservation.lose_admission_worker
        writing, release = threading.Event(), threading.Event()

        def denied_process(pid=None):
            if pid == held_worker.pid:
                raise psutil.AccessDenied(pid)
            return real_process(pid)

        def paused_lose(*args):
            writing.set()  # after the loss took its Stop snapshot
            release.wait(10)
            return lose(*args)

        with monkeypatch.context() as patched:
            patched.setattr(psutil, 'Process', denied_process)
            patched.setattr(reservation, 'lose_admission_worker', paused_lose)
            settle = asyncio.create_task(managed._settle_lost(
                owner, {'admission_id': claimed.admission_id, 'target_session_id': 's'},
                {'epoch': owner.epoch, 'execution_id': scope.execution_id, 'generation': scope.generation,
                 'require_exit': True}, None))
            await asyncio.to_thread(writing.wait, 5)
            stop = asyncio.create_task(owner.interrupt(actor, SessionRef('p', 's'), claimed.generation))
            await async_wait_until(lambda: owner.pending_stops.get('s') == claimed.generation, what='the Stop latch')
            await asyncio.sleep(0)
            assert not stop.done()
            owner.retiring = retiring
            release.set()
            await asyncio.wait_for(stop, 10)
            (hold,) = db.worker_executions.detached_holds(epoch=owner.epoch)
            assert hold['stop_generation'] == claimed.generation
            await asyncio.wait_for(settle, 10)
            for check in owner._detached_hold_checks.values():
                check.cancel()
    finally:
        sessions.close_all_db_handles()

    store = open_persistence(profile_scope(home=tmp_path))  # the next owner: a fresh store and authority
    try:
        new = store.runtime.begin_epoch(instance_id='next-owner')
        store.admissions.recover(epoch=new)
        assert await _stop_latched_on_reattach(store, new) == [claimed.generation]
    finally:
        store.close()
