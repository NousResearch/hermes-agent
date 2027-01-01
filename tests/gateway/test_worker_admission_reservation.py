"""Owner-issued admission reservations never weaken idle public registration."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def hello(process):
    """A direct child's self-introduction (no launcher: chain length 0)."""
    from hermes_cli.process_identity import worker_birth
    return {'type': 'hello', 'pid': process.pid, 'birth': worker_birth(psutil.Process(process.pid)), 'ancestors': [os.getpid()]}


def test_started_admission_binds_only_exact_owned_process_and_principal(tmp_path):
    from gateway.session_worker_reservation import reserve_admission_worker
    db = storage_handle(tmp_path)
    process = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        seed_session(db, 'owned', 'cli')
        epoch = db.runtime.begin_epoch(instance_id='owner')
        authority = SimpleNamespace(epoch=epoch, profile_id=str(tmp_path), _require_admission_open=lambda: None,
                                    persistence=db)
        admitted, _created = db.admissions.admit(epoch=epoch, principal_id='human', session_id='owned', request_id='input', payload={})
        kwargs = dict(admission_id=admitted.admission_id, process=process, principal_id='human', hello=hello(process))
        with pytest.raises(Exception, match='producer_not_started'):
            reserve_admission_worker(authority, **kwargs)
        claim = db.admissions.claim(epoch=epoch, session_id='owned')
        with pytest.raises(Exception, match='permission_denied'):
            reserve_admission_worker(authority, **dict(kwargs, principal_id='other'))
        with pytest.raises(Exception, match='stale_generation'):
            db.worker_executions.register(epoch=epoch, execution_id='public', session_id='owned',
                generation=claim.generation, kind='compute', adoption_secret='public', require_idle=True)
        scope = reserve_admission_worker(authority, **kwargs)
        assert scope['session_id'] == 'owned' and scope['generation'] == claim.generation
        assert scope['pid'] == process.pid and scope['profile_id'] == str(tmp_path)
        assert raw_holder(db)._read_one('SELECT COUNT(*) FROM worker_executions')[0] == 1
        # The reservation is single-use; another bootstrap cannot replace its secret.
        with pytest.raises(Exception, match='admission_conflict'):
            reserve_admission_worker(authority, **kwargs)
        db.admissions.settle(epoch=epoch, admission_id=admitted.admission_id, generation=claim.generation, outcome='completed')
        with pytest.raises(Exception, match='producer_not_started'):
            reserve_admission_worker(authority, **kwargs)
    finally:
        process.stdin.close()
        process.wait(timeout=5)
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("storage_read", ["claim_origin", "verify_claim"])
async def test_reserved_process_uses_existing_authenticated_adoption_and_persistence(tmp_path, monkeypatch, storage_read):
    import asyncio
    import threading

    from gateway.session_worker import worker_request
    from gateway.session_worker_reservation import reserve_admission_worker
    db = storage_handle(tmp_path)
    process = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE,  # noqa: ASYNC220 -- Popen returns immediately; the test drives the child through its handle
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        seed_session(db, 'owned', 'cli')
        epoch = db.runtime.begin_epoch(instance_id='owner')
        authority = SimpleNamespace(epoch=epoch, profile_id=str(tmp_path), _require_admission_open=lambda: None,
                                    wake_after_worker=lambda session_id: None, persistence=db)
        admitted, _created = db.admissions.admit(epoch=epoch, principal_id='human', session_id='owned', request_id='input', payload={})
        db.admissions.claim(epoch=epoch, session_id='owned')
        scope = reserve_admission_worker(authority, admission_id=admitted.admission_id, process=process, principal_id='human', hello=hello(process))
        actor = SimpleNamespace(subject='human', profile_id=str(tmp_path), capabilities={'worker:adopt'})
        connection = SimpleNamespace(authority=authority, actor=actor)
        identity = {k: v for k, v in scope.items() if k != 'epoch'}
        with pytest.raises(Exception, match='permission_denied'):
            await worker_request(connection, None, identity | {'secret': 'wrong-secret-for-reservation'}, operation='adopt')
        # A slow worker storage read must not stop the gateway from serving another
        # callback while adoption waits for that read.
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        released_from_loop = []
        service = type(db.worker_executions)
        native_read = getattr(service, storage_read)

        def slow_read(self, **kwargs):
            loop.call_soon_threadsafe(started.set)
            released_from_loop.append(release.wait(timeout=3))
            return native_read(self, **kwargs)

        with monkeypatch.context() as scoped:
            scoped.setattr(service, storage_read, slow_read)
            adoption = asyncio.create_task(worker_request(connection, None, identity, operation='adopt'))
            try:
                await asyncio.wait_for(started.wait(), timeout=6)
            finally:
                release.set()
                receipt = await adoption
        assert released_from_loop == [True]
        assert receipt['execution_id'] == scope['execution_id']
        params = scope | {'sequence': 1, 'operation': 'execution.finish', 'payload': {}}
        result = await worker_request(connection, None, params, operation='persist')
        assert result['status'] == 'terminal'
        with pytest.raises(Exception, match='stale_generation'):
            await worker_request(connection, None, params | {'sequence': 2}, operation='persist')
    finally:
        process.stdin.close()
        process.wait(timeout=5)
        db.close()


@pytest.mark.asyncio
async def test_input_queued_behind_a_live_worker_is_released_then_runs_when_it_finishes(tmp_path, monkeypatch):
    """A FIFO blocked by a live worker is not an empty FIFO: the messaging waiter is released
    with a pause (never parked on a turn that cannot run yet), and the worker's durable finish
    restarts the drain so the queued input runs without an unrelated submit."""
    import asyncio
    from gateway.config import Platform
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_contract import SessionActor, SessionRef, Submission
    from gateway.session_ingress import admit_message
    from gateway.session_worker import worker_request
    from gateway import session_finite

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    db = storage_handle(tmp_path)
    seed_session(db, 'owned', 'telegram')
    runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False),
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id='p', instance_id='owner',
                                 epoch=db.runtime.begin_epoch(instance_id='owner'), persistence=db)
    authority.sessions['owned'] = LiveSession(SimpleNamespace(platform=Platform.TELEGRAM, user_id='human'), 'route')
    ran = []

    async def execute(authority, ref, row):
        ran.append(row['admission_id'])
        return 'answered'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    process = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE,  # noqa: ASYNC220 -- Popen returns immediately; the test drives the child through its handle
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    actor = SessionActor('human', 'p', frozenset({'session:submit', 'session:control', 'worker:adopt'}), 't')
    connection = SimpleNamespace(authority=authority, actor=actor)
    ref = SessionRef('p', 'owned')
    scope = {'profile_id': 'p', 'session_id': 'owned', 'execution_id': 'compute', 'generation': 0,
             'pid': process.pid, 'birth': hello(process)['birth'], 'secret': 'w' * 32}
    try:
        registered = await worker_request(connection, ref, scope | {'kind': 'compute'}, operation='register')
        # Native ingress waits on the admission it committed; a blocked FIFO must answer it.
        event = SimpleNamespace()
        async def admit_native(_event):
            return await authority.submit(actor, Submission('behind', ref, {'text': 'hi'}, 'queue'))
        authority.admit_native = admit_native
        reply = await asyncio.wait_for(admit_message(authority, event), 5)
        assert reply is not None and reply.startswith('⏳'), reply
        assert ran == []
        await worker_request(connection, ref, scope | {'epoch': registered['owner_epoch'], 'sequence': 1,
                                                       'operation': 'execution.finish', 'payload': {}}, operation='persist')
        await asyncio.wait_for(authority.sessions['owned'].task, 5)
        assert len(ran) == 1
        assert db.admissions.get(admission_id=ran[0]).outcome == 'completed'
    finally:
        process.stdin.close()
        process.wait(timeout=5)
        db.close()


@pytest.fixture
def stale_psutil_boot_reference(monkeypatch):
    """Step psutil's macOS boot-time reference the way a clock step leaves it in a long-lived
    process: ``_psosx.INIT_BOOT_TIME`` is frozen at import, and ``create_time()`` adds
    ``abs(INIT_BOOT_TIME - boot_time())``. The real macOS psutil code runs; only the reference,
    which is what a step makes stale, moves (stepping the host clock needs root)."""
    def step(drift):
        monkeypatch.setattr(psutil._psplatform, 'INIT_BOOT_TIME', psutil.boot_time() + drift)
    return step


@pytest.mark.platforms("macos")
@pytest.mark.parametrize('drift', [5.0, -5.0])
def test_reservation_survives_a_clock_step_on_macos(tmp_path, stale_psutil_boot_reference, drift):
    """#140580: after a clock step a long-lived owner's psutil reads a fresh worker's birth
    shifted, while the worker reports its own unshifted one, so the exact match refused every
    managed worker. ``process_birth`` (the kernel start) is what both processes see."""
    from gateway.session_worker_reservation import reserve_admission_worker
    from hermes_cli.process_identity import process_birth
    db = storage_handle(tmp_path)
    process = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        frame = hello(process) | {'birth': process_birth(psutil.Process(process.pid))}  # the worker's own read
        stale_psutil_boot_reference(drift)
        assert psutil.Process(process.pid).create_time() != frame['birth']  # the step is real
        seed_session(db, 'owned', 'cli')
        epoch = db.runtime.begin_epoch(instance_id='owner')
        authority = SimpleNamespace(epoch=epoch, profile_id=str(tmp_path), _require_admission_open=lambda: None,
                                    persistence=db)
        admitted, _created = db.admissions.admit(epoch=epoch, principal_id='human', session_id='owned', request_id='input', payload={})
        db.admissions.claim(epoch=epoch, session_id='owned')
        kwargs = dict(admission_id=admitted.admission_id, process=process, principal_id='human')
        with pytest.raises(Exception, match='permission_denied'):  # a forged birth still fails
            reserve_admission_worker(authority, hello=frame | {'birth': frame['birth'] + 1}, **kwargs)
        scope = reserve_admission_worker(authority, hello=frame, **kwargs)
        assert scope['pid'] == process.pid and scope['birth'] == frame['birth']
    finally:
        process.stdin.close()
        process.wait(timeout=5)
        db.close()


@pytest.mark.platforms("macos")
@pytest.mark.parametrize('drift', [5.0, -5.0])
def test_process_fingerprints_survive_a_clock_step_on_macos(stale_psutil_boot_reference, drift):
    """KB-6 beyond worker birth: the Kanban submitter fingerprint (``_process_fingerprint`` via
    ``get_process_start_time``; ``_watch_submitter`` exits on a mismatch), the delegation
    ``owner_started_at`` and the spawn ledger's ``_pid_alive_matches`` read the same live process
    the same way before and after a clock step."""
    from gateway.status import get_process_start_time
    from hermes_cli.kanban_db_dispatch import _pid_recycled, _process_fingerprint
    from hermes_cli.process_identity import _pid_alive_matches, _process_create_time
    process = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        start, fingerprint, create = (get_process_start_time(process.pid), _process_fingerprint(process.pid),
                                      _process_create_time(process.pid))
        stale_psutil_boot_reference(drift)
        assert abs(psutil.Process(process.pid).create_time() - create) >= 4  # the step is real
        assert get_process_start_time(process.pid) == start
        assert _process_fingerprint(process.pid) == fingerprint and not _pid_recycled(process.pid, fingerprint)
        assert _pid_alive_matches(process.pid, create, strict=True) is True
        assert _pid_alive_matches(process.pid, create) is True
    finally:
        process.stdin.close()
        process.wait(timeout=5)



@pytest.mark.platforms("linux")
def test_reservation_survives_a_boot_time_reanchor_on_linux(tmp_path, monkeypatch):
    """KB-12: Linux psutil's ``create_time()`` adds the ``/proc/stat`` btime it re-reads on every
    call, and WSL2 re-anchors btime after host sleep, so the owner read a live worker's birth
    shifted from the one the worker reported and refused every managed worker."""
    from gateway.session_worker_reservation import reserve_admission_worker
    code = 'import json, sys; from agent.managed_worker import hello; print(json.dumps(hello()), flush=True); sys.stdin.read()'
    process = subprocess.Popen([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[2],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    db = storage_handle(tmp_path)
    try:
        frame = {'type': 'hello', **json.loads(process.stdout.readline())}  # the real worker's hello
        reported = psutil.Process(process.pid).create_time()
        boot = psutil.boot_time()
        monkeypatch.setattr(psutil._pslinux, 'boot_time', lambda: boot + 3600)
        assert psutil.Process(process.pid).create_time() != reported  # the re-anchor is real
        seed_session(db, 'owned', 'cli')
        epoch = db.runtime.begin_epoch(instance_id='owner')
        authority = SimpleNamespace(epoch=epoch, profile_id=str(tmp_path), _require_admission_open=lambda: None,
                                    persistence=db)
        admitted, _created = db.admissions.admit(epoch=epoch, principal_id='human', session_id='owned', request_id='input', payload={})
        db.admissions.claim(epoch=epoch, session_id='owned')
        kwargs = dict(admission_id=admitted.admission_id, process=process, principal_id='human')
        with pytest.raises(Exception, match='permission_denied'):  # a forged birth still fails
            reserve_admission_worker(authority, hello=frame | {'birth': frame['birth'] + 1}, **kwargs)
        scope = reserve_admission_worker(authority, hello=frame, **kwargs)
        assert scope['pid'] == process.pid and scope['birth'] == frame['birth']
    finally:
        process.stdin.close()
        process.wait(timeout=10)
        process.stdout.close()
        db.close()


@pytest.mark.platforms("linux")
def test_managed_worker_hello_walks_ppid_when_parents_and_boot_time_denied(monkeypatch):
    """#175942: Android/Termux denies /proc/stat, but hello still reports ancestors."""
    from agent.managed_worker import hello as worker_hello
    from hermes_cli.process_identity import ancestor_pids
    expected = ancestor_pids(psutil.Process(), hops=3)

    def denied_parents(self, *args, **kwargs):
        raise psutil.AccessDenied(self.pid)

    def denied_boot_time():
        raise PermissionError("AccessDenied reading /proc/stat")

    monkeypatch.setattr(psutil.Process, "parents", denied_parents)
    monkeypatch.setattr(psutil, "boot_time", denied_boot_time)
    frame = worker_hello()
    assert frame["pid"] == os.getpid()
    assert frame["ancestors"] == expected


@pytest.mark.platforms("linux")
def test_verify_worker_identity_walks_ppid_when_parents_and_boot_time_denied(monkeypatch):
    """#175942: the owner verifies a worker without calling psutil parents()/boot_time()."""
    from gateway.session_worker_reservation import verify_worker_identity
    from hermes_cli.process_identity import worker_birth
    process = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        frame = {'type': 'hello', 'pid': process.pid,
                 'birth': worker_birth(psutil.Process(process.pid)), 'ancestors': []}

        def denied_parents(self, *args, **kwargs):
            raise psutil.AccessDenied(self.pid)

        def denied_boot_time():
            raise PermissionError("AccessDenied reading /proc/stat")

        monkeypatch.setattr(psutil.Process, "parents", denied_parents)
        monkeypatch.setattr(psutil, "boot_time", denied_boot_time)
        assert verify_worker_identity(process, frame) == (process.pid, frame['birth'])
    finally:
        process.stdin.close()
        process.wait(timeout=5)


def test_process_birth_is_create_time_where_psutil_applies_no_reference():
    """Linux and Windows read ``create_time()`` unchanged, so every stored fingerprint and ledger
    row written before KB-6 still matches there; on macOS with no step psutil returns the kernel
    start unchanged too (``adjust_proc_create_time`` ignores |drift| < 1 s)."""
    from gateway.status import get_process_start_time
    from hermes_cli.process_identity import _pid_alive_matches, process_birth
    proc = psutil.Process()
    assert process_birth(proc) == proc.create_time()
    assert _pid_alive_matches(os.getpid(), proc.create_time(), strict=True) is True
    assert get_process_start_time(os.getpid()) is not None
