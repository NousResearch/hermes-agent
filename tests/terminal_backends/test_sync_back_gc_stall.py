"""A garbage-collected environment's cleanup never blocks an event loop or a thread inside a teardown (#158591).

Incident: a gateway on the SSH backend exited 75 (event loop missed its liveness probes). The
loop thread was inside ``BaseEnvironment.__del__`` -> ``SSHEnvironment.cleanup`` ->
``FileSyncManager.sync_back`` (an SSH tar download, then the profile-wide ``.sync.lock``). A
second report: GC fired inside the idle reaper's own sync-back, the collected env's sync-back
flocked ``.sync.lock`` again on a new file description, and the reaper thread waited on itself
with CPython stuck mid-collection for good.
"""

import asyncio
import gc
import io
import tarfile
import threading

import pytest

import terminal_backends.docker as docker_mod
import terminal_backends.ssh as ssh_mod
from tools import terminal_tool
from terminal_backends import lifecycle as terminal_tool_lifecycle
from terminal_backends import teardown_scope
from terminal_backends.environment import BaseEnvironment
from terminal_backends.file_sync import FileSyncManager


@pytest.fixture
def make_ssh_env(monkeypatch):
    monkeypatch.setattr(ssh_mod, "_ensure_ssh_available", lambda: None)
    monkeypatch.setattr(ssh_mod.SSHEnvironment, "_establish_connection", lambda self: None)
    monkeypatch.setattr(ssh_mod.logger, "disabled", True)  # a captured record's traceback pins the env

    def make(download):
        """A real SSH env with a real sync manager whose callbacks are the env's bound methods
        (the production wiring), so the pair is a cycle only the cyclic GC frees."""
        env = ssh_mod.SSHEnvironment(host="h", user="u", probe_only=True)
        env._sync_manager = FileSyncManager(get_files_fn=list, upload_fn=env._run_ssh,
                                            delete_fn=env._run_ssh, bulk_download_fn=download)
        env._sync_manager._pushed_hashes = {"/home/u/.hermes/skills/x.md": "0"}  # a prior push
        return env

    yield make
    for worker in threading.enumerate():  # a handed-off cleanup must not outlive the fakes
        if worker.name.startswith("hermes-env-finalize-"):
            worker.join(timeout=10)


def _write_empty_tar(dest) -> None:
    buf = io.BytesIO()
    tarfile.open(fileobj=buf, mode="w").close()
    with open(dest, "wb") as f:
        f.write(buf.getvalue())


@pytest.mark.platforms("posix")
def test_collecting_an_ssh_env_on_the_event_loop_does_not_run_its_sync_back_there(make_ssh_env):
    release, finished, ran_on = threading.Event(), threading.Event(), []

    def slow_download(dest):  # the SSH tar download of the remote .hermes
        ran_on.append(threading.current_thread())
        release.wait(5)
        _write_empty_tar(dest)
        finished.set()

    async def request_handler() -> bool:
        env = make_ssh_env(slow_download)
        del env
        gc.collect()  # any allocation in a request handler can trigger this pass
        await asyncio.sleep(0)
        return finished.is_set()

    synced_before_the_loop_resumed = asyncio.run(request_handler())
    release.set()

    assert not synced_before_the_loop_resumed
    assert finished.wait(10)
    assert ran_on and ran_on[0] is not threading.main_thread()


@pytest.mark.platforms("posix")
def test_gc_inside_a_sync_back_does_not_deadlock_on_the_profile_sync_lock(make_ssh_env):
    collected_synced = threading.Event()

    def collected_download(dest):
        _write_empty_tar(dest)
        collected_synced.set()

    def reaper_download(dest):  # runs under the .sync.lock flock
        other = make_ssh_env(collected_download)
        del other
        gc.collect()  # tarfile/copy allocations inside sync-back trigger this pass
        _write_empty_tar(dest)

    reaped = make_ssh_env(reaper_download)
    reaper = threading.Thread(target=reaped._sync_manager.sync_back, daemon=True)
    reaper.start()
    reaper.join(timeout=10)

    assert not reaper.is_alive(), "the reaper's sync-back waited on its own .sync.lock"
    assert collected_synced.wait(10)  # the collected env still synced back, after the reaper
    reaped._sync_manager = None


def test_exit_drain_waits_for_a_docker_teardown_a_collected_env_started(monkeypatch):
    """A collected docker env's handed-off cleanup starts docker's own teardown worker; the exit
    drain must still be waiting for docker workers when that one appears."""
    finalizer_drain_entered, release, docker_done = threading.Event(), threading.Event(), threading.Event()
    seen_by_docker_drain = []

    class DockerLike(BaseEnvironment):
        def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
            raise NotImplementedError

        def cleanup(self):
            finalizer_drain_entered.wait(10)
            docker_mod.DockerEnvironment._start_teardown(  # what DockerEnvironment.cleanup does
                self, lambda: release.wait(10) and docker_done.set(), "collected")

    real_finalizer_drain = teardown_scope.wait_for_finalizers
    real_docker_drain = docker_mod.DockerEnvironment.wait_for_all_teardowns

    def finalizer_drain(timeout):
        finalizer_drain_entered.set()
        return real_finalizer_drain(timeout)

    def docker_drain(timeout=15.0):
        with docker_mod._TEARDOWN_LOCK:
            seen_by_docker_drain.extend(t for t in docker_mod._TEARDOWN_THREADS if t.is_alive())
        release.set()
        return real_docker_drain(timeout)

    monkeypatch.setattr(terminal_tool_lifecycle, "wait_for_finalizers", finalizer_drain)
    monkeypatch.setattr(docker_mod.DockerEnvironment, "wait_for_all_teardowns", staticmethod(docker_drain))

    async def drop_env():
        env = DockerLike(cwd="/", timeout=10)
        del env  # collected on the loop thread: the cleanup is handed to a finalizer worker

    asyncio.run(drop_env())
    terminal_tool._atexit_cleanup()
    release.set()

    assert seen_by_docker_drain, "the docker drain ran before the collected env started its worker"
    assert docker_done.is_set()


@pytest.mark.platforms("posix")
def test_collecting_an_env_while_the_profile_env_cache_is_locked_does_not_deadlock(make_ssh_env):
    """GC can fire on any thread, e.g. one inside ``load_env_file`` holding its cache lock; an
    inline cleanup there must not rebuild profile state through that same lock."""
    from hermes_cli import profile_env

    synced = threading.Event()

    def download(dest):
        _write_empty_tar(dest)
        synced.set()

    def allocate_under_the_cache_lock():
        with profile_env._ENV_FILE_CACHE_LOCK:
            env = make_ssh_env(download)
            del env
            gc.collect()

    worker = threading.Thread(target=allocate_under_the_cache_lock, daemon=True)
    worker.start()
    worker.join(timeout=10)

    assert not worker.is_alive(), "the collected env's cleanup waited on the lock its thread holds"
    assert synced.wait(10)


def test_a_finalizer_registering_while_its_thread_holds_the_drain_lock_does_not_deadlock(tmp_path):
    """A GC pass inside ``wait_for_finalizers`` (its thread holds the drain lock) can finalize an env
    that hands off; registering that worker must not wait on the lock its own thread holds."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    cleaned = threading.Event()

    class OtherProfileEnv(BaseEnvironment):
        def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
            raise NotImplementedError

        def cleanup(self):
            cleaned.set()

    token = set_hermes_home_override(tmp_path / "profiles" / "other")
    try:
        env = OtherProfileEnv(cwd="/", timeout=1)
    finally:
        reset_hermes_home_override(token)

    def finalize_under_the_drain_lock():
        with teardown_scope._FINALIZERS:
            env.__del__()

    worker = threading.Thread(target=finalize_under_the_drain_lock, daemon=True)
    worker.start()
    worker.join(timeout=10)

    assert not worker.is_alive(), "registering the handed-off cleanup waited on its own thread's lock"
    assert teardown_scope.wait_for_finalizers(timeout=10)
    assert cleaned.is_set()


def test_a_worker_that_fails_to_start_is_not_awaited_at_exit(monkeypatch):
    def refuse(self):
        raise RuntimeError("can't create new thread at interpreter shutdown")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    with pytest.raises(RuntimeError):
        teardown_scope.start_finalizer_worker(lambda: None, name="hermes-env-finalize-refused", owner_home=None)
    monkeypatch.undo()

    assert teardown_scope.wait_for_finalizers(timeout=0.5)


def test_a_start_interrupted_after_launch_keeps_its_worker_counted_until_it_finishes(monkeypatch):
    real_start = threading.Thread.start
    entered, release = threading.Event(), threading.Event()

    def start_then_interrupt(self):
        real_start(self)
        raise KeyboardInterrupt

    def cleanup():
        entered.set()
        release.wait(10)

    monkeypatch.setattr(threading.Thread, "start", start_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        teardown_scope.start_finalizer_worker(cleanup, name="hermes-env-finalize-interrupted", owner_home=None)
    monkeypatch.undo()

    assert entered.wait(10)
    assert not teardown_scope.wait_for_finalizers(timeout=0.2), "the drain returned while the cleanup ran"
    release.set()
    assert teardown_scope.wait_for_finalizers(timeout=10)
    assert teardown_scope._finalizers_pending == 0


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("on_worker", [False, True], ids=["main-thread", "worker-thread"])
def test_gc_inside_sync_hands_off_instead_of_holding_transaction_lock(make_ssh_env, on_worker):
    """GC firing inside FileSyncManager.sync() must hand off a collected env's sync_back instead
    of running it inline while holding the live env's _transaction_lock."""
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def slow_download(dest):
        started.set()
        release.wait(10)
        _write_empty_tar(dest)
        finished.set()

    def files_triggering_gc():
        old = make_ssh_env(slow_download)
        del old
        gc.collect()
        return []

    live = make_ssh_env(_write_empty_tar)
    live._sync_manager = FileSyncManager(
        get_files_fn=files_triggering_gc, upload_fn=live._run_ssh,
        delete_fn=live._run_ssh, bulk_download_fn=_write_empty_tar)

    sync_done = threading.Event()
    def run_sync():
        live._sync_manager.sync(force=True)
        sync_done.set()

    try:
        if on_worker:
            t = threading.Thread(target=run_sync, daemon=True)
            t.start()
            t.join(timeout=5)
            assert not t.is_alive(), "sync() stalled running a collected env's sync_back inline"
        else:
            run_sync()
        assert sync_done.is_set()
        assert started.wait(5), "handed-off finalizer worker never started"
        assert live._sync_manager._transaction_lock.acquire(timeout=1), "_transaction_lock stayed held"
        live._sync_manager._transaction_lock.release()
    finally:
        release.set()
    assert finished.wait(10)
    live._sync_manager = None


@pytest.mark.platforms("posix")
def test_gc_on_worker_thread_hands_off_same_profile_env(make_ssh_env):
    """A non-main worker (e.g. tool ThreadPoolExecutor) collecting a same-profile env hands
    cleanup off to a finalizer worker instead of blocking the worker thread."""
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def slow_download(dest):
        started.set()
        release.wait(10)
        _write_empty_tar(dest)
        finished.set()

    def drop_on_worker():
        env = make_ssh_env(slow_download)
        del env
        gc.collect()

    worker = threading.Thread(target=drop_on_worker, daemon=True)
    try:
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive(), "worker thread blocked on inline __del__ sync_back"
        assert started.wait(5)
    finally:
        release.set()
    assert finished.wait(10)
