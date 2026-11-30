"""A garbage-collected environment's cleanup never blocks the thread that collected it (#158591).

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

import tools.environments.ssh as ssh_mod
from tools.environments.file_sync import FileSyncManager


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
