"""Sync-back must not stall the thread that garbage-collects an environment.

Incident: a gateway on the SSH backend exited 75 (event loop missed its liveness probes) several
times a day. Thread dumps showed the asyncio loop thread inside ``BaseEnvironment.__del__`` ->
``SSHEnvironment.cleanup`` -> ``FileSyncManager.sync_back`` -> ``fcntl.flock`` while the idle
reaper thread held the profile-wide sync lock in ``_infer_host_path`` -> ``Path.resolve``; each
sync-back of a remote ``.hermes`` with ~5k unmapped files took 10-30 minutes.
"""

import asyncio
import gc
import threading
import time

from tools.environments.base import BaseEnvironment


# ---------------------------------------------------------------------------
# __del__ never blocks the collecting thread on a sync-back
# ---------------------------------------------------------------------------


class _Env(BaseEnvironment):
    def __init__(self, sync_manager=None, on_cleanup=None):
        super().__init__(cwd="/tmp", timeout=10)
        self._sync_manager = sync_manager
        self._on_cleanup = on_cleanup

    def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
        raise NotImplementedError

    def cleanup(self):
        if self._on_cleanup:
            self._on_cleanup()


def test_collecting_an_env_with_a_sync_manager_does_not_wait_for_its_cleanup():
    release, done = threading.Event(), threading.Event()
    seen = {}

    def blocking_cleanup():
        seen["thread"] = threading.current_thread()
        release.wait(10)  # stands in for flock() held by the idle reaper's sync-back
        done.set()

    env = _Env(sync_manager=object(), on_cleanup=blocking_cleanup)
    started = time.monotonic()
    del env
    gc.collect()
    assert time.monotonic() - started < 2.0, "the collecting thread waited on the sync-back"

    release.set()
    assert done.wait(10)
    assert seen["thread"] is not threading.current_thread()
    assert seen["thread"].daemon


def test_collecting_an_env_without_a_sync_manager_still_cleans_up_inline():
    seen = {}
    env = _Env(sync_manager=None, on_cleanup=lambda: seen.setdefault("thread", threading.current_thread()))
    del env
    gc.collect()
    assert seen["thread"] is threading.current_thread()


def test_event_loop_keeps_running_while_a_collected_env_waits_for_the_sync_lock():
    """The incident shape: the env is dropped while the loop runs, its sync-back waits on a lock."""
    lock = threading.Lock()
    lock.acquire()  # the idle reaper's sync-back, still running
    cleaned = threading.Event()

    def cleanup_waiting_for_lock():
        if lock.acquire(timeout=5):  # bounded so a regression fails instead of hanging the suite
            cleaned.set()
            lock.release()

    async def main() -> float:
        started = time.monotonic()
        env = _Env(sync_manager=object(), on_cleanup=cleanup_waiting_for_lock)
        del env
        gc.collect()  # GC runs the finalizer on the loop thread
        for _ in range(5):
            await asyncio.sleep(0)  # the loop still turns
        return time.monotonic() - started

    assert asyncio.run(main()) < 2.0
    assert not cleaned.is_set()
    lock.release()
    assert cleaned.wait(10)
