"""``BaseEnvironment._wait_for_process`` notices a process exit when it happens.

The poll loop backs off toward 200 ms between polls; a command that exited during one of those
sleeps used to be reported only at the next tick, so every command past the 50 ms fast-poll
window paid up to a full interval (~100 ms on average) of dead time.
"""

import subprocess
import sys
import threading
import time

import pytest

from terminal_backends import environment
from terminal_backends.environment import BaseEnvironment
from tests.waiting import wait_until


class _Env(BaseEnvironment):
    def __init__(self):
        super().__init__(cwd="/tmp", timeout=10)

    def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
        raise NotImplementedError

    def cleanup(self):
        pass


class _StalledTime:
    """``environment.time`` whose ``sleep`` blocks until the test releases it."""

    def __init__(self, release: threading.Event):
        self._release = release

    def sleep(self, _seconds):
        self._release.wait(60)

    def __getattr__(self, name):
        return getattr(time, name)


class _PatientEvent(threading.Event):
    """Ignores a wait's timeout: only ``set()`` ends it."""

    def wait(self, timeout=None):
        return super().wait(60)


class _PatientThreading:
    """``environment.threading`` whose events end a wait only on ``set()``."""

    Event = _PatientEvent

    def __getattr__(self, name):
        return getattr(threading, name)


class _PollRecordingPopen(subprocess.Popen):
    """A real child that remembers which threads saw it still running."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen_running_by: set[int] = set()

    def poll(self):
        code = super().poll()
        if code is None:
            self.seen_running_by.add(threading.get_ident())
        return code


def test_exit_during_a_poll_sleep_ends_the_wait(monkeypatch):
    # Neither the poll schedule's sleeps nor its timed waits end on their own here: only a wake-up
    # on the exit can return the wait before ``release`` is set.
    release = threading.Event()
    monkeypatch.setattr(environment, "_FAST_POLL_WINDOW_S", 0, raising=False)
    monkeypatch.setattr(environment, "time", _StalledTime(release))
    monkeypatch.setattr(environment, "threading", _PatientThreading())
    proc = _PollRecordingPopen(
        [sys.executable, "-c", "import sys; sys.stdin.read(); sys.exit(3)"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    result: dict = {}
    waiter = threading.Thread(
        target=lambda: result.update(_Env()._wait_for_process(proc, timeout=60)), daemon=True)
    waiter.start()
    try:
        wait_until(lambda: waiter.ident in proc.seen_running_by, what="the wait loop to poll the child")
        proc.stdin.close()  # the child exits now, while the loop sits between polls
        waiter.join(timeout=10)
        assert not waiter.is_alive(), "the exit was only noticed once the poll sleep ran out"
        assert result["returncode"] == 3
    finally:
        release.set()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        waiter.join(timeout=10)


class _ScriptedHandle:
    """Reports its exit once ``exit_after`` seconds have passed; ``wait()`` is never usable."""

    stdout = None
    returncode = None

    def __init__(self, exit_after: float, wait_raises: bool = False):
        self._exit_at = time.monotonic() + exit_after
        self._wait_raises = wait_raises
        self.polls = 0
        self.wait_thread: threading.Thread | None = None

    def poll(self):
        self.polls += 1
        if time.monotonic() < self._exit_at:
            return None
        self.returncode = 7
        return 7

    def wait(self, timeout=None):
        self.wait_thread = threading.current_thread()
        if self._wait_raises:
            raise OSError("no wait on this handle")
        return 0  # returns while the process still runs

    def kill(self):
        pass


def test_a_command_inside_the_fast_window_starts_no_exit_watch(monkeypatch):
    started = []
    monkeypatch.setattr(environment, "_FAST_POLL_WINDOW_S", 30, raising=False)
    monkeypatch.setattr(environment, "_start_exit_watch", started.append, raising=False)

    proc = _ScriptedHandle(exit_after=0.01)

    assert _Env()._wait_for_process(proc, timeout=60)["returncode"] == 7
    assert started == [], "a command that exits while the loop polls every 2 ms started a thread"


@pytest.mark.parametrize("wait_raises", [True, False], ids=["wait-raises", "wait-returns-early"])
def test_unusable_wait_leaves_the_poll_schedule_in_charge(monkeypatch, wait_raises):
    thread_errors = []
    monkeypatch.setattr(threading, "excepthook", thread_errors.append)
    monkeypatch.setattr(environment, "_FAST_POLL_WINDOW_S", 0, raising=False)
    proc = _ScriptedHandle(exit_after=0.3, wait_raises=wait_raises)

    result = _Env()._wait_for_process(proc, timeout=60)
    assert proc.wait_thread is not None, "the exit watch never called wait()"
    proc.wait_thread.join(timeout=10)

    assert result["returncode"] == 7
    assert "hermes_timed_out" not in result
    # ~10 polls on the backoff; a wake that ``poll()`` does not confirm would spin the loop instead.
    assert proc.polls < 1000, f"{proc.polls} polls in 0.3 s: a wake without an exit made the loop spin"
    assert thread_errors == []
