"""The process helpers in tests/waiting.py answer "gone" when a child is reaped mid-check."""
import subprocess
import sys

import psutil
import pytest

from tests.waiting import kill_if_alive, pid_gone, wait_until


def _exited_child():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    wait_until(lambda: psutil.Process(child.pid).status() == psutil.STATUS_ZOMBIE,
               what="the child to exit")
    return child


@pytest.mark.platforms("posix")
def test_a_zombie_reaped_between_is_running_and_status_reads_as_gone(monkeypatch):
    """CI flake shape: ``is_running()`` saw the zombie, then its reaper collected it before
    ``status()``, which raised NoSuchProcess out of the wait predicate."""
    child = _exited_child()
    proc = psutil.Process(child.pid)
    real_status = psutil.Process.status

    def status_after_the_reap(self):
        if self.pid == child.pid and child.returncode is None:
            child.wait()
        return real_status(self)

    monkeypatch.setattr(psutil.Process, "status", status_after_the_reap)
    assert pid_gone(proc) is True


@pytest.mark.platforms("posix")
def test_cleanup_of_a_child_already_reaped_does_not_raise():
    child = _exited_child()
    child.wait()
    kill_if_alive(child.pid)
    assert pid_gone(child.pid) is True
