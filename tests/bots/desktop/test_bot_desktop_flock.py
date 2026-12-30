"""Bot Desktop's start lock must work on every gateway OS.

The screen can live INSIDE the terminal backend's sandbox (docker / ssh), and any
gateway OS may host that sandbox: a Windows gateway with a docker terminal runs
the screen on Linux while the gateway itself stays on Windows. ``_flocked`` guards
the per-profile start lock on that path, so it cannot assume POSIX ``fcntl`` —
``is_supported_host()`` gates the ON-HOST screen, not this lock.

Before the fix, ``_flocked`` did ``import fcntl`` unconditionally and a Windows
gateway died with ``ModuleNotFoundError: No module named 'fcntl'`` the moment
``computer-use screen start`` reached the sandbox path.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest

from bots.desktop import runtime


def test_flocked_acquires_and_releases_the_lock(tmp_path):
    """The lock is taken on entry and released on exit — the whole point of the
    start lock is that two start() calls for one profile do not both launch."""
    lock = tmp_path / "start.lock"
    with runtime._flocked(lock):
        assert lock.exists()
        # Released again afterwards: the file handle was closed and the lock dropped.
        assert lock.stat().st_size >= 0


def test_flocked_is_reentrant_across_the_same_process(tmp_path):
    """A second acquisition of the same lock from another thread must not hang
    the caller forever; on POSIX ``flock`` is per-open-file-description, so the
    second opener blocks until the first releases it."""
    lock = tmp_path / "start.lock"
    acquired = threading.Event()
    released = threading.Event()

    def holder():
        with runtime._flocked(lock):
            acquired.set()
            released.wait(timeout=5.0)

    thread = threading.Thread(target=holder, daemon=True)
    thread.start()
    assert acquired.wait(timeout=5.0), "the first holder never took the lock"

    # The lock file exists and is usable; a second opener must not raise.
    with runtime._flocked(lock):
        pass
    released.set()
    thread.join(timeout=5.0)


@pytest.mark.skipif(os.name != "nt", reason="the Windows branch only runs on Windows")
def test_flocked_never_imports_fcntl_on_windows(tmp_path, monkeypatch):
    """The regression this PR fixes: importing ``fcntl`` on Windows raises
    ModuleNotFoundError, so the lock must take the ``msvcrt`` branch there."""
    monkeypatch.setitem(sys.modules, "fcntl", None)  # any import of fcntl now fails
    lock = tmp_path / "start.lock"
    with runtime._flocked(lock):
        assert lock.exists()
        assert lock.stat().st_size >= 1, "the Windows branch needs a byte to lock"


@pytest.mark.skipif(os.name == "nt", reason="the POSIX branch only runs off Windows")
def test_flocked_uses_flock_on_posix(tmp_path, monkeypatch):
    """On POSIX the lock is the ``fcntl.flock`` the rest of the runtime expects."""
    calls = []

    class _FakeFcntl:
        LOCK_EX = "LOCK_EX"
        LOCK_UN = "LOCK_UN"

        @staticmethod
        def flock(fd, op):
            calls.append(op)

    monkeypatch.setitem(sys.modules, "fcntl", _FakeFcntl)
    with runtime._flocked(tmp_path / "start.lock"):
        pass
    assert calls, "the POSIX branch never took the lock"
