"""Regression for #166547: a literal signal 9 must take the force-kill pass on Windows."""

from __future__ import annotations

from tools.mcp import runtime


class _FakeChild:
    def __init__(self) -> None:
        self.terminated = False
        self.killed = False

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


class _WindowsSignal:
    """Minimal stand-in for the Windows signal module, which has no SIGKILL."""

    SIGTERM = 15


def test_kill_windows_process_tree_literal_9_force_kills_survivors(monkeypatch) -> None:
    stubborn = _FakeChild()
    cooperative = _FakeChild()

    class _FakeProcess:
        def __init__(self, pid: int) -> None:
            assert pid == 4242

        def children(self, recursive: bool = True):
            assert recursive is True
            return [cooperative, stubborn]

    def _wait_procs(procs, timeout: int = 0):
        assert timeout == 0
        alive = [proc for proc in procs if proc is stubborn]
        gone = [proc for proc in procs if proc is not stubborn]
        return gone, alive

    monkeypatch.setattr(runtime, "_signal", _WindowsSignal)
    monkeypatch.setattr(runtime.psutil, "Process", _FakeProcess)
    monkeypatch.setattr(runtime.psutil, "wait_procs", _wait_procs)

    runtime._kill_windows_process_tree(4242, 9)

    assert cooperative.terminated
    assert stubborn.terminated
    assert stubborn.killed
