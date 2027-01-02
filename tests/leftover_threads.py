"""Threads that an earlier test file, run in the same process, left running."""
import threading


def ignore_leftover_threads(monkeypatch, module, name):
    """Make ``module.name`` do nothing when a thread that already runs now calls it. The calling thread, and
    every thread started later (by the code under test), still reach the real function."""
    real, leftover = getattr(module, name), frozenset(threading.enumerate()) - {threading.current_thread()}

    def call(*args, **kwargs):
        return None if threading.current_thread() in leftover else real(*args, **kwargs)
    monkeypatch.setattr(module, name, call)
