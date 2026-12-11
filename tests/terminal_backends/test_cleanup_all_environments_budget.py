"""cleanup_all_environments budget and parallelism contract.

The gateway shutdown path derives a deadline for the terminal env sweep from the
shutdown watchdog leash (``gateway.run_shutdown._env_cleanup_deadline``) because
serial per-env cleanups (each up to ~120s of ``subprocess.run`` sync-back on the
ssh backend) can otherwise overrun the leash the stop must finish under. These
tests pin the lifecycle-side contract: past-deadline environments are skipped and
reported, in-flight cleanups are still awaited, ``max_workers`` caps concurrency,
errors stay isolated per environment, and the default call remains serial and
unbounded (the historic behaviour other callers rely on).
"""

import logging
import threading
import time

import pytest

import terminal_backends.lifecycle as lifecycle
from terminal_backends.lifecycle import cleanup_all_environments


def _install_fake_envs(monkeypatch, env_ids, cleanup=None):
    """Swap the process-global env cache for *env_ids* and patch cleanup_vm.

    Returns the list cleanup_vm can record task ids on."""
    monkeypatch.setattr(
        "tools.terminal_tool._active_environments", {tid: object() for tid in env_ids}
    )
    calls: list[str] = []
    lock = threading.Lock()

    def _recording_cleanup(task_id, **kwargs):
        with lock:
            calls.append(task_id)
        if cleanup is not None:
            cleanup(task_id, **kwargs)

    monkeypatch.setattr(lifecycle, "cleanup_vm", _recording_cleanup)
    return calls


def test_default_call_cleans_all_serially(monkeypatch):
    active = {"n": 0}
    peak = {"n": 0}
    lock = threading.Lock()

    def _cleanup(task_id, **kwargs):
        with lock:
            active["n"] += 1
            peak["n"] = max(peak["n"], active["n"])
        time.sleep(0.01)
        with lock:
            active["n"] -= 1

    _install_fake_envs(monkeypatch, ["a", "b", "c"], cleanup=_cleanup)
    assert cleanup_all_environments() == 3
    assert peak["n"] == 1  # historic default: one cleanup at a time


def test_past_deadline_skips_everything_and_reports(monkeypatch, caplog):
    calls = _install_fake_envs(monkeypatch, ["a", "b"])
    with caplog.at_level(logging.WARNING, logger="tools.terminal_tool"):
        assert cleanup_all_environments(deadline=time.monotonic() - 1) == 0
    assert calls == []
    assert any("Skipped 2 environment(s)" in rec.getMessage() for rec in caplog.records)
    assert any("a, b" in rec.getMessage() for rec in caplog.records)


def test_deadline_bounds_scheduling_mid_sweep(monkeypatch):
    def _cleanup(task_id, **kwargs):
        if task_id == "slow":
            time.sleep(0.3)  # burns the budget before "later" is dispatched

    _install_fake_envs(monkeypatch, ["slow", "later"], cleanup=_cleanup)
    assert cleanup_all_environments(deadline=time.monotonic() + 0.15) == 1


def test_max_workers_caps_concurrency(monkeypatch):
    active = {"n": 0}
    peak = {"n": 0}
    lock = threading.Lock()

    def _cleanup(task_id, **kwargs):
        with lock:
            active["n"] += 1
            peak["n"] = max(peak["n"], active["n"])
        time.sleep(0.05)
        with lock:
            active["n"] -= 1

    _install_fake_envs(monkeypatch, [f"t{i}" for i in range(6)], cleanup=_cleanup)
    assert cleanup_all_environments(max_workers=3) == 6
    assert peak["n"] == 3


def test_cleanup_error_isolates_environments(monkeypatch):
    def _cleanup(task_id, **kwargs):
        if task_id == "bad":
            raise RuntimeError("boom")

    calls = _install_fake_envs(monkeypatch, ["bad", "good"], cleanup=_cleanup)
    assert cleanup_all_environments() == 1
    assert calls == ["bad", "good"]  # the good env is still cleaned after the bad one fails
