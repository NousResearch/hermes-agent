"""Regression tests for host resource guard (load/swap thresholds, fail-closed unknown, real cross-process slots)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from hermes_cli.resource_guard import (
    HARD_MAX_CONCURRENT_RUNS,
    TestRunSlotLock,
    _parse_macos_swapusage,
    acquire_test_run_guard,
    cap_worker_count,
    check_resource_budget,
    format_throttle_message,
)


def test_swap_over_80_percent_blocks_new_run_with_offload_hint():
    res = check_resource_budget(
        max_load=12.0,
        max_swap_pct=80.0,
        requested_workers=6,
        max_workers=3,
        offload_host="build-host.local",
        load_1m=4.0,
        swap_pct=85.5,
    )
    assert res.allowed is False
    assert any("swap" in r for r in res.reasons)
    msg = format_throttle_message(res)
    assert "build-host.local" in msg
    assert "85.5%" in msg


def test_unreadable_swap_fails_closed_under_strict_mode(monkeypatch):
    monkeypatch.setattr("hermes_cli.resource_guard.read_swap_usage_percent", lambda: None)
    res = check_resource_budget(load_1m=2.0, swap_pct=None, strict_unknown=True)
    assert res.allowed is False
    assert any("unreadable" in r for r in res.reasons)


def test_high_load_blocks_new_run():
    res = check_resource_budget(
        max_load=12.0,
        max_swap_pct=80.0,
        requested_workers=6,
        load_1m=18.2,
        swap_pct=20.0,
    )
    assert res.allowed is False
    assert any("load" in r for r in res.reasons)


def test_worker_cap_hard_bounds_to_2_or_3():
    assert cap_worker_count(12, max_workers=99, load_1m=2.0, swap_pct=10.0) == 3
    assert cap_worker_count(12, max_workers=3, load_1m=9.5, swap_pct=10.0, max_load=12.0) == 2
    assert cap_worker_count(12, max_workers=3, load_1m=2.0, swap_pct=65.0) == 2
    assert cap_worker_count(1, max_workers=3, load_1m=2.0, swap_pct=10.0) == 1


@pytest.mark.platforms("posix")
def test_slot_lock_hard_caps_three_real_processes_to_two_slots(tmp_path):
    """Three separate OS processes competing for slots: 2 succeed, 3rd is rejected even if max_concurrent=99."""
    lock = TestRunSlotLock(tmp_path, max_concurrent=99)
    assert lock.max_concurrent == HARD_MAX_CONCURRENT_RUNS == 2

    holder_code = (
        "import pathlib, sys, time\n"
        "from hermes_cli.resource_guard import TestRunSlotLock\n"
        "s = TestRunSlotLock(pathlib.Path(sys.argv[1]), max_concurrent=2)\n"
        "if not s.try_acquire(): sys.exit(42)\n"
        "print('ACQUIRED', flush=True)\n"
        "time.sleep(30)\n"
    )
    p1 = subprocess.Popen([sys.executable, "-c", holder_code, str(tmp_path)], stdout=subprocess.PIPE, text=True)
    p2 = subprocess.Popen([sys.executable, "-c", holder_code, str(tmp_path)], stdout=subprocess.PIPE, text=True)
    try:
        assert p1.stdout is not None and p1.stdout.readline().strip() == "ACQUIRED"
        assert p2.stdout is not None and p2.stdout.readline().strip() == "ACQUIRED"

        p3 = subprocess.run(
            [sys.executable, "-c", holder_code, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert p3.returncode == 42

        p1.kill()
        p1.wait(timeout=5)
        assert lock.try_acquire() is True
    finally:
        lock.release()
        for p in (p1, p2):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)


@pytest.mark.platforms("posix")
def test_acquire_test_run_guard_enforces_slot_limit_and_post_recheck(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_cli.resource_guard.read_load_average_1m", lambda: 2.0)
    monkeypatch.setattr("hermes_cli.resource_guard.read_swap_usage_percent", lambda: 10.0)

    with acquire_test_run_guard(lock_dir=tmp_path, max_concurrent=1, requested_workers=8) as res:
        assert res.allowed is True
        assert res.recommended_workers == 3
        with pytest.raises(RuntimeError, match="concurrent test slot"):
            with acquire_test_run_guard(lock_dir=tmp_path, max_concurrent=1, requested_workers=4):
                pass


def test_parse_macos_swapusage():
    sample = "total = 25600.00M  used = 23700.00M  free = 1900.00M  (encrypted)"
    pct = _parse_macos_swapusage(sample)
    assert pct is not None
    assert abs(pct - (23700.0 / 25600.0) * 100.0) < 0.01
    assert _parse_macos_swapusage("total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)") == 0.0
