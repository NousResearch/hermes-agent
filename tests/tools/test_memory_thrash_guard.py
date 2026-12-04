"""Host memory-thrash guard (``terminal.memory_thrash_guard``).

The commands and their kills are real; only the kernel's pressure-stall file is a stand-in, read
through the same reader as ``/proc/pressure/memory``. The guard's settings are read once per
process, so every test here writes the same config before its first launch.
"""

import json
import os
import shlex
import sys
import threading
import time

import pytest

from gateway import lifecycle_ledger
from hermes_constants import get_hermes_home
from terminal_backends.local import LocalEnvironment
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("linux")

_STOPPED = "Stopped by the Hermes host memory guard: this machine was thrashing (memory stall 85 percent for "
_ADVICE = "Rerun it with less parallelism (fewer test workers or build jobs), or after other heavy commands finish."
# Holds 64 MB so it outweighs a bare ``sleep`` in any ranking by memory, then says it is ready.
_HOG = (f"{shlex.quote(sys.executable)} -c 'import pathlib, time; held = b\"x\" * (64 << 20); "
        "pathlib.Path(\"hog.ready\").touch(); time.sleep(12)'")


@pytest.fixture
def stall(tmp_path, monkeypatch):
    """Point the pressure-stall reader at a file this test controls; returns its setter."""
    root = tmp_path / "pressure"
    root.mkdir()

    def set_percent(percent: float) -> None:
        staged = root / "memory.new"
        staged.write_text(f"some avg10={percent:.2f} avg60=0.00 avg300=0.00 total=0\n"
                          f"full avg10={percent:.2f} avg60=0.00 avg300=0.00 total=0\n")
        os.replace(staged, root / "memory")  # the monitor never reads a half-written file

    set_percent(0)
    monkeypatch.setattr(lifecycle_ledger, "_PSI_ROOT", root)
    (get_hermes_home() / "config.yaml").write_text(
        "terminal:\n  memory_thrash_guard:\n    sustain_seconds: 1\n")
    yield set_percent
    set_percent(0)


@pytest.fixture
def env(tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(LocalEnvironment, "init_session", lambda self, *a, **k: None)
        local = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    yield local
    local.cleanup()


def test_sustained_stall_stops_the_largest_running_command_and_its_result_says_why(stall, env, tmp_path):
    results = {}

    def run(name: str, command: str) -> None:
        results[name] = env.execute(command, timeout=20)

    small = threading.Thread(target=run, args=("small", "touch small.ready; sleep 7"))
    hog = threading.Thread(target=run, args=("hog", _HOG))
    small.start()
    hog.start()
    wait_until(lambda: (tmp_path / "small.ready").exists() and (tmp_path / "hog.ready").exists(),
               what="both commands running")
    stall(85)
    hog.join(15)
    stall(0)
    small.join(15)

    assert _STOPPED in results["hog"]["output"] and _ADVICE in results["hog"]["output"]
    assert "largest Hermes-launched memory user (0.1 GB)" in results["hog"]["output"]
    assert results["hog"]["returncode"] != 0
    assert results["small"]["returncode"] == 0
    assert "memory guard" not in results["small"]["output"]


def test_a_stopped_background_command_keeps_the_reason_in_its_process_record(stall, tmp_path):
    from terminal_backends.process_registry import process_registry

    session = process_registry.spawn_local(_HOG, cwd=str(tmp_path), task_id="thrash-guard-bg")
    try:
        wait_until((tmp_path / "hog.ready").exists, what="the background command running")
        stall(85)
        # The reader thread may publish a plain exit a moment before the stop records itself.
        wait_until(lambda: session.completion_reason == "killed", what="the guard to stop the background command")
        record = process_registry.poll(session.id)
        assert _STOPPED in record["output_preview"] and _ADVICE in record["output_preview"]
        assert record["termination_source"] == "memory_thrash_guard"
    finally:
        process_registry.kill_process(session.id)


def test_a_launch_waits_out_a_memory_stall_and_its_result_notes_the_wait(stall, tmp_path, monkeypatch):
    from terminal_backends.lifecycle import cleanup_vm
    from tools.terminal_tool import terminal_tool

    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    task = "thrash-guard-hold"
    timings = {}

    def held_launch() -> dict:
        started = time.monotonic()
        result = json.loads(terminal_tool(command="echo launched", task_id=task))
        timings["waited"] = time.monotonic() - started
        return result if "host memory was stalled" in result["output"] else {}

    try:
        assert "warm" in json.loads(terminal_tool(command="echo warm", task_id=task))["output"]
        stall(45)  # at half of the 60 percent trip level, below the level that stops commands
        ease = threading.Timer(4.0, stall, args=(0,))  # the stall ends on its own, as a real one does
        ease.start()
        # Launches go through untouched until the monitor's next sample sees the stall.
        result = wait_until(held_launch, timeout=12, interval=0.2, what="a launch to be held")
        ease.join()
    finally:
        cleanup_vm(task)

    assert result["exit_code"] == 0
    assert result["output"].splitlines()[-1] == "launched"
    assert "before starting this command: host memory was stalled" in result["output"]
    assert 1.0 <= timings["waited"] < 15