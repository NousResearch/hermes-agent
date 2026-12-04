"""Host memory-thrash guard (``terminal.memory_thrash_guard``).

The commands and their kills are real. Two machine facts are stand-ins: the kernel's
pressure-stall file (a writer below keeps its cumulative counter growing, as the kernel does) and
the size of physical RAM, declared as 1 GB so a 64 MB command is above the guard's 5 percent
floor. The guard's settings are read once per process, so every test here uses the same config.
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
from hermes_platform.host import facts
from terminal_backends.local import LocalEnvironment
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("linux")

_STOPPED = "Stopped by the Hermes host memory guard: this machine was thrashing (memory stall "
_ADVICE = "Rerun it with less parallelism (fewer test workers or build jobs), or after other heavy commands finish."
# Holds 64 MB so it is above the floor and outweighs a bare ``sleep``, then says it is ready.
_HOG = (f"{shlex.quote(sys.executable)} -c 'import pathlib, time; held = b\"x\" * (64 << 20); "
        "pathlib.Path(\"hog.ready\").touch(); time.sleep(12)'")


@pytest.fixture
def stall(tmp_path, monkeypatch):
    """Stand-in pressure-stall file. ``stall(share)`` makes its cumulative stalled-time counter
    grow at *share* percent of wall time; *avg10* is what its 10 s average reports (the share
    unless given, a callable for one that moves)."""
    root = tmp_path / "pressure"
    root.mkdir()
    state = {"share": 0.0, "avg10": lambda: 0.0, "stalled_us": 0.0}
    stopped = threading.Event()

    def write() -> None:
        line = f"avg10={state['avg10']():.2f} avg60=0.00 avg300=0.00 total={int(state['stalled_us'])}"
        staged = root / "memory.new"
        staged.write_text(f"some {line}\nfull {line}\n")
        os.replace(staged, root / "memory")  # the monitor never reads a half-written file

    def keep_counting() -> None:
        last = time.monotonic()
        while not stopped.wait(0.05):
            now = time.monotonic()
            state["stalled_us"] += state["share"] / 100 * (now - last) * 1e6
            last = now
            write()

    def set_share(share: float, avg10=None) -> None:
        state.update(share=share, avg10=avg10 or (lambda: share))

    write()
    monkeypatch.setattr(lifecycle_ledger, "_PSI_ROOT", root)
    monkeypatch.setattr(facts, "ram_total_bytes", lambda: 1 << 30)
    (get_hermes_home() / "config.yaml").write_text(
        "terminal:\n  memory_thrash_guard:\n    enabled: true\n    stall_percent: 20\n    sustain_seconds: 1\n")
    threading.Thread(target=keep_counting, daemon=True).start()
    yield set_share
    stopped.set()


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


def test_an_oscillating_stall_trips_on_its_mean_over_the_window(stall, env, tmp_path):
    """A real thrash oscillates: the kernel's 10 s average is under the trip level at every other
    sample while the stalled time keeps accumulating at 25 percent."""
    result = {}
    hog = threading.Thread(target=lambda: result.update(env.execute(_HOG, timeout=20)))
    hog.start()
    wait_until((tmp_path / "hog.ready").exists, what="the command running")
    started = time.monotonic()
    # High for 2 s, low for 2 s: of two samples taken 2 s apart, one always reads low.
    stall(25, avg10=lambda: 27.9 if (time.monotonic() - started) % 4 < 2 else 3.1)
    hog.join(15)
    stall(0)

    assert _STOPPED in result["output"] and _ADVICE in result["output"]
    assert result["returncode"] != 0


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
        stall(15)  # at half of the 20 percent trip level, below the level that stops commands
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