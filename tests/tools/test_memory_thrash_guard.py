"""Host memory-thrash guard (``terminal.memory_thrash_guard``).

The commands and their kills are real. Three machine facts are stand-ins: the kernel's
pressure-stall file (a writer below keeps its cumulative counter growing, as the kernel does), the
cgroup tree (empty, so the host's file stands in for the commands' cgroup unless a test gives
that cgroup a pressure file of its own) and the size of physical RAM, declared as 1 GB so a 64 MB
command is above the guard's 5 percent floor. The guard's settings are read once per process, so
every test here uses the same config.
"""

import json
import logging
import os
import shlex
import sys
import threading
import time

import pytest

from gateway import lifecycle_ledger
from hermes_constants import get_hermes_home
from hermes_platform.host import facts, memory_pressure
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
    unless given, a callable for one that moves). *own* gives the cgroup this process and its
    commands run in a pressure file of its own, stalled at that percent."""
    root = tmp_path / "pressure"
    root.mkdir()
    monkeypatch.setattr(memory_pressure, "_CGROUP_ROOT", tmp_path / "cgroup")
    own_cgroup = memory_pressure.cgroup_dir() or tmp_path / "cgroup"
    own_cgroup.mkdir(parents=True)
    state = {"share": 0.0, "avg10": lambda: 0.0, "stalled_us": 0.0, "own": None, "own_stalled_us": 0.0}
    stopped = threading.Event()

    def write(file, counter: str) -> None:
        line = f"avg10={state['avg10']():.2f} avg60=0.00 avg300=0.00 total={int(state[counter])}"
        staged = file.with_name("staged")
        staged.write_text(f"some {line}\nfull {line}\n")
        os.replace(staged, file)  # the monitor never reads a half-written file

    def keep_counting() -> None:
        last = time.monotonic()
        while not stopped.wait(0.05):
            now = time.monotonic()
            state["stalled_us"] += state["share"] / 100 * (now - last) * 1e6
            write(root / "memory", "stalled_us")
            if state["own"] is not None:
                state["own_stalled_us"] += state["own"] / 100 * (now - last) * 1e6
                write(own_cgroup / "memory.pressure", "own_stalled_us")
            last = now

    def set_share(share: float, avg10=None, own=None) -> None:
        state.update(share=share, avg10=avg10 or (lambda: share), own=own)

    write(root / "memory", "stalled_us")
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


def test_a_stall_elsewhere_stops_and_holds_nothing_and_one_with_own_commands_in_it_does_both(stall, env, tmp_path, caplog):
    """The host's stall counter also fills up when one foreign cgroup thrashes against its own
    memory limit on a quiet machine: nothing of this process is part of that."""
    results = {}

    def run(name: str, command: str) -> None:
        results[name] = env.execute(command, timeout=25)

    # Below the floor, so it is never stopped: it keeps the storm going once it is in the stall.
    small = threading.Thread(target=run, args=("small", "touch small.ready; until [ -e small.done ]; do sleep 0.2; done"))
    hog = threading.Thread(target=run, args=("hog", _HOG))
    small.start()
    hog.start()
    try:
        wait_until(lambda: (tmp_path / "small.ready").exists() and (tmp_path / "hog.ready").exists(),
                   what="both commands running")
        with caplog.at_level(logging.INFO, logger="terminal_backends.memory_thrash_guard"):
            stall(85, own=0)  # the host is stalled, the cgroup these commands run in is not
            wait_until(lambda: "the stall is elsewhere" in caplog.text or not hog.is_alive(),
                       what="the guard to judge a full window of the stall")
        assert hog.is_alive(), results
        free = env.execute("echo launched", timeout=20, bounded_capture=True)

        stall(85, own=85)  # the same host stall, now with the commands' own cgroup in it
        hog.join(15)
        ease = threading.Timer(3.0, stall, args=(0,), kwargs={"own": 0})  # the storm ends on its own
        ease.start()
        held = env.execute("echo launched", timeout=20, bounded_capture=True)
        ease.join()
    finally:
        (tmp_path / "small.done").touch()
        small.join(15)

    assert free["output"].splitlines()[-1] == "launched" and "host memory was stalled" not in free["output"]
    assert _STOPPED in results["hog"]["output"] and results["hog"]["returncode"] != 0
    assert results["small"]["returncode"] == 0
    assert "before starting this command: host memory was stalled" in held["output"]
    assert held["output"].splitlines()[-1] == "launched"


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
    from terminal_backends.process_registry import process_registry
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

    # A command of this process running through the stall, too small to be worth stopping.
    running = process_registry.spawn_local("sleep 30", cwd=str(tmp_path), task_id="thrash-guard-hold-bg")
    try:
        assert "warm" in json.loads(terminal_tool(command="echo warm", task_id=task))["output"]
        stall(85)
        ease = threading.Timer(4.0, stall, args=(0,))  # the stall ends on its own, as a real one does
        ease.start()
        # Launches go through untouched until the monitor has seen a full window of the stall.
        result = wait_until(held_launch, timeout=12, interval=0.2, what="a launch to be held")
        ease.join()
    finally:
        process_registry.kill_process(running.id)
        cleanup_vm(task)

    assert result["exit_code"] == 0
    assert result["output"].splitlines()[-1] == "launched"
    assert "before starting this command: host memory was stalled" in result["output"]
    assert 1.0 <= timings["waited"] < 15