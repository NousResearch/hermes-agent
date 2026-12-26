"""The CUDA driver probes must not make their caller a CUDA client (#133426).

``cuInit`` keeps device handles open for the rest of the calling process's life, and a CUDA
client that never allocates still blocks the GPU's runtime suspend. The hardware endpoint and
backend selection are polled every few seconds in the long-lived backend, so their driver reads
run in a disposable child (``hermes_platform.host.cuda_driver`` as a script) and only plain data
crosses back.

The parent half is driven through a stub spawn so its parsing and failure contract are exercised
without a driver present; the child and the process property are checked for real.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from hermes_cli.local_runtime import cuda_probe, hardware
from hermes_platform.host import cuda_driver

_PY = sys.executable
_DRIVER_READER = str(Path(cuda_driver.__file__).resolve())


@pytest.fixture(autouse=True)
def _uncached(monkeypatch):
    monkeypatch.setattr(cuda_probe, "_facts", {})


@pytest.fixture
def driver_child(monkeypatch):
    """Answer every cuda_driver child with ``stdout``; returns the argv of each spawn."""
    calls: list[list[str]] = []

    def answer(stdout: str, returncode: int = 0, raises: Exception | None = None):
        def fake_run(cmd, **_kwargs):
            calls.append(cmd)
            if raises is not None:
                raise raises
            return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr="")

        monkeypatch.setattr(cuda_probe.subprocess, "run", fake_run)
        return calls

    return answer


# ── the parent half: parsing and failure contract ──


@pytest.mark.parametrize(("stdout", "expected"), [
    ("[8589934592, false]\n", (8589934592, False)),
    ("[49821620632, true]\n", (49821620632, True)),
    # A driver that chats on stdout before the JSON must not corrupt the read.
    ("libcuda: warning\n\n[8589934592, null]\n", (8589934592, None)),
    ("null\n", None),
    ("not json at all\n", None),
])
def test_the_pool_comes_from_the_child(driver_child, stdout, expected):
    calls = driver_child(stdout)
    assert cuda_probe.probe_pool() == expected
    assert calls == [[_PY, "-I", _DRIVER_READER, "pool"]]


def test_the_version_is_asked_once_per_process(driver_child):
    """The status pane resolves the backend every few seconds; one child, not one per poll."""
    calls = driver_child("[12, 2]\n")
    for _ in range(3):
        assert cuda_probe.driver_version() == (12, 2)
    assert calls == [[_PY, "-I", _DRIVER_READER, "version"]]


def test_capabilities_come_from_the_child(driver_child):
    calls = driver_child("[[12, 0], [7, 5]]\n")
    assert cuda_probe.compute_capabilities() == ((12, 0), (7, 5))
    assert calls == [[_PY, "-I", _DRIVER_READER, "capabilities"]]


@pytest.mark.parametrize(("returncode", "raises"), [
    (1, None),
    (0, OSError("no exec")),
    (0, subprocess.TimeoutExpired("cuda_driver", cuda_probe._PROBE_TIMEOUT_S)),
])
def test_a_failed_child_means_the_driver_does_not_say(driver_child, returncode, raises):
    driver_child("[13, 4]\n", returncode, raises)
    assert cuda_probe.probe_pool() is None
    assert cuda_probe.driver_version() is None
    assert cuda_probe.compute_capabilities() == ()


def test_a_failed_child_is_asked_again_later_and_an_answer_is_kept(driver_child, monkeypatch):
    """One slow child must not decide the backend until restart, nor start a child per poll."""
    clock = [1000.0]
    monkeypatch.setattr(cuda_probe.time, "monotonic", lambda: clock[0])
    calls = driver_child("", raises=subprocess.TimeoutExpired("cuda_driver", 10))
    assert cuda_probe.driver_version() is None
    driver_child("[12, 2]\n")
    clock[0] += cuda_probe._RETRY_S - 1
    assert cuda_probe.driver_version() is None
    assert len(calls) == 1
    clock[0] += 1
    assert cuda_probe.driver_version() == (12, 2)
    clock[0] += cuda_probe._RETRY_S * 100
    assert cuda_probe.driver_version() == (12, 2)
    assert len(calls) == 2
    # hardware retries the pool on its own timer, which must reach a new child.
    assert cuda_probe._RETRY_S < hardware._POOL_NEGATIVE_TTL_S


@pytest.mark.parametrize(("read", "stdout", "empty"), [
    ("probe_pool", "null\n", None), ("driver_version", "null\n", None), ("compute_capabilities", "[]\n", ())])
def test_an_empty_answer_is_not_asked_again(driver_child, monkeypatch, read, stdout, empty):
    """No visible GPU is an answer; a child every 30 s for it would keep waking the GPU."""
    clock = [1000.0]
    monkeypatch.setattr(cuda_probe.time, "monotonic", lambda: clock[0])
    calls = driver_child(stdout)
    for _ in range(3):
        assert getattr(cuda_probe, read)() == empty
        clock[0] += cuda_probe._RETRY_S * 10
    assert len(calls) == 1


@pytest.mark.parametrize("read", ["probe_pool", "driver_version", "compute_capabilities"])
def test_concurrent_requests_share_one_child(monkeypatch, read):
    """Desktop asks for status, hardware and catalog at once when it connects."""
    calls: list[str] = []
    second_child = threading.Event()

    def slow_child(fact):
        calls.append(fact)
        if len(calls) > 1:
            second_child.set()
        second_child.wait(0.5)  # hold the first child open while the other requests arrive
        return [[8, 6]] if fact == "capabilities" else [12, 2]

    monkeypatch.setattr(cuda_probe, "_driver_fact", slow_child)
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda _: getattr(cuda_probe, read)(), range(4)))
    assert len(calls) == 1
    assert len(set(answers)) == 1 and answers[0]


def test_browsing_a_repo_reads_the_hardware_off_the_event_loop(monkeypatch):
    """The first hardware read waits for a child, which must not hold up every other request."""
    from hermes_cli.web_routers import local_models

    read_on = []
    monkeypatch.setattr(local_models.hardware, "probe_budget",
                        lambda **_: read_on.append(threading.current_thread()))
    monkeypatch.setattr(local_models.hf_browse, "priced_repo_files", lambda repo, budget: [])

    assert asyncio.run(local_models.local_models_search_files("org/repo")) == {"files": []}
    assert read_on and read_on[0] is not threading.current_thread()


# ── the real child and the process property ──


@pytest.mark.parametrize(("fact", "reader"), [
    ("pool", cuda_driver.cuda_pool),
    ("version", cuda_driver.cuda_driver_version),
    ("capabilities", cuda_driver.cuda_compute_capabilities),
])
def test_the_child_answers_what_an_in_process_read_would(fact, reader):
    """The child runs isolated (-I) and must exit cleanly on any host, driver or not, with the
    reader's own answer: a stdlib-only import slip there would otherwise read as no driver."""
    out = subprocess.run([_PY, "-I", _DRIVER_READER, fact], stdin=subprocess.DEVNULL,
                         capture_output=True, encoding="utf-8", timeout=60, check=False)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == json.loads(json.dumps(reader()))


_DRIVER_LOADS_HERE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
loads = []
sys.addaudithook(lambda event, args: loads.append(str(args[0])) if event == "ctypes.dlopen" else None)
from hermes_cli.local_runtime import binaries, cuda_probe, hardware
hardware._cuda_driver_pool()
binaries._pinned_cuda_driver_reason()
# Backend selection asks for capabilities only past a version check this host may not reach.
cuda_probe.compute_capabilities()
print(json.dumps([name for name in loads if "cuda" in name.lower()]))
"""


def test_both_probes_leave_the_driver_out_of_the_caller():
    """The property #133426 is about, in a fresh process: the hardware pool probe and the backend
    selection driver reads do not even try to load the driver library in the caller. The audit
    hook sees the attempt whether or not a driver is installed. That binaries asks cuda_probe at
    all is pinned by the driver fixture in test_local_runtime_pm."""
    root = str(Path(_DRIVER_READER).parents[2])
    out = subprocess.run([_PY, "-c", _DRIVER_LOADS_HERE, root], stdin=subprocess.DEVNULL,
                         capture_output=True, encoding="utf-8", timeout=60, check=False)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []
