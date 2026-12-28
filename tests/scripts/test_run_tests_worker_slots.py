"""scripts/run_tests_parallel.py draws every pytest process from the machine-wide slot pool.

Each run here is its own runner process (the real module, as run_tests.sh starts it) pointed
at a private pool directory, so the machine's real pool is never touched.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("posix")

REPO_ROOT = Path(__file__).resolve().parents[2]

# A runner process: the real module with its pool pointed at argv[1] (size argv[2]).
_RUNNER = textwrap.dedent(
    """
    import importlib.util, sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("run_tests_parallel", sys.argv[3])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from scripts.run_tests import slots
    slots.POOL = (Path(sys.argv[1]), int(sys.argv[2]))
    """
)


def _runner(pool: Path, size: int, body: str) -> subprocess.Popen[str]:
    code = _RUNNER + textwrap.dedent(body)
    script = REPO_ROOT / "scripts" / "run_tests_parallel.py"
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    return subprocess.Popen(
        [sys.executable, "-c", code, str(pool), str(size), str(script)],
        cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8",
    )


def test_concurrent_runners_never_exceed_the_pool_together(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir(mode=0o700)
    log = tmp_path / "intervals.jsonl"
    probe = tmp_path / "test_probe.py"
    probe.write_text(textwrap.dedent(f"""
        import json, os, time
        def test_hold():
            start = time.monotonic()
            time.sleep(0.6)
            with open({str(log)!r}, "a", encoding="utf-8") as f:
                f.write(json.dumps([start, time.monotonic()]) + "\\n")
    """), encoding="utf-8")
    # Each runner starts three files at once, as -j 3 does; the pool has two slots.
    body = f"""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(3) as ex:
            rcs = list(ex.map(lambda _: mod._run_one_file(Path({str(probe)!r}), ["-p", "no:cacheprovider"],
                                                         Path({str(tmp_path)!r}), 120)[1], range(3)))
        print(rcs)
    """
    runs = [_runner(pool, 2, body) for _ in range(2)]
    outputs = [run.communicate(timeout=180)[0] for run in runs]
    assert all(run.returncode == 0 for run in runs), outputs
    intervals = [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines()]
    assert len(intervals) == 6, outputs
    events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals])
    running = peak = 0
    for _, delta in events:
        running += delta
        peak = max(peak, running)
    assert peak <= 2

    # A pool that stops working mid-run (directory gone, read-only) costs the pool, not the file.
    gone = _runner(tmp_path / "removed" / "pool", 2, f"""
        rc = mod._run_one_file(Path({str(probe)!r}), ["-p", "no:cacheprovider"], Path({str(tmp_path)!r}), 120)[1]
        print("rc", rc, "slots", slots.POOL)
    """)
    output = gone.communicate(timeout=120)[0]
    assert gone.returncode == 0 and "rc 0 slots None" in output, output
    assert "running without it" in output, output


def test_killed_runner_frees_its_slot(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir(mode=0o700)
    holder = _runner(pool, 1, """
        with slots.worker_slot("holder"):
            print("held", flush=True)
            import time
            time.sleep(600)
    """)
    try:
        assert holder.stdout.readline().strip() == "held"
        assert "holder" in _slots_module().describe_holders(pool, 1)

        # Ctrl-C on a run whose workers wait for a slot: it exits now and starts nothing.
        # The signal goes out only once every job is queued, so it lands in the slot wait,
        # not inside executor startup (Thread.start), and the check reads whole output lines
        # because a traceback through threading.py names `self._started`.
        queued = _runner(pool, 1, """
            def work(_):
                print("waiting", flush=True)
                with slots.worker_slot("queued"):
                    print("SLOT-TAKEN", flush=True)
            with slots.executor(2) as ex:
                futures = [ex.submit(work, i) for i in range(4)]
                print("submitted", flush=True)
                for future in futures:
                    future.result()
        """)
        ready = sorted(queued.stdout.readline().strip() for _ in range(3))
        assert ready == ["submitted", "waiting", "waiting"], ready
        queued.send_signal(signal.SIGINT)
        output = queued.communicate(timeout=10)[0]
        assert "KeyboardInterrupt" in output, output
        assert "SLOT-TAKEN" not in output.splitlines(), output

        waiter = _runner(pool, 1, """
            with slots.worker_slot("waiter"):
                print("got it", flush=True)
        """)
        got = threading.Event()
        threading.Thread(
            target=lambda: waiter.stdout.readline().strip() == "got it" and got.set(), daemon=True,
        ).start()
        assert not got.wait(2.0), "the waiter took a slot the holder still had"
        holder.kill()  # SIGKILL: no chance to release anything itself
        assert got.wait(15.0), "a SIGKILLed runner's slot never came back"
        assert waiter.wait(timeout=15) == 0
        # Slot files keep their last owner's line; only live holders are reported.
        assert _slots_module().describe_holders(pool, 1) == ""
    finally:
        holder.kill()
        holder.wait()


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root opens a mode-000 file anyway")
def test_a_scan_that_fails_midway_keeps_no_slot(tmp_path, monkeypatch):
    mod = _slots_module()
    pool = tmp_path / "pool"
    pool.mkdir(mode=0o700)
    (pool / "slot-2").touch(mode=0o000)
    with pytest.raises(PermissionError):
        mod._scan(pool, 4, 4, "scanner")
    # flock conflicts across open file descriptions, in this process too.
    for index in (0, 1):
        fd = mod._try_lock(pool / f"slot-{index}")
        assert fd is not None, f"slot-{index} is still locked by the failed scan"
        os.close(fd)
    # A full pool filesystem while recording the owner frees the kept slots too.
    (pool / "slot-2").chmod(0o600)

    def full_disk(*_args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(mod.os, "pwrite", full_disk)
    with pytest.raises(OSError):
        mod._scan(pool, 4, 2, "scanner")
    monkeypatch.undo()
    for index in range(4):
        fd = mod._try_lock(pool / f"slot-{index}")
        assert fd is not None, f"slot-{index} is still locked after a failed owner write"
        os.close(fd)


def _slots_module():
    spec = importlib.util.spec_from_file_location("worker_slots", REPO_ROOT / "scripts" / "worker_slots.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
